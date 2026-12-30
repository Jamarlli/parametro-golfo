"""Optimizador NorMuon + AdamW con soporte para expertos MoE apilados 3D (gate_up_proj, down_proj)."""
from __future__ import annotations

import torch
from torch import nn


def ns5_matrix_flops(rows: int, cols: int, steps: int = 5) -> int:
    m = min(rows, cols)
    n = max(rows, cols)
    return int(steps * (4 * m * m * n + 2 * m * m * m))


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Usar FP32 contiguo evita CUBLAS_STATUS_INTERNAL_ERROR en cublasGemmStridedBatchedEx (CUDA_R_16BF)
    x = grad.float().contiguous()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    norm = x.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    x = x / (norm + 1e-7)
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x


class NorMuonAdamW:
    """NorMuon para matrices 2D y expertos 3D + AdamW para embeddings, tablas de n-gramas, router y 1D."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.02,
        muon_wd: float = 0.01,
        embed_lr: float = 0.0015,
        embed_wd: float = 0.1,
        ngram_lr: float = 0.003,
        norm_lr: float = 0.0006,
        router_lr: float = 0.0006,
        momentum: float = 0.95,
        beta2: float = 0.95,
        ns_steps: int = 5,
    ):
        self.base_muon_lr = float(muon_lr)
        self.muon_wd = float(muon_wd)
        self.momentum = float(momentum)
        self.beta2 = float(beta2)
        self.ns_steps = int(ns_steps)
        self.lr_scale = 1.0

        seen = set()
        named = []
        for n, p in model.named_parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                named.append((n, p))
        param_map = dict(named)

        paired_used = set()
        self.paired_2d: list[tuple[str, nn.Parameter, nn.Parameter]] = []
        for name, p in named:
            if name.endswith(".shared_gate_proj.weight"):
                mate = name[: -len(".shared_gate_proj.weight")] + ".shared_up_proj.weight"
                if mate in param_map and p.ndim == 2 and param_map[mate].ndim == 2:
                    self.paired_2d.append((name, p, param_map[mate]))
                    paired_used.add(name)
                    paired_used.add(mate)

        self.single_2d: list[tuple[str, nn.Parameter]] = []
        self.batched_3d: list[tuple[str, nn.Parameter]] = []
        self.embed_params: list[nn.Parameter] = []
        self.ngram_params: list[nn.Parameter] = []
        self.router_params: list[nn.Parameter] = []
        self.nodecay_params: list[nn.Parameter] = []

        for name, p in named:
            if name in paired_used:
                continue
            if "embed_tokens" in name or "lm_head" in name:
                self.embed_params.append(p)
            elif "ngram_mem" in name or "morfobyte.embed" in name:
                self.ngram_params.append(p)
            elif name.endswith(".mlp.gate.weight") or "router" in name:
                self.router_params.append(p)
            elif p.ndim < 2 or "conv_w" in name:
                self.nodecay_params.append(p)
            elif p.ndim == 3:
                self.batched_3d.append((name, p))
            elif p.ndim == 2:
                self.single_2d.append((name, p))
            else:
                self.nodecay_params.append(p)

        self.muon_params = (
            [p for _, p1, p2 in self.paired_2d for p in (p1, p2)]
            + [p for _, p in self.single_2d]
            + [p for _, p in self.batched_3d]
        )
        self.adamw_params = self.embed_params + self.ngram_params + self.router_params + self.nodecay_params

        adamw_groups = []
        if self.embed_params:
            adamw_groups.append({"params": self.embed_params, "lr": embed_lr, "initial_lr": embed_lr, "weight_decay": embed_wd})
        if self.ngram_params:
            adamw_groups.append({"params": self.ngram_params, "lr": ngram_lr, "initial_lr": ngram_lr, "weight_decay": 0.0})
        if self.router_params:
            adamw_groups.append({"params": self.router_params, "lr": router_lr, "initial_lr": router_lr, "weight_decay": 0.0})
        if self.nodecay_params:
            adamw_groups.append({"params": self.nodecay_params, "lr": norm_lr, "initial_lr": norm_lr, "weight_decay": 0.0})
        self.adamw = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95), eps=1e-8)

        # Estados de NorMuon
        self.m_paired: list[torch.Tensor] = [
            torch.zeros((p1.size(0) + p2.size(0), p1.size(1)), device=p1.device, dtype=torch.bfloat16)
            for _, p1, p2 in self.paired_2d
        ]
        self.v_paired: list[torch.Tensor] = [
            torch.zeros((p1.size(0) + p2.size(0), 1), device=p1.device, dtype=torch.float32)
            for _, p1, p2 in self.paired_2d
        ]
        self.m_single: list[torch.Tensor] = [
            torch.zeros_like(p, dtype=torch.bfloat16) for _, p in self.single_2d
        ]
        self.v_single: list[torch.Tensor] = [
            torch.zeros((p.size(0), 1), device=p.device, dtype=torch.float32) for _, p in self.single_2d
        ]
        self.m_3d: list[torch.Tensor] = [
            torch.zeros_like(p, dtype=torch.bfloat16) for _, p in self.batched_3d
        ]
        self.v_3d: list[torch.Tensor] = [
            torch.zeros((p.size(0), p.size(1), 1), device=p.device, dtype=torch.float32) for _, p in self.batched_3d
        ]

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        for g in self.adamw.param_groups:
            g["lr"] = g["initial_lr"] * self.lr_scale

    def clip_grads(self, max_norm: float) -> None:
        if self.muon_params:
            torch.nn.utils.clip_grad_norm_(self.muon_params, max_norm)
        if self.adamw_params:
            torch.nn.utils.clip_grad_norm_(self.adamw_params, max_norm)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            p.grad = None

    def _normuon_update(self, g: torch.Tensor, m_buf: torch.Tensor, v_buf: torch.Tensor) -> torch.Tensor:
        # g: (..., R, C)
        m_buf.lerp_(g.to(m_buf.dtype), 1.0 - self.momentum)
        upd = g.to(m_buf.dtype).lerp(m_buf, self.momentum)  # Nesterov
        o = zeropower_via_newtonschulz5(upd, steps=self.ns_steps).float()
        row_var = o.square().mean(dim=-1, keepdim=True)
        v_buf.lerp_(row_var, 1.0 - self.beta2)
        o_norm = o / (v_buf.sqrt() + 1e-7)
        # Reescalado para conservar la norma global de o (NorMuon)
        orig_norm = o.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
        new_norm = o_norm.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
        o_scaled = o_norm * (orig_norm / (new_norm + 1e-7))
        r, c = o.size(-2), o.size(-1)
        aspect = max(1.0, r / c) ** 0.5
        return o_scaled * aspect

    @torch.no_grad()
    def step(self) -> None:
        lr = self.base_muon_lr * self.lr_scale
        wd = self.muon_wd

        for idx, (_, p1, p2) in enumerate(self.paired_2d):
            if p1.grad is None or p2.grad is None:
                continue
            g = torch.cat((p1.grad, p2.grad), dim=0)
            upd = self._normuon_update(g, self.m_paired[idx], self.v_paired[idx])
            u1, u2 = upd.split((p1.size(0), p2.size(0)), dim=0)
            p1.mul_(1.0 - lr * wd).add_(u1.to(p1.dtype), alpha=-lr)
            p2.mul_(1.0 - lr * wd).add_(u2.to(p2.dtype), alpha=-lr)

        for idx, (_, p) in enumerate(self.single_2d):
            if p.grad is None:
                continue
            upd = self._normuon_update(p.grad, self.m_single[idx], self.v_single[idx])
            p.mul_(1.0 - lr * wd).add_(upd.to(p.dtype), alpha=-lr)

        for idx, (_, p) in enumerate(self.batched_3d):
            if p.grad is None:
                continue
            upd = self._normuon_update(p.grad, self.m_3d[idx], self.v_3d[idx])
            p.mul_(1.0 - lr * wd).add_(upd.to(p.dtype), alpha=-lr)

        self.adamw.step()

    def ns5_flops_per_step(self) -> int:
        total = 0
        for _, p1, p2 in self.paired_2d:
            total += ns5_matrix_flops(p1.size(0) + p2.size(0), p1.size(1), self.ns_steps)
        for _, p in self.single_2d:
            total += ns5_matrix_flops(p.size(0), p.size(1), self.ns_steps)
        for _, p in self.batched_3d:
            total += p.size(0) * ns5_matrix_flops(p.size(1), p.size(2), self.ns_steps)
        return int(total)

    def state_dict(self) -> dict:
        return {
            "lr_scale": float(self.lr_scale),
            "adamw": self.adamw.state_dict(),
            "m_paired": [t.detach().cpu() for t in self.m_paired],
            "v_paired": [t.detach().cpu() for t in self.v_paired],
            "m_single": [t.detach().cpu() for t in self.m_single],
            "v_single": [t.detach().cpu() for t in self.v_single],
            "m_3d": [t.detach().cpu() for t in self.m_3d],
            "v_3d": [t.detach().cpu() for t in self.v_3d],
        }

    def load_state_dict(self, state: dict) -> None:
        self.set_lr_scale(float(state["lr_scale"]))
        self.adamw.load_state_dict(state["adamw"])
        for dst_list, src_list in (
            (self.m_paired, state["m_paired"]),
            (self.v_paired, state["v_paired"]),
            (self.m_single, state["m_single"]),
            (self.v_single, state["v_single"]),
            (self.m_3d, state["m_3d"]),
            (self.v_3d, state["v_3d"]),
        ):
            if len(dst_list) != len(src_list):
                raise ValueError(f"Número de buffers NorMuon incompatible: {len(dst_list)} vs {len(src_list)}")
            for dst, src in zip(dst_list, src_list):
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
