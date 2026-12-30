"""Looped Transformer estilo Inkling (prelude -> core x K -> coda) con RRT LoRA opcional.

Arquitectura por bloque (estilo Qwen3 / Llama moderno):
  - Pre-RMSNorm (eps=1e-6)
  - Atención causal con QK-Norm (RMSNorm por cabeza antes de RoPE) y RoPE (theta=10000)
  - FFN SwiGLU sin bias (mlp=2048 equivale en parámetros/FLOPs a GELU mlp=3072)
  - Embeddings compartidos (tied)

Modos:
  - Loop puro (`lora_rank=0`, por defecto): reutilización estricta de pesos en el bloque core
    durante K pasadas sin gating entre iteraciones.
  - Relaxed Recursive Transformer (`lora_rank>0`, opcional): añade adaptadores LoRA pequeños
    y RMSNorms propios por iteración k = 0..K-1 (Bae et al., ICLR 2025).
  - L1 (`truncate_bptt=True`): backprop truncado en el core (detach antes de la última vuelta).
  - L2 (`input_injection=True`): reinyección de `x_pre` al entrar a cada vuelta `r >= 1`
    (Looped Models Done Right, arXiv:2610.23036).
  - L3 (`grt_gate=True`): puerta recurrente ligera `Linear(2*width, width)` + sigmoide
    (Gated Recurrent Transformer, arXiv:2608.15062).

Loop puro, RRT y L1 se desenrollan exactamente a `Qwen3ForCausalLM`; L2 y L3 se exportan
como modelo HF propio (`LoopNuevoForCausalLM`) con equivalencia numérica exacta para `lm-eval`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def rope_cache(
    length: int, head_dim: int, device: torch.device | str, base: float = 10000.0
):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class ModernBlock(nn.Module):
    """Bloque Transformer moderno sin bias (RMSNorm + QK-Norm + RoPE + SwiGLU)."""

    def __init__(self, width: int, heads: int, kv_heads: int, mlp: int) -> None:
        super().__init__()
        assert width % heads == 0 and heads % kv_heads == 0
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads

        self.ln1 = RMSNorm(width)
        self.ln2 = RMSNorm(width)
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.gate_proj = nn.Linear(width, mlp, bias=False)
        self.up_proj = nn.Linear(width, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, width, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(
            1, 2
        )
        k = self.k_norm(
            self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, c))
        h2 = self.ln2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    def export_layer_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "input_layernorm.weight": self.ln1.weight.detach().cpu(),
            "post_attention_layernorm.weight": self.ln2.weight.detach().cpu(),
            "self_attn.q_proj.weight": self.q_proj.weight.detach().cpu(),
            "self_attn.k_proj.weight": self.k_proj.weight.detach().cpu(),
            "self_attn.v_proj.weight": self.v_proj.weight.detach().cpu(),
            "self_attn.o_proj.weight": self.o_proj.weight.detach().cpu(),
            "self_attn.q_norm.weight": self.q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": self.k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": self.gate_proj.weight.detach().cpu(),
            "mlp.up_proj.weight": self.up_proj.weight.detach().cpu(),
            "mlp.down_proj.weight": self.down_proj.weight.detach().cpu(),
        }


class LoopLoRALinear(nn.Module):
    """Proyección lineal compartida con adaptador LoRA opcional por cada iteración k."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_loops: int,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.num_loops = num_loops
        self.lora_rank = lora_rank
        self.scale = (lora_alpha / lora_rank) if lora_rank > 0 else 0.0
        if lora_rank > 0:
            self.lora_a = nn.Parameter(torch.empty(num_loops, lora_rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(num_loops, out_features, lora_rank))
            for k in range(num_loops):
                nn.init.kaiming_uniform_(self.lora_a[k], a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        out = self.base(x)
        if self.lora_rank > 0:
            delta = F.linear(F.linear(x, self.lora_a[loop_idx]), self.lora_b[loop_idx])
            out = out + self.scale * delta
        return out

    @torch.no_grad()
    def merged_weight(self, loop_idx: int) -> torch.Tensor:
        w = self.base.weight.detach().cpu().float()
        if self.lora_rank > 0:
            a = self.lora_a[loop_idx].detach().cpu().float()
            b = self.lora_b[loop_idx].detach().cpu().float()
            w = w + self.scale * (b @ a)
        return w.to(self.base.weight.dtype)


class RecursiveBlock(nn.Module):
    """Bloque core compartido en profundidad con LoRA y RMSNorms opcionales por iteración k."""

    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        num_loops: int,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        per_loop_norm: bool = False,
    ) -> None:
        super().__init__()
        assert width % heads == 0 and heads % kv_heads == 0
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.num_loops = num_loops
        self.per_loop_norm = per_loop_norm

        if per_loop_norm:
            self.ln1 = nn.ModuleList(RMSNorm(width) for _ in range(num_loops))
            self.ln2 = nn.ModuleList(RMSNorm(width) for _ in range(num_loops))
            self.q_norm = nn.ModuleList(
                RMSNorm(self.head_dim) for _ in range(num_loops)
            )
            self.k_norm = nn.ModuleList(
                RMSNorm(self.head_dim) for _ in range(num_loops)
            )
        else:
            self.ln1 = RMSNorm(width)
            self.ln2 = RMSNorm(width)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        self.q_proj = LoopLoRALinear(
            width, heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.k_proj = LoopLoRALinear(
            width, kv_heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.v_proj = LoopLoRALinear(
            width, kv_heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.o_proj = LoopLoRALinear(
            heads * self.head_dim, width, num_loops, lora_rank, lora_alpha
        )

        self.gate_proj = LoopLoRALinear(width, mlp, num_loops, lora_rank, lora_alpha)
        self.up_proj = LoopLoRALinear(width, mlp, num_loops, lora_rank, lora_alpha)
        self.down_proj = LoopLoRALinear(mlp, width, num_loops, lora_rank, lora_alpha)

    def _norms(self, loop_idx: int) -> tuple[RMSNorm, RMSNorm, RMSNorm, RMSNorm]:
        if self.per_loop_norm:
            return (
                self.ln1[loop_idx],  # type: ignore[index]
                self.ln2[loop_idx],  # type: ignore[index]
                self.q_norm[loop_idx],  # type: ignore[index]
                self.k_norm[loop_idx],  # type: ignore[index]
            )
        return self.ln1, self.ln2, self.q_norm, self.k_norm  # type: ignore[return-value]

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, loop_idx: int
    ) -> torch.Tensor:
        b, t, c = x.shape
        ln1, ln2, q_norm, k_norm = self._norms(loop_idx)
        h = ln1(x)
        q = q_norm(
            self.q_proj(h, loop_idx).view(b, t, self.heads, self.head_dim)
        ).transpose(1, 2)
        k = k_norm(
            self.k_proj(h, loop_idx).view(b, t, self.kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = (
            self.v_proj(h, loop_idx)
            .view(b, t, self.kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, c), loop_idx)
        h2 = ln2(x)
        return x + self.down_proj(
            F.silu(self.gate_proj(h2, loop_idx)) * self.up_proj(h2, loop_idx), loop_idx
        )

    def export_layer_tensors(self, loop_idx: int) -> dict[str, torch.Tensor]:
        ln1, ln2, q_norm, k_norm = self._norms(loop_idx)
        return {
            "input_layernorm.weight": ln1.weight.detach().cpu(),
            "post_attention_layernorm.weight": ln2.weight.detach().cpu(),
            "self_attn.q_proj.weight": self.q_proj.merged_weight(loop_idx),
            "self_attn.k_proj.weight": self.k_proj.merged_weight(loop_idx),
            "self_attn.v_proj.weight": self.v_proj.merged_weight(loop_idx),
            "self_attn.o_proj.weight": self.o_proj.merged_weight(loop_idx),
            "self_attn.q_norm.weight": q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": self.gate_proj.merged_weight(loop_idx),
            "mlp.up_proj.weight": self.up_proj.merged_weight(loop_idx),
            "mlp.down_proj.weight": self.down_proj.merged_weight(loop_idx),
        }


class LoopedTransformer(nn.Module):
    """Looped Transformer estilo Inkling (prelude -> core x K -> coda) con RRT LoRA opcional."""

    def __init__(
        self,
        vocab: int = 16384,
        width: int = 768,
        heads: int = 12,
        kv_heads: int = 12,
        mlp: int = 2048,
        n_prelude: int = 2,
        n_core: int = 3,
        n_coda: int = 1,
        num_loops: int = 3,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        per_loop_norm: bool | None = None,
        loop_order: str = "block",
        context: int = 1000,
        truncate_bptt: bool = False,
        input_injection: bool = False,
        grt_gate: bool = False,
        grt_noise_std: float = 0.01,
    ) -> None:
        super().__init__()
        assert loop_order in ("block", "layer"), f"loop_order inválido: {loop_order}"
        self.vocab = vocab
        self.width = width
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.mlp = mlp
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.loop_order = loop_order
        self.per_loop_norm = (lora_rank > 0) if per_loop_norm is None else per_loop_norm
        self.truncate_bptt = truncate_bptt
        self.input_injection = input_injection
        self.use_grt_gate = grt_gate
        self.grt_noise_std = grt_noise_std
        self.effective_layers = n_prelude + n_core * num_loops + n_coda

        self.emb = nn.Embedding(vocab, width)
        self.prelude = nn.ModuleList(
            ModernBlock(width, heads, kv_heads, mlp) for _ in range(n_prelude)
        )
        self.core = nn.ModuleList(
            RecursiveBlock(
                width,
                heads,
                kv_heads,
                mlp,
                num_loops=num_loops,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                per_loop_norm=self.per_loop_norm,
            )
            for _ in range(n_core)
        )
        self.coda = nn.ModuleList(
            ModernBlock(width, heads, kv_heads, mlp) for _ in range(n_coda)
        )
        self.ln = RMSNorm(width)

        if input_injection:
            self.inject_norm = RMSNorm(width)
            self.inject_alpha = nn.ParameterList(
                nn.Parameter(torch.zeros(width)) for _ in range(max(num_loops - 1, 0))
            )
        if grt_gate:
            self.grt_gate = nn.Linear(2 * width, width)

        cos, sin = rope_cache(context, self.head_dim, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self._init_weights()

    @property
    def needs_custom_hf(self) -> bool:
        return self.input_injection or self.use_grt_gate

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
        residual_std = 0.02 / math.sqrt(2 * self.effective_layers)
        for name, p in self.named_parameters():
            if name.endswith(
                (
                    "o_proj.weight",
                    "down_proj.weight",
                    "o_proj.base.weight",
                    "down_proj.base.weight",
                )
            ):
                nn.init.normal_(p, 0.0, residual_std)
        for m in self.modules():
            if isinstance(m, LoopLoRALinear) and m.lora_rank > 0:
                for k in range(m.num_loops):
                    nn.init.kaiming_uniform_(m.lora_a[k], a=math.sqrt(5))
                nn.init.zeros_(m.lora_b)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        x = self.emb(idx)
        for block in self.prelude:
            x = block(x, cos, sin)
        x_pre = x
        if self.loop_order == "block":
            for k in range(self.num_loops):
                if (
                    self.truncate_bptt
                    and self.num_loops > 1
                    and k == self.num_loops - 1
                ):
                    x = x.detach()
                if self.input_injection and k >= 1:
                    x = self.inject_norm(
                        x + self.inject_alpha[k - 1].to(x.dtype) * x_pre
                    )
                h_in = x
                for block in self.core:
                    x = block(x, cos, sin, k)
                if self.use_grt_gate:
                    gate_in = torch.cat([h_in, x_pre], dim=-1)
                    if self.training and self.grt_noise_std > 0.0:
                        gate_in = (
                            gate_in + torch.randn_like(gate_in) * self.grt_noise_std
                        )
                    g = torch.sigmoid(self.grt_gate(gate_in))
                    x = h_in + g * (x - h_in)
        else:
            for block in self.core:
                for k in range(self.num_loops):
                    if (
                        self.truncate_bptt
                        and self.num_loops > 1
                        and k == self.num_loops - 1
                    ):
                        x = x.detach()
                    if self.input_injection and k >= 1:
                        x = self.inject_norm(
                            x + self.inject_alpha[k - 1].to(x.dtype) * x_pre
                        )
                    h_in = x
                    x = block(x, cos, sin, k)
                    if self.use_grt_gate:
                        gate_in = torch.cat([h_in, x_pre], dim=-1)
                        if self.training and self.grt_noise_std > 0.0:
                            gate_in = (
                                gate_in + torch.randn_like(gate_in) * self.grt_noise_std
                            )
                        g = torch.sigmoid(self.grt_gate(gate_in))
                        x = h_in + g * (x - h_in)
        for block in self.coda:
            x = block(x, cos, sin)
        return F.linear(self.ln(x), self.emb.weight)

    def unrolled_layer_tensors(self) -> list[dict[str, torch.Tensor]]:
        layers: list[dict[str, torch.Tensor]] = []
        for block in self.prelude:
            layers.append(block.export_layer_tensors())
        if self.loop_order == "block":
            for k in range(self.num_loops):
                for block in self.core:
                    layers.append(block.export_layer_tensors(k))
        else:
            for block in self.core:
                for k in range(self.num_loops):
                    layers.append(block.export_layer_tensors(k))
        for block in self.coda:
            layers.append(block.export_layer_tensors())
        assert len(layers) == self.effective_layers
        return layers


def n_params(model: nn.Module) -> int:
    """Parámetros únicos almacenados en memoria/disco."""
    return sum(p.numel() for p in model.parameters())


def n_executed_params(model: LoopedTransformer) -> int:
    """Parámetros ejecutados por token (contando las K pasadas del core y LoRA activo)."""
    emb_and_ln = model.emb.weight.numel() + sum(
        p.numel() for p in model.ln.parameters()
    )
    prelude_p = sum(p.numel() for p in model.prelude.parameters())
    coda_p = sum(p.numel() for p in model.coda.parameters())

    core_per_pass = 0
    for block in model.core:
        for norm in block._norms(0):
            core_per_pass += sum(p.numel() for p in norm.parameters())
        for lin in (
            block.q_proj,
            block.k_proj,
            block.v_proj,
            block.o_proj,
            block.gate_proj,
            block.up_proj,
            block.down_proj,
        ):
            core_per_pass += sum(p.numel() for p in lin.base.parameters())
            if lin.lora_rank > 0:
                core_per_pass += lin.lora_a[0].numel() + lin.lora_b[0].numel()

    extra = 0
    if model.input_injection and model.num_loops > 1:
        n_inject_calls = (
            model.num_loops - 1
            if model.loop_order == "block"
            else model.n_core * (model.num_loops - 1)
        )
        extra += n_inject_calls * (
            sum(p.numel() for p in model.inject_norm.parameters()) + model.width
        )
    if model.use_grt_gate:
        n_gate_calls = (
            model.num_loops
            if model.loop_order == "block"
            else model.n_core * model.num_loops
        )
        extra += n_gate_calls * sum(p.numel() for p in model.grt_gate.parameters())

    return emb_and_ln + prelude_p + model.num_loops * core_per_pass + coda_p + extra
