"""Soft-MTP: Multi-Token Prediction Done Right (oct. 2026) sobre MoE fino 32e.

Añade cabezas ligeras paralelas para predecir t+2 y t+3 durante el entrenamiento mediante
autodestilación KL suave (con temperatura y stop-gradient en el teacher principal) + anclaje CE
aislado por <eos>. Coste cero en inferencia (lm_eval solo usa la cabeza principal).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class SoftMTPConfig(PretrainedConfig):
    model_type = "soft_mtp"

    def __init__(self, **kw):
        defaults = dict(
            vocab_size=16384,
            hidden_size=512,
            num_hidden_layers=12,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            moe_intermediate_size=512,
            n_routed_experts=32,
            n_shared_experts=1,
            num_experts_per_tok=2,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            max_position_embeddings=1000,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            use_cache=False,
            # Hiperparámetros de Soft-MTP
            mtp_heads=2,          # predice t+2 y t+3 además de t+1
            mtp_weight=0.25,      # peso total de las cabezas MTP en la loss
            mtp_kl_ratio=0.80,    # 80% autodestilación KL suave + 20% CE anclaje
            mtp_temp=1.5,
        )
        super().__init__(**(defaults | kw))


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    out = F.rms_norm(x.float(), (x.size(-1),), eps=eps).to(x.dtype)
    if weight is not None:
        out = out * weight.to(x.dtype)
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class GQAAttention(nn.Module):
    def __init__(self, c: SoftMTPConfig):
        super().__init__()
        self.num_heads = c.num_attention_heads
        self.num_kv_heads = c.num_key_value_heads
        self.head_dim = c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=c.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class FineMoEMLP(nn.Module):
    def __init__(self, c: SoftMTPConfig):
        super().__init__()
        self.n_experts = c.n_routed_experts
        self.top_k = c.num_experts_per_tok
        self.n_shared = c.n_shared_experts
        d = c.hidden_size
        h = c.moe_intermediate_size

        self.router = nn.Linear(d, self.n_experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_last_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)

        self.gate_up_proj = nn.Parameter(torch.empty(self.n_experts, 2 * h, d))
        self.down_proj = nn.Parameter(torch.empty(self.n_experts, d, h))

        if self.n_shared > 0:
            sh = h * self.n_shared
            self.shared_gate_proj = nn.Linear(d, sh, bias=False)
            self.shared_up_proj = nn.Linear(d, sh, bias=False)
            self.shared_down_proj = nn.Linear(sh, d, bias=False)
        else:
            self.shared_gate_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        n_tok = flat.size(0)

        with torch.amp.autocast(flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            scores = logits.sigmoid()
            scores_for_choice = scores + self.e_score_correction_bias.float().unsqueeze(0)
            _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)
            topk_weight = scores.gather(1, topk_idx)
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        if self.training:
            with torch.no_grad():
                hist = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                self._last_counts.add_(hist)

        exp_ids = topk_idx.reshape(-1)
        tok_ids = torch.arange(n_tok, device=flat.device).repeat_interleave(self.top_k)
        weights = topk_weight.reshape(-1).to(flat.dtype)

        order = torch.argsort(exp_ids, stable=False)
        sorted_exp = exp_ids[order]
        sorted_tok = tok_ids[order]
        sorted_w = weights[order]
        sorted_x = flat.index_select(0, sorted_tok)

        counts = torch.bincount(sorted_exp, minlength=self.n_experts).tolist()
        out_flat = torch.zeros_like(flat)

        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = sorted_x[offset : offset + cnt]
            gu = F.linear(xe, self.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            ye = F.linear(F.silu(g) * u, self.down_proj[e])
            ye = ye * sorted_w[offset : offset + cnt].unsqueeze(-1)
            out_flat.index_add_(0, sorted_tok[offset : offset + cnt], ye)
            offset += cnt

        if self.shared_gate_proj is not None:
            shared = self.shared_down_proj(F.silu(self.shared_gate_proj(flat)) * self.shared_up_proj(flat))
            out_flat = out_flat + shared

        return out_flat.view(b, t, d)

    @torch.no_grad()
    def update_balance_bias(self, gamma: float) -> None:
        total = self._last_counts.sum()
        if total.item() > 0 and gamma > 0.0:
            avg = total / self.n_experts
            self.e_score_correction_bias.add_(gamma * torch.sign(avg - self._last_counts))
        self._last_counts.zero_()


class MoEBlock(nn.Module):
    def __init__(self, c: SoftMTPConfig):
        super().__init__()
        self.attn_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.attn = GQAAttention(c)
        self.mlp_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = FineMoEMLP(c)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class SoftMTPHead(nn.Module):
    """Proyección residual ligera para predecir t+k compartiendo lm_head."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.norm = RMSNorm(d, eps=eps)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.proj(self.norm(h))


class SoftMTPForCausalLM(PreTrainedModel):
    config_class = SoftMTPConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: SoftMTPConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(MoEBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_heads = nn.ModuleList(
            SoftMTPHead(config.hidden_size, eps=config.rms_norm_eps) for _ in range(config.mtp_heads)
        )

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.apply(self._init_weights)
        self.post_init()

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, FineMoEMLP):
            nn.init.normal_(m.gate_up_proj, std=0.02)
            nn.init.normal_(m.down_proj, std=0.02 / math.sqrt(2 * self.config.num_hidden_layers))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, v):
        self.embed_tokens = v

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, v):
        self.lm_head = v

    def update_moe_balance(self, gamma: float) -> None:
        for layer in self.layers:
            layer.mlp.update_balance_bias(gamma)

    def _rope(self, t: int, device: torch.device, dtype: torch.dtype):
        pos = torch.arange(t, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        return freqs.cos().to(dtype)[None, None], freqs.sin().to(dtype)[None, None]

    def compute_soft_mtp_loss(
        self,
        h_norm: torch.Tensor,
        main_logits: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula (ce_ntp, loss_total) con Soft-MTP aislado por <eos>."""
        ce_ntp = F.cross_entropy(main_logits.reshape(-1, main_logits.size(-1)).float(), targets.reshape(-1))
        if len(self.mtp_heads) == 0 or h_norm.size(1) <= 2:
            return ce_ntp, ce_ntp

        eos_id = self.config.eos_token_id
        temp = float(self.config.mtp_temp)
        kl_ratio = float(self.config.mtp_kl_ratio)
        mtp_total = main_logits.new_zeros((), dtype=torch.float32)

        # Máscara de mismo documento: ningún <eos> entre la posición actual y la futura
        not_eos = (input_ids != eos_id) & (targets != eos_id)

        for idx, head in enumerate(self.mtp_heads):
            shift = idx + 1  # idx=0 -> predice targets[:, 1:] (t+2); idx=1 -> t+3
            if h_norm.size(1) <= shift:
                break
            h_k = head(h_norm[:, :-shift])
            logits_k = self.lm_head(h_k).float()
            tgt_k = targets[:, shift:]

            # Válido solo si no hay <eos> intermedio en [t .. t+shift-1]
            valid = not_eos[:, :-shift].clone()
            for s in range(1, shift):
                valid = valid & not_eos[:, s : h_norm.size(1) - shift + s]
            valid_f = valid.float()
            denom = valid_f.sum().clamp_min(1.0)

            # 1) Autodestilación KL suave desde el teacher principal en posición t+shift (stop-grad)
            teacher_logits = main_logits[:, shift:].detach().float()
            p_teacher = F.softmax(teacher_logits / temp, dim=-1)
            log_p_student = F.log_softmax(logits_k / temp, dim=-1)
            kl_per_tok = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1) * (temp * temp)
            kl_loss = (kl_per_tok * valid_f).sum() / denom

            # 2) Anclaje CE suave sobre el token real t+shift+1
            ce_per_tok = F.cross_entropy(
                logits_k.reshape(-1, logits_k.size(-1)),
                tgt_k.reshape(-1),
                reduction="none",
            ).view_as(valid_f)
            ce_k = (ce_per_tok * valid_f).sum() / denom

            mtp_total = mtp_total + (kl_ratio * kl_loss + (1.0 - kl_ratio) * ce_k) / len(self.mtp_heads)

        total_loss = ce_ntp + float(self.config.mtp_weight) * mtp_total
        return ce_ntp, total_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_hidden: bool = False,
        **kw,
    ):
        _, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope(t, x.device, x.dtype)

        for layer in self.layers:
            x = layer(x, cos, sin)

        h_norm = self.norm(x)
        logits = self.lm_head(h_norm)

        loss = None
        if labels is not None:
            _, loss = self.compute_soft_mtp_loss(
                h_norm[:, :-1],
                logits[:, :-1],
                input_ids[:, :-1],
                labels[:, 1:],
            )
        if return_hidden:
            return logits, h_norm
        return CausalLMOutputWithPast(loss=loss, logits=logits)
