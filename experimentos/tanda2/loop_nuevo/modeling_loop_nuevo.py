"""Modelo Hugging Face autocontenido para LoopedTransformer con L2 (input injection) o L3 (GRT gate).

Se copia dentro de cada checkpoint junto a `configuration_loop_nuevo.py` para carga directa con
`AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` y evaluación en `lm-eval`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_loop_nuevo import LoopNuevoConfig
except ImportError:
    from configuration_loop_nuevo import LoopNuevoConfig


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def _rope_cache(
    length: int, head_dim: int, device: torch.device | str, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class _ModernBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads

        self.ln1 = _RMSNorm(width, eps=eps)
        self.ln2 = _RMSNorm(width, eps=eps)
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, eps=eps)
        self.k_norm = _RMSNorm(self.head_dim, eps=eps)

        self.gate_proj = nn.Linear(width, mlp, bias=False)
        self.up_proj = nn.Linear(width, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, width, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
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
        q, k = _rotate(q, cos, sin).to(v.dtype), _rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, c))
        h2 = self.ln2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class LoopNuevoForCausalLM(PreTrainedModel):
    config_class = LoopNuevoConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False

    def __init__(self, config: LoopNuevoConfig) -> None:
        super().__init__(config)
        width = config.hidden_size
        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        mlp = config.intermediate_size
        eps = config.rms_norm_eps

        self.emb = nn.Embedding(config.vocab_size, width)
        self.prelude = nn.ModuleList(
            _ModernBlock(width, heads, kv_heads, mlp, eps=eps)
            for _ in range(config.n_prelude)
        )
        n_core_blocks = (
            config.n_core * config.num_loops if config.unrolled_core else config.n_core
        )
        self.core = nn.ModuleList(
            _ModernBlock(width, heads, kv_heads, mlp, eps=eps)
            for _ in range(n_core_blocks)
        )
        self.coda = nn.ModuleList(
            _ModernBlock(width, heads, kv_heads, mlp, eps=eps)
            for _ in range(config.n_coda)
        )
        self.ln = _RMSNorm(width, eps=eps)

        if config.input_injection:
            self.inject_norm = _RMSNorm(width, eps=eps)
            self.inject_alpha = nn.ParameterList(
                nn.Parameter(torch.zeros(width))
                for _ in range(max(config.num_loops - 1, 0))
            )
        if config.grt_gate:
            self.grt_gate = nn.Linear(2 * width, width)

        cos, sin = _rope_cache(
            config.max_position_embeddings,
            config.head_dim,
            "cpu",
            base=config.rope_theta,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        pass

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.emb = value

    def _core_block(self, block_idx: int, loop_idx: int) -> _ModernBlock:
        if self.config.unrolled_core:
            if self.config.loop_order == "block":
                return self.core[loop_idx * self.config.n_core + block_idx]
            return self.core[block_idx * self.config.num_loops + loop_idx]
        return self.core[block_idx]

    def _ensure_rope(self, needed: int, device: torch.device) -> None:
        if self.cos.shape[0] < needed or self.cos.device != device:
            length = max(needed, self.cos.shape[0])
            cos, sin = _rope_cache(
                length, self.config.head_dim, device, base=self.config.rope_theta
            )
            self.cos = cos
            self.sin = sin

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        _, t = input_ids.shape
        device = input_ids.device

        has_padding = attention_mask is not None and not bool(
            torch.all(attention_mask == 1)
        )
        attn_mask: torch.Tensor | None = None
        if has_padding:
            assert attention_mask is not None
            if position_ids is None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.clamp(min=0)
            max_pos = int(position_ids.max().item()) + 1
            self._ensure_rope(max_pos, device)
            cos = self.cos[position_ids].unsqueeze(1)
            sin = self.sin[position_ids].unsqueeze(1)
            causal = torch.ones((t, t), dtype=torch.bool, device=device).tril()
            key_valid = attention_mask.bool()[:, None, None, :]
            diag = torch.eye(t, dtype=torch.bool, device=device)[None, None, :, :]
            attn_mask = (causal[None, None, :, :] & key_valid) | (
                diag & ~attention_mask.bool()[:, None, :, None]
            )
        elif position_ids is not None:
            max_pos = int(position_ids.max().item()) + 1
            self._ensure_rope(max_pos, device)
            cos = self.cos[position_ids].unsqueeze(1)
            sin = self.sin[position_ids].unsqueeze(1)
        else:
            self._ensure_rope(t, device)
            cos, sin = self.cos[:t], self.sin[:t]

        x = self.emb(input_ids)
        for block in self.prelude:
            x = block(x, cos, sin, attn_mask)
        x_pre = x

        cfg = self.config
        if cfg.loop_order == "block":
            for k in range(cfg.num_loops):
                if cfg.input_injection and k >= 1:
                    x = self.inject_norm(x + self.inject_alpha[k - 1].to(x.dtype) * x_pre)
                h_in = x
                for i in range(cfg.n_core):
                    x = self._core_block(i, k)(x, cos, sin, attn_mask)
                if cfg.grt_gate:
                    gate_in = torch.cat([h_in, x_pre], dim=-1)
                    if self.training and cfg.grt_noise_std > 0.0:
                        gate_in = gate_in + torch.randn_like(gate_in) * cfg.grt_noise_std
                    g = torch.sigmoid(self.grt_gate(gate_in))
                    x = h_in + g * (x - h_in)
        else:
            for i in range(cfg.n_core):
                for k in range(cfg.num_loops):
                    if cfg.input_injection and k >= 1:
                        x = self.inject_norm(
                            x + self.inject_alpha[k - 1].to(x.dtype) * x_pre
                        )
                    h_in = x
                    x = self._core_block(i, k)(x, cos, sin, attn_mask)
                    if cfg.grt_gate:
                        gate_in = torch.cat([h_in, x_pre], dim=-1)
                        if self.training and cfg.grt_noise_std > 0.0:
                            gate_in = (
                                gate_in + torch.randn_like(gate_in) * cfg.grt_noise_std
                            )
                        g = torch.sigmoid(self.grt_gate(gate_in))
                        x = h_in + g * (x - h_in)

        for block in self.coda:
            x = block(x, cos, sin, attn_mask)

        logits = F.linear(self.ln(x), self.emb.weight)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return CausalLMOutputWithPast(loss=loss, logits=logits)
