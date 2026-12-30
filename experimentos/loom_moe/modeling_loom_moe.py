"""LOOM-MoE: Looped Mixture-of-Experts con expertos aplanados, atención sin compartir y router por vuelta.

Implementa los principios de:
- 'How to Loop MoE: Flatten the Experts, Untie the Attention' (sept. 2026):
  atención única por profundidad + pool compartido y ampliado de expertos (48e en el núcleo).
- 'LOOM: Looping Beyond Twice' (oct. 2026):
  router independiente + bias de balanceo independiente + escala residual aprendida por vuelta.
- DepthAttnRes entre etapas (entrada, preludio, vuelta 1, vuelta 2) para evitar la deriva de profundidad.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class LoomMoEConfig(PretrainedConfig):
    model_type = "loom_moe"

    def __init__(self, **kw):
        defaults = dict(
            vocab_size=16384,
            hidden_size=512,
            num_prelude_layers=2,
            num_core_layers=4,
            num_loops=2,
            num_epilogue_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            moe_intermediate_size=512,
            n_outer_experts=32,   # preludio y epílogo
            n_core_experts=48,    # núcleo compartido aplanado (iso-parámetros vs 12L×32e)
            n_shared_experts=1,
            num_experts_per_tok=2,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            max_position_embeddings=1000,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            use_cache=False,
        )
        super().__init__(**(defaults | kw))

    @property
    def num_effective_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers * self.num_loops + self.num_epilogue_layers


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


class UntiedGQAAttention(nn.Module):
    """Atención GQA única por profundidad efectiva con QK-Norm, RoPE y Value Residual v0."""

    def __init__(self, c: LoomMoEConfig, use_vres: bool = False):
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
        self.v_res_alpha = nn.Parameter(torch.tensor(0.0)) if use_vres else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v0: torch.Tensor | None = None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = v
        if self.v_res_alpha is not None and v0 is not None:
            lam = self.v_res_alpha.sigmoid().to(v.dtype) * 0.5
            v = (1.0 - lam) * v + lam * v0
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1)), v_raw


class MultiLoopMoEPool(nn.Module):
    """Pool de expertos SwiGLU con un router y bias de balanceo propios por vuelta (LOOM)."""

    def __init__(self, d: int, h: int, n_experts: int, top_k: int, n_shared: int, num_routers: int = 1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_shared = n_shared
        self.num_routers = num_routers

        # Un router + bias de balanceo independiente por cada vuelta (evita colapso de expertos)
        self.routers = nn.ModuleList(nn.Linear(d, n_experts, bias=False) for _ in range(num_routers))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_routers, n_experts, dtype=torch.float32))
        self.register_buffer("_last_counts", torch.zeros(num_routers, n_experts, dtype=torch.float32), persistent=False)

        self.gate_up_proj = nn.Parameter(torch.empty(n_experts, 2 * h, d))
        self.down_proj = nn.Parameter(torch.empty(n_experts, d, h))

        if n_shared > 0:
            sh = h * n_shared
            self.shared_gate_proj = nn.Linear(d, sh, bias=False)
            self.shared_up_proj = nn.Linear(d, sh, bias=False)
            self.shared_down_proj = nn.Linear(sh, d, bias=False)
        else:
            self.shared_gate_proj = None

    def forward(self, x: torch.Tensor, loop_idx: int = 0) -> torch.Tensor:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        n_tok = flat.size(0)
        router = self.routers[loop_idx]

        with torch.amp.autocast(flat.device.type, enabled=False):
            logits = F.linear(flat.float(), router.weight.float())
            scores = logits.sigmoid()
            scores_for_choice = scores + self.e_score_correction_bias[loop_idx].float().unsqueeze(0)
            _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)
            topk_weight = scores.gather(1, topk_idx)
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        if self.training:
            with torch.no_grad():
                hist = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                self._last_counts[loop_idx].add_(hist)

        exp_ids = topk_idx.reshape(-1)
        tok_ids = torch.arange(n_tok, device=flat.device).repeat_interleave(self.top_k)
        weights = topk_weight.reshape(-1).to(flat.dtype)

        order = exp_ids.argsort()
        sorted_exp = exp_ids[order]
        sorted_tok = tok_ids[order]
        sorted_w = weights[order]
        sorted_x = flat[sorted_tok]
        counts = torch.bincount(sorted_exp, minlength=self.n_experts)

        if flat.is_cuda and flat.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
            offs = counts.cumsum(0, dtype=torch.int32)
            gu = F.grouped_mm(sorted_x, self.gate_up_proj.to(flat.dtype).transpose(1, 2), offs=offs)
            g, u = gu.chunk(2, dim=-1)
            out_sorted = F.grouped_mm(F.silu(g) * u, self.down_proj.to(flat.dtype).transpose(1, 2), offs=offs)
        else:
            chunks = sorted_x.split(counts.tolist(), dim=0)
            outs = []
            for e_idx, chunk in enumerate(chunks):
                if chunk.size(0) == 0:
                    continue
                gu = F.linear(chunk, self.gate_up_proj[e_idx].to(chunk.dtype))
                g, u = gu.chunk(2, dim=-1)
                outs.append(F.linear(F.silu(g) * u, self.down_proj[e_idx].to(chunk.dtype)))
            out_sorted = torch.cat(outs, dim=0) if outs else flat.new_empty((0, d))

        out_sorted = out_sorted * sorted_w.unsqueeze(-1)
        routed = flat.new_zeros((n_tok, d))
        routed.index_add_(0, sorted_tok, out_sorted)

        if self.shared_gate_proj is not None:
            shared = self.shared_down_proj(F.silu(self.shared_gate_proj(flat)) * self.shared_up_proj(flat))
            routed = routed + shared

        return routed.view(b, t, d)

    @torch.no_grad()
    def update_balance_bias(self, gamma: float) -> None:
        for loop_idx in range(self.num_routers):
            total = self._last_counts[loop_idx].sum()
            if gamma > 0.0 and total > 0:
                avg = total / float(self.n_experts)
                delta = torch.sign(avg - self._last_counts[loop_idx]) * gamma
                self.e_score_correction_bias[loop_idx].add_(delta)
            self._last_counts[loop_idx].zero_()


class DepthAttnRes(nn.Module):
    """Atención ligera en profundidad sobre los estados de etapas anteriores."""

    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(d))

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        # states: lista de S tensores (B, T, D)
        stacked = torch.stack(states, dim=0)  # (S, B, T, D)
        keys = rms_norm(stacked, eps=1e-6)
        scores = torch.einsum("d,sbtd->sbt", self.q.to(keys.dtype), keys) * (keys.size(-1) ** -0.5)
        w = scores.float().softmax(dim=0).to(stacked.dtype)
        return (stacked * w.unsqueeze(-1)).sum(dim=0)


class OuterBlock(nn.Module):
    """Bloque único de preludio o epílogo."""

    def __init__(self, c: LoomMoEConfig, use_vres: bool):
        super().__init__()
        self.in_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.attn = UntiedGQAAttention(c, use_vres=use_vres)
        self.mlp_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = MultiLoopMoEPool(
            c.hidden_size, c.moe_intermediate_size, c.n_outer_experts, c.num_experts_per_tok, c.n_shared_experts, num_routers=1
        )

    def forward(self, x, cos, sin, v0):
        a, v_raw = self.attn(self.in_norm(x), cos, sin, v0)
        x = x + a
        x = x + self.mlp(self.mlp_norm(x), loop_idx=0)
        return x, v_raw


class LoomCoreBlock(nn.Module):
    """Bloque del núcleo looped: atención + normas sin compartir por vuelta, pool de 48 expertos compartido."""

    def __init__(self, c: LoomMoEConfig):
        super().__init__()
        self.num_loops = c.num_loops
        # Atención y normas desacopladas por vuelta ('Untie the Attention')
        self.in_norms = nn.ModuleList(RMSNorm(c.hidden_size, eps=c.rms_norm_eps) for _ in range(c.num_loops))
        self.attns = nn.ModuleList(UntiedGQAAttention(c, use_vres=True) for _ in range(c.num_loops))
        self.mlp_norms = nn.ModuleList(RMSNorm(c.hidden_size, eps=c.rms_norm_eps) for _ in range(c.num_loops))
        # Escala residual aprendida por vuelta (LOOM: evita deriva de varianza)
        self.loop_attn_scale = nn.Parameter(torch.ones(c.num_loops))
        self.loop_mlp_scale = nn.Parameter(torch.ones(c.num_loops))
        # Pool compartido de expertos aplanados (48e) con router distinto por vuelta
        self.mlp = MultiLoopMoEPool(
            c.hidden_size,
            c.moe_intermediate_size,
            c.n_core_experts,
            c.num_experts_per_tok,
            c.n_shared_experts,
            num_routers=c.num_loops,
        )

    def forward(self, x, cos, sin, v0, loop_idx: int):
        a, _ = self.attns[loop_idx](self.in_norms[loop_idx](x), cos, sin, v0)
        x = x + self.loop_attn_scale[loop_idx].to(x.dtype) * a
        m = self.mlp(self.mlp_norms[loop_idx](x), loop_idx=loop_idx)
        x = x + self.loop_mlp_scale[loop_idx].to(x.dtype) * m
        return x


class LoomMoEForCausalLM(PreTrainedModel):
    config_class = LoomMoEConfig
    _supports_sdpa = True
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: LoomMoEConfig):
        super().__init__(config)
        c = config
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.prelude = nn.ModuleList(OuterBlock(c, use_vres=(i > 0)) for i in range(c.num_prelude_layers))
        self.core = nn.ModuleList(LoomCoreBlock(c) for _ in range(c.num_core_layers))
        self.epilogue = nn.ModuleList(OuterBlock(c, use_vres=True) for _ in range(c.num_epilogue_layers))

        # DepthAttnRes al inicio de cada vuelta del núcleo y al entrar en el epílogo
        self.stage_attn_res = nn.ModuleList(DepthAttnRes(c.hidden_size) for _ in range(c.num_loops + 1))
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._init_weights_custom()
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights_custom(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_effective_layers)
        for name, p in self.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name.endswith("weight") and "norm" in name:
                nn.init.ones_(p)
        for blk in list(self.prelude) + list(self.epilogue):
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.down_proj, mean=0.0, std=res_std)
            if blk.mlp.shared_down_proj is not None:
                nn.init.normal_(blk.mlp.shared_down_proj.weight, mean=0.0, std=res_std)
        for blk in self.core:
            for attn in blk.attns:
                nn.init.normal_(attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.down_proj, mean=0.0, std=res_std)
            if blk.mlp.shared_down_proj is not None:
                nn.init.normal_(blk.mlp.shared_down_proj.weight, mean=0.0, std=res_std)
            blk.loop_attn_scale.data.fill_(1.0)
            blk.loop_mlp_scale.data.fill_(1.0)
        for dar in self.stage_attn_res:
            dar.q.data.zero_()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def tie_weights(self):
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def update_moe_balance(self, gamma: float) -> None:
        for blk in list(self.prelude) + list(self.core) + list(self.epilogue):
            blk.mlp.update_balance_bias(gamma)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        pos = torch.arange(t, device=input_ids.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]

        stages = [x]
        v0 = None
        for i, blk in enumerate(self.prelude):
            x, v_raw = blk(x, cos, sin, v0)
            if i == 0:
                v0 = v_raw
        stages.append(x)

        for loop_idx in range(self.config.num_loops):
            x = self.stage_attn_res[loop_idx](stages)
            for blk in self.core:
                x = blk(x, cos, sin, v0, loop_idx=loop_idx)
            stages.append(x)

        x = self.stage_attn_res[self.config.num_loops](stages)
        for blk in self.epilogue:
            x, _ = blk(x, cos, sin, v0)

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits)
