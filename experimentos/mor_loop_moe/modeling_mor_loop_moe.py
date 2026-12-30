"""MoR-Loop-MoE: Mixture-of-Recursions (profundidad dinámica por token) sobre LOOM-MoE.

Combina:
- Núcleo compartido de 4 capas con pool ampliado de 48 expertos y routers independientes por vuelta (LOOM).
- Routers ligeros de profundidad por token (100% causales, sin fuga futura) que deciden tras cada vuelta
  qué tokens salen temprano (1 vuelta) y cuáles continúan a las vueltas 2 y 3 (hasta 16 capas efectivas).
- Ejecución dispersa del bloque MoE solo sobre los tokens activos en cada vuelta + DepthAttnRes final.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class MoRLoopMoEConfig(PretrainedConfig):
    model_type = "mor_loop_moe"

    def __init__(self, **kw):
        defaults = dict(
            vocab_size=16384,
            hidden_size=512,
            num_prelude_layers=2,
            num_core_layers=4,
            max_loops=3,
            num_epilogue_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            moe_intermediate_size=512,
            n_outer_experts=32,
            n_core_experts=48,
            n_shared_experts=1,
            num_experts_per_tok=2,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            max_position_embeddings=1000,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            use_cache=False,
            # Mixture-of-Recursions
            target_mean_loops=1.45,
            depth_threshold=0.5,
            depth_loss_weight=0.05,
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


class UntiedGQAAttention(nn.Module):
    def __init__(self, c: MoRLoopMoEConfig, use_vres: bool = False):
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


class SparseMultiLoopMoEPool(nn.Module):
    """Pool de expertos SwiGLU con soporte de máscara activa por token (MoR) y router por vuelta."""

    def __init__(self, d: int, h: int, n_experts: int, top_k: int, n_shared: int, num_routers: int = 1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_shared = n_shared
        self.num_routers = num_routers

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

    def _run_flat(self, flat: torch.Tensor, loop_idx: int) -> torch.Tensor:
        n_tok, d = flat.shape
        if n_tok == 0:
            return flat.new_zeros((0, d))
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

        return out_flat

    def forward(self, x: torch.Tensor, loop_idx: int = 0, active_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        if active_mask is None:
            return self._run_flat(flat, loop_idx).view(b, t, d)

        mask_flat = active_mask.reshape(-1) > 0.5
        active_idx = mask_flat.nonzero(as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return torch.zeros_like(x)
        sub_out = self._run_flat(flat.index_select(0, active_idx), loop_idx)
        out_flat = torch.zeros_like(flat)
        out_flat.index_copy_(0, active_idx, sub_out)
        return out_flat.view(b, t, d)

    @torch.no_grad()
    def update_balance_bias(self, gamma: float) -> None:
        for r in range(self.num_routers):
            total = self._last_counts[r].sum()
            if total.item() > 0 and gamma > 0.0:
                avg = total / self.n_experts
                self.e_score_correction_bias[r].add_(gamma * torch.sign(avg - self._last_counts[r]))
        self._last_counts.zero_()


class OuterLayer(nn.Module):
    def __init__(self, c: MoRLoopMoEConfig, use_vres: bool = False):
        super().__init__()
        self.attn_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.attn = UntiedGQAAttention(c, use_vres=use_vres)
        self.mlp_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = SparseMultiLoopMoEPool(
            c.hidden_size, c.moe_intermediate_size, c.n_outer_experts, c.num_experts_per_tok, c.n_shared_experts, num_routers=1
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v0: torch.Tensor | None = None):
        a, v_raw = self.attn(self.attn_norm(x), cos, sin, v0=v0)
        x = x + a
        x = x + self.mlp(self.mlp_norm(x), loop_idx=0)
        return x, v_raw


class CoreMoRLayer(nn.Module):
    """Capa del núcleo recursivo: atención propia por vuelta + pool de expertos compartido y disperso."""

    def __init__(self, c: MoRLoopMoEConfig):
        super().__init__()
        k = c.max_loops
        self.attns = nn.ModuleList(UntiedGQAAttention(c, use_vres=True) for _ in range(k))
        self.attn_norms = nn.ModuleList(RMSNorm(c.hidden_size, eps=c.rms_norm_eps) for _ in range(k))
        self.mlp_norms = nn.ModuleList(RMSNorm(c.hidden_size, eps=c.rms_norm_eps) for _ in range(k))
        self.mlp = SparseMultiLoopMoEPool(
            c.hidden_size, c.moe_intermediate_size, c.n_core_experts, c.num_experts_per_tok, c.n_shared_experts, num_routers=k
        )
        self.res_attn_scale = nn.Parameter(torch.ones(k))
        self.res_mlp_scale = nn.Parameter(torch.ones(k))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor,
        loop_idx: int,
        gate_st: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a, _ = self.attns[loop_idx](self.attn_norms[loop_idx](x), cos, sin, v0=v0)
        if gate_st is not None:
            g = gate_st.unsqueeze(-1).to(x.dtype)
            x = x + g * self.res_attn_scale[loop_idx].to(x.dtype) * a
            m = self.mlp(self.mlp_norms[loop_idx](x), loop_idx=loop_idx, active_mask=gate_st)
            x = x + g * self.res_mlp_scale[loop_idx].to(x.dtype) * m
        else:
            x = x + self.res_attn_scale[loop_idx].to(x.dtype) * a
            m = self.mlp(self.mlp_norms[loop_idx](x), loop_idx=loop_idx)
            x = x + self.res_mlp_scale[loop_idx].to(x.dtype) * m
        return x


class DepthAttnRes(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(states, dim=0)
        normed = rms_norm(stacked, eps=self.eps)
        scores = torch.einsum("s b t d, d -> s b t", normed.float(), self.query.float())
        weights = F.softmax(scores, dim=0).to(stacked.dtype)
        return (stacked * weights.unsqueeze(-1)).sum(dim=0)


class MoRLoopMoEForCausalLM(PreTrainedModel):
    config_class = MoRLoopMoEConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: MoRLoopMoEConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList(
            OuterLayer(config, use_vres=(i > 0)) for i in range(config.num_prelude_layers)
        )
        self.core = nn.ModuleList(CoreMoRLayer(config) for _ in range(config.num_core_layers))
        self.epilogue = nn.ModuleList(OuterLayer(config, use_vres=True) for _ in range(config.num_epilogue_layers))

        # Routers de profundidad (max_loops - 1 decisiones binarias causales por token)
        self.depth_routers = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, bias=True) for _ in range(max(0, config.max_loops - 1))
        )
        self.depth_res = DepthAttnRes(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.last_mean_loops: float = 1.0
        self.last_depth_aux_loss: torch.Tensor | None = None

        self.apply(self._init_weights)
        # Inicializar sesgos de los routers de profundidad para arrancar cerca del objetivo (~1.45 vueltas)
        for r, router in enumerate(self.depth_routers):
            nn.init.constant_(router.bias, -0.4 - 0.6 * r)
        self.post_init()

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, SparseMultiLoopMoEPool):
            nn.init.normal_(m.gate_up_proj, std=0.02)
            eff = self.config.num_prelude_layers + self.config.num_core_layers * self.config.max_loops + self.config.num_epilogue_layers
            nn.init.normal_(m.down_proj, std=0.02 / math.sqrt(2 * eff))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, v):
        self.embed_tokens = v

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, v):
        self.lm_head = v

    def update_moe_balance(self, gamma: float) -> None:
        for l in self.prelude:
            l.mlp.update_balance_bias(gamma)
        for l in self.core:
            l.mlp.update_balance_bias(gamma)
        for l in self.epilogue:
            l.mlp.update_balance_bias(gamma)

    def _rope(self, t: int, device: torch.device, dtype: torch.dtype):
        pos = torch.arange(t, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        return freqs.cos().to(dtype)[None, None], freqs.sin().to(dtype)[None, None]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kw,
    ):
        _, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope(t, x.device, x.dtype)

        states = [x]
        v0 = None
        for i, layer in enumerate(self.prelude):
            x, v_raw = layer(x, cos, sin, v0=v0)
            if i == 0:
                v0 = v_raw
        states.append(x)

        # Vuelta 0: 100% de los tokens
        for layer in self.core:
            x = layer(x, cos, sin, v0=v0, loop_idx=0, gate_st=None)
        states.append(x)

        # Vueltas 1 .. max_loops-1: profundidad dinámica causal por token (MoR)
        cum_prob = torch.ones(input_ids.shape, device=x.device, dtype=torch.float32)
        cum_hard = torch.ones(input_ids.shape, device=x.device, dtype=torch.float32)
        expected_loops = torch.ones(input_ids.shape, device=x.device, dtype=torch.float32)
        hard_loops = torch.ones(input_ids.shape, device=x.device, dtype=torch.float32)

        for r in range(1, self.config.max_loops):
            router = self.depth_routers[r - 1]
            # Decisión estrictamente causal sobre x[:, t]
            logit = router(rms_norm(x, eps=self.config.rms_norm_eps)).squeeze(-1).float()
            p_step = torch.sigmoid(logit)
            cum_prob = cum_prob * p_step
            hard_step = (p_step >= self.config.depth_threshold).float()
            cum_hard = cum_hard * hard_step
            # Estimador straight-through: forward binario (disperso real), backward suave
            gate_st = (cum_hard - cum_prob).detach() + cum_prob

            expected_loops = expected_loops + cum_prob
            hard_loops = hard_loops + cum_hard

            for layer in self.core:
                x = layer(x, cos, sin, v0=v0, loop_idx=r, gate_st=gate_st)
            states.append(x)

        mean_soft = expected_loops.mean()
        self.last_mean_loops = float(hard_loops.mean().item())
        self.last_depth_aux_loss = (mean_soft - float(self.config.target_mean_loops)) ** 2

        x = self.depth_res(states)
        for layer in self.epilogue:
            x, _ = layer(x, cos, sin, v0=v0)

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            ce = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
            )
            loss = ce + float(self.config.depth_loss_weight) * self.last_depth_aux_loss
        return CausalLMOutputWithPast(loss=loss, logits=logits)
