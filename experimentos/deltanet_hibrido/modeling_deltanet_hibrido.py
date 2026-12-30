"""DeltaNet-Híbrido: Gated DeltaNet (regla delta con olvido y WY chunkwise) + Atención GQA 3:1 sobre MoE 32e.

Reemplaza 9 de las 12 capas de atención por capas recurrentes Gated DeltaNet con:
- Convolución causal corta (k=4) aislada por <eos> sobre Q/K/V.
- Normalización L2 de Q y K (estabilidad garantizada de I - beta * k k^T).
- Regla delta con compuerta de olvido alpha_t y tasa de escritura beta_t, con reseteo en <eos>.
- Algoritmo paralelo por chunks (representación WY con solve_triangular) en PyTorch puro.
- Capas de atención GQA completa en las capas 3, 7 y 11 (proporción 3:1).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class DeltaNetHibridoConfig(PretrainedConfig):
    model_type = "deltanet_hibrido"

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
            # Híbrido 3:1 -> atención GQA en capas 3, 7, 11; Gated DeltaNet en el resto
            attn_layers=(3, 7, 11),
            deltanet_chunk_size=32,
            deltanet_conv_kernel=4,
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


def gated_deltanet_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Referencia exacta paso a paso (FP32) para validación en tests unitarios.

    q, k, v: (B, H, T, D); alpha, beta: (B, H, T)
    S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    o_t = S_t @ q_t
    """
    b, h, t, d = q.shape
    qf, kf, vf = q.float(), k.float(), v.float()
    af, bf = alpha.float(), beta.float()
    S = qf.new_zeros((b, h, d, d))
    outs = []
    for i in range(t):
        qi = qf[:, :, i]          # (B, H, D)
        ki = kf[:, :, i]          # (B, H, D)
        vi = vf[:, :, i]          # (B, H, D)
        ai = af[:, :, i].unsqueeze(-1).unsqueeze(-1)
        bi = bf[:, :, i].unsqueeze(-1)
        S = ai * S
        sk = torch.einsum("bhde,bhe->bhd", S, ki)
        delta = (vi - sk) * bi
        S = S + torch.einsum("bhd,bhe->bhde", delta, ki)
        oi = torch.einsum("bhde,bhe->bhd", S, qi)
        outs.append(oi)
    return torch.stack(outs, dim=2).to(q.dtype)


def gated_deltanet_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Gated DeltaNet paralelo por chunks (representación WY en FP32, PyTorch puro).

    Equivalente exacto a:
      S_t = exp(log_alpha_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
      o_t = S_t @ q_t
    """
    b, h, t, d = q.shape
    orig_dtype = q.dtype
    c = chunk_size
    pad = (c - (t % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_alpha = F.pad(log_alpha, (0, pad))
        beta = F.pad(beta, (0, pad))

    t_pad = q.size(2)
    n_chunks = t_pad // c

    qf = q.float().view(b, h, n_chunks, c, d)
    kf = k.float().view(b, h, n_chunks, c, d)
    vf = v.float().view(b, h, n_chunks, c, d)
    g = log_alpha.float().view(b, h, n_chunks, c)      # <= 0
    bf = beta.float().view(b, h, n_chunks, c)          # in (0, 1)

    # Suma acumulada dentro de cada chunk: g_cum[..., i] = sum_{s=0}^i g[..., s]
    g_cum = g.cumsum(dim=-1)
    # Diferencias causales decay[i, j] = exp(g_cum[i] - g_cum[j]) para i >= j
    tril_strict = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=0)

    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)   # (B, H, N, C, C)
    diff_clamped = diff.masked_fill(~tril_incl, 0.0).clamp(min=-40.0, max=0.0)
    decay_mat = torch.exp(diff_clamped)

    # Matriz K K^T dentro de cada chunk
    kk = torch.matmul(kf, kf.transpose(-1, -2))        # (B, H, N, C, C)
    # Sistema WY: (I + tril_strict(beta_i * decay(i,j) * k_i^T k_j)) [W | U] = [beta*exp(g_cum)*k | beta*v]
    A = bf.unsqueeze(-1) * decay_mat * kk
    A = A.masked_fill(~tril_strict, 0.0)
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    L = eye + A                                         # triangular inferior unitaria

    rhs_w = (bf * torch.exp(g_cum.clamp(min=-40.0))).unsqueeze(-1) * kf  # (B, H, N, C, D)
    rhs_u = bf.unsqueeze(-1) * vf                                        # (B, H, N, C, D)
    rhs = torch.cat([rhs_w, rhs_u], dim=-1)                              # (B, H, N, C, 2D)

    sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    W, U = sol.chunk(2, dim=-1)                                          # (B, H, N, C, D) cada uno

    # Atención intra-chunk: Q K^T * decay_mat (causal)
    qk = torch.matmul(qf, kf.transpose(-1, -2)) * decay_mat.masked_fill(~tril_incl, 0.0)

    # Decaimiento de cada paso desde el inicio del chunk y hasta el final del chunk
    exp_g_cum = torch.exp(g_cum.clamp(min=-40.0))                        # (B, H, N, C)
    g_end = g_cum[..., -1:]                                              # (B, H, N, 1)
    exp_g_to_end = torch.exp((g_end - g_cum).clamp(min=-40.0))           # (B, H, N, C)
    exp_g_chunk = torch.exp(g_end.clamp(min=-40.0)).unsqueeze(-1)        # (B, H, N, 1, 1)

    # Bucle secuencial solo sobre los chunks (N = T/C ~ 32)
    S = qf.new_zeros((b, h, d, d))
    out_chunks = []
    for nc in range(n_chunks):
        # Corrección de U por el estado previo S: u_eff = U - W @ S^T
        w_c = W[:, :, nc]                                                # (B, H, C, D)
        u_c = U[:, :, nc] - torch.matmul(w_c, S.transpose(-1, -2))       # (B, H, C, D)

        # Salida del chunk: o_inter + o_intra
        q_scaled = qf[:, :, nc] * exp_g_cum[:, :, nc].unsqueeze(-1)      # (B, H, C, D)
        o_inter = torch.matmul(q_scaled, S.transpose(-1, -2))            # (B, H, C, D)
        o_intra = torch.matmul(qk[:, :, nc], u_c)                        # (B, H, C, D)
        out_chunks.append(o_inter + o_intra)

        # Actualizar estado S al final del chunk:
        # S_new = exp(g_end) * S + sum_i exp(g_end - g_cum_i) * u_eff_i k_i^T
        u_to_end = u_c * exp_g_to_end[:, :, nc].unsqueeze(-1)            # (B, H, C, D)
        S = exp_g_chunk[:, :, nc] * S + torch.matmul(u_to_end.transpose(-1, -2), kf[:, :, nc])

    out = torch.cat(out_chunks, dim=2)[:, :, :t, :]
    return out.to(orig_dtype)


class GatedDeltaNetLayer(nn.Module):
    """Capa recurrente Gated DeltaNet con convolución causal corta y compuerta de salida."""

    def __init__(self, c: DeltaNetHibridoConfig):
        super().__init__()
        self.num_heads = c.num_attention_heads
        self.head_dim = c.head_dim
        self.chunk_size = c.deltanet_chunk_size
        self.conv_k = c.deltanet_conv_kernel
        d = c.hidden_size
        inner = self.num_heads * self.head_dim

        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.g_proj = nn.Linear(d, inner, bias=False)  # compuerta de salida
        self.o_proj = nn.Linear(inner, d, bias=False)

        # Parámetros de olvido (alpha) y tasa de escritura (beta) por cabeza
        self.a_proj = nn.Linear(d, self.num_heads, bias=True)
        self.b_proj = nn.Linear(d, self.num_heads, bias=True)
        # Inicializar alpha cerca de ~0.95 (memoria larga por defecto) y beta cerca de ~0.2
        nn.init.constant_(self.a_proj.bias, 3.0)
        nn.init.constant_(self.b_proj.bias, -1.5)

        # Convolución causal corta depthwise sobre Q, K, V
        self.conv_q = nn.Conv1d(inner, inner, kernel_size=self.conv_k, groups=inner, bias=False)
        self.conv_k_layer = nn.Conv1d(inner, inner, kernel_size=self.conv_k, groups=inner, bias=False)
        self.conv_v = nn.Conv1d(inner, inner, kernel_size=self.conv_k, groups=inner, bias=False)
        self.out_norm = RMSNorm(self.head_dim, eps=c.rms_norm_eps)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d, not_eos_prev: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D); enmascarar frontera de documento antes de conv corta
        b, t, d = x.shape
        x_t = x.transpose(1, 2)  # (B, D, T)
        x_pad = F.pad(x_t, (self.conv_k - 1, 0))
        y = conv(x_pad).transpose(1, 2)
        # En la primera posición tras <eos>, usar proyección directa para evitar mezcla entre docs
        return torch.where(not_eos_prev.unsqueeze(-1), y, x)

    def forward(self, x: torch.Tensor, not_eos_prev: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = F.silu(self._causal_conv(self.q_proj(x), self.conv_q, not_eos_prev))
        k = F.silu(self._causal_conv(self.k_proj(x), self.conv_k_layer, not_eos_prev))
        v = F.silu(self._causal_conv(self.v_proj(x), self.conv_v, not_eos_prev))
        gate = F.silu(self.g_proj(x))

        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        # Normalización L2 en Q y K (estabilidad espectral de la regla delta)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        # log(alpha) <= 0; si el token anterior fue <eos>, resetear memoria (log_alpha = -30 -> alpha ~ 0)
        log_alpha = F.logsigmoid(self.a_proj(x).float()).transpose(1, 2)  # (B, H, T)
        reset_mask = (~not_eos_prev).unsqueeze(1)                         # (B, 1, T)
        log_alpha = log_alpha.masked_fill(reset_mask, -30.0)
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)      # (B, H, T)

        out = gated_deltanet_chunkwise(q, k, v, log_alpha, beta, chunk_size=self.chunk_size)
        out = self.out_norm(out).transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out * gate)


class GQAAttention(nn.Module):
    def __init__(self, c: DeltaNetHibridoConfig):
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
    def __init__(self, c: DeltaNetHibridoConfig):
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


class HybridBlock(nn.Module):
    def __init__(self, c: DeltaNetHibridoConfig, use_attn: bool):
        super().__init__()
        self.use_attn = use_attn
        self.mixer_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mixer = GQAAttention(c) if use_attn else GatedDeltaNetLayer(c)
        self.mlp_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = FineMoEMLP(c)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, not_eos_prev: torch.Tensor) -> torch.Tensor:
        if self.use_attn:
            x = x + self.mixer(self.mixer_norm(x), cos, sin)
        else:
            x = x + self.mixer(self.mixer_norm(x), not_eos_prev)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class DeltaNetHibridoForCausalLM(PreTrainedModel):
    config_class = DeltaNetHibridoConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: DeltaNetHibridoConfig):
        super().__init__(config)
        attn_set = set(config.attn_layers)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            HybridBlock(config, use_attn=(i in attn_set)) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.apply(self._init_weights)
        # Reaplicar sesgos de DeltaNet tras _init_weights
        for layer in self.layers:
            if not layer.use_attn:
                nn.init.constant_(layer.mixer.a_proj.bias, 3.0)
                nn.init.constant_(layer.mixer.b_proj.bias, -1.5)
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kw,
    ):
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope(t, x.device, x.dtype)

        # not_eos_prev[:, t] = True si el token en t-1 no fue <eos> (en t=0 es True)
        not_eos_prev = torch.ones((b, t), device=input_ids.device, dtype=torch.bool)
        if t > 1:
            not_eos_prev[:, 1:] = input_ids[:, :-1] != self.config.eos_token_id

        for layer in self.layers:
            x = layer(x, cos, sin, not_eos_prev)

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
