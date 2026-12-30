"""mHC-Stream: Manifold-Constrained Hyper-Connections (DeepSeek 2026) sobre MoE fino 32e.

Reemplaza la conexión residual única por n=4 corrientes residuales paralelas cuya matriz
de mezcla H_res se proyecta sobre el politopo de Birkhoff (matrices doblemente estocásticas)
mediante Sinkhorn-Knopp, con mapeos no negativos H_pre y H_post para leer/escribir cada subcapa.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class MHCStreamConfig(PretrainedConfig):
    model_type = "mhc_stream"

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
            # Hiperparámetros de mHC
            num_streams=4,
            sinkhorn_iters=20,
            mhc_alpha_init=0.01,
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


def sinkhorn_knopp_log(logits: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Proyecta una matriz (..., n, n) sobre el politopo de Birkhoff en log-espacio (FP32)."""
    z = logits.float()
    for _ in range(iters):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return z.exp()


class MHCMixer(nn.Module):
    """Módulo Manifold-Constrained Hyper-Connection para una subcapa (Atención o MoE)."""

    def __init__(self, d: int, n_streams: int = 4, sinkhorn_iters: int = 6, alpha_init: float = 0.01):
        super().__init__()
        self.n = n_streams
        self.d = d
        self.sinkhorn_iters = sinkhorn_iters

        # Proyección ligera desde el estado medio normalizado -> coeficientes dinámicos
        # (pre: n, post: n, res: n*n)
        out_dim = 2 * n_streams + n_streams * n_streams
        self.dyn_proj = nn.Linear(d, out_dim, bias=False)
        nn.init.zeros_(self.dyn_proj.weight)

        self.alpha_pre = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_res = nn.Parameter(torch.tensor(alpha_init))

        # Sesgos estáticos: pre uniforme (1/n), post ~1/n, res ~ identidad en log-espacio
        self.bias_pre = nn.Parameter(torch.zeros(n_streams))
        self.bias_post = nn.Parameter(torch.zeros(n_streams))
        eye_logits = torch.full((n_streams, n_streams), -4.0)
        eye_logits.fill_diagonal_(4.0)
        self.bias_res = nn.Parameter(eye_logits)

    def compute_maps(self, streams: torch.Tensor):
        """streams: (B, T, n, d) -> (h_pre, h_post, h_res) en FP32."""
        # Resumen determinista por token (100% causal: solo depende de streams[:, t])
        summary = rms_norm(streams.mean(dim=2))
        dyn = self.dyn_proj(summary).float()
        n = self.n
        d_pre = dyn[..., :n]
        d_post = dyn[..., n : 2 * n]
        d_res = dyn[..., 2 * n :].view(*streams.shape[:2], n, n)

        # H_pre no negativo normalizado (suma 1 para mantener escala de entrada a subcapa)
        h_pre = F.softmax(self.alpha_pre.float() * d_pre + self.bias_pre.float(), dim=-1)
        # H_post no negativo acotado en [0, 2] (inicialmente ~1.0/n * 2 -> ~0.5 o 1.0)
        h_post = (2.0 / n) * torch.sigmoid(self.alpha_post.float() * d_post + self.bias_post.float())
        # H_res doblemente estocástica (politopo de Birkhoff)
        h_res = sinkhorn_knopp_log(self.alpha_res.float() * d_res + self.bias_res.float(), self.sinkhorn_iters)
        return h_pre, h_post, h_res

    def read(self, streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        # streams: (B, T, n, d), h_pre: (B, T, n) -> (B, T, d)
        return torch.einsum("btnd,btn->btd", streams.float(), h_pre).to(streams.dtype)

    def write(self, streams: torch.Tensor, sub_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        # streams: (B, T, n, d), h_res: (B, T, n, n) -> mixed: (B, T, n, d)
        mixed = torch.einsum("btij,btjd->btid", h_res, streams.float())
        added = sub_out.float().unsqueeze(2) * h_post.unsqueeze(-1)
        return (mixed + added).to(streams.dtype)


class GQAAttention(nn.Module):
    def __init__(self, c: MHCStreamConfig):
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
    """MoE fino (32 expertos top-2 + 1 compartido) con balanceo aux-loss-free."""

    def __init__(self, c: MHCStreamConfig):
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


class MHCStreamBlock(nn.Module):
    def __init__(self, c: MHCStreamConfig):
        super().__init__()
        self.mhc_attn = MHCMixer(c.hidden_size, c.num_streams, c.sinkhorn_iters, c.mhc_alpha_init)
        self.attn_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.attn = GQAAttention(c)

        self.mhc_mlp = MHCMixer(c.hidden_size, c.num_streams, c.sinkhorn_iters, c.mhc_alpha_init)
        self.mlp_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = FineMoEMLP(c)

    def forward(self, streams: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h_pre, h_post, h_res = self.mhc_attn.compute_maps(streams)
        x_in = self.mhc_attn.read(streams, h_pre)
        attn_out = self.attn(self.attn_norm(x_in), cos, sin)
        streams = self.mhc_attn.write(streams, attn_out, h_post, h_res)

        h_pre, h_post, h_res = self.mhc_mlp.compute_maps(streams)
        x_in = self.mhc_mlp.read(streams, h_pre)
        mlp_out = self.mlp(self.mlp_norm(x_in))
        streams = self.mhc_mlp.write(streams, mlp_out, h_post, h_res)
        return streams


class MHCStreamForCausalLM(PreTrainedModel):
    config_class = MHCStreamConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: MHCStreamConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(MHCStreamBlock(config) for _ in range(config.num_hidden_layers))
        self.stream_out_logits = nn.Parameter(torch.zeros(config.num_streams))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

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
        elif isinstance(m, MHCMixer):
            nn.init.zeros_(m.dyn_proj.weight)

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
        # Expandir a n corrientes paralelas
        streams = x.unsqueeze(2).expand(b, t, self.config.num_streams, self.config.hidden_size).contiguous()
        cos, sin = self._rope(t, x.device, x.dtype)

        for layer in self.layers:
            streams = layer(streams, cos, sin)

        w_out = F.softmax(self.stream_out_logits.float(), dim=0)
        h = torch.einsum("btnd,n->btd", streams.float(), w_out).to(x.dtype)
        logits = self.lm_head(self.norm(h))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
