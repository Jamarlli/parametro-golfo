"""MoE-Engram: MoE fino (32e top-2 + 1 compartido) + memoria condicional Engram/PLE + MorfoByte opcional.

Combina el cómputo condicional de un MoE fino (~45M activos, ~950M tokens bajo 3e17 FLOPs)
con memoria condicional de 2-gramas y 3-gramas en O(1) (DeepSeek Engram / N-gram PLE)
y, opcionalmente, embeddings morfológicos deterministas por n-gramas de bytes UTF-8
del tokenizador oficial (para compartir raíces y sufijos en ES/CA/GL/EU).
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


def build_canon_table(tokenizer_path, vocab_size=16384, eos_token_id=1, bos_token_id=0):
    """Tabla determinista de canonicalización de IDs del tokenizador oficial."""
    tok_data = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    vocab = tok_data["model"]["vocab"]
    id_to_tok = {idx: tok for tok, idx in vocab.items()}
    table = list(range(vocab_size))
    seen = {}
    next_id = 2
    for idx in range(vocab_size):
        if idx in (bos_token_id, eos_token_id):
            table[idx] = idx
            continue
        raw = id_to_tok.get(idx, "")
        clean = raw.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
        clean = unicodedata.normalize("NFKC", clean).strip().lower()
        key = clean if clean else f"\x00raw:{raw}"
        if key not in seen:
            seen[key] = next_id
            next_id += 1
        table[idx] = seen[key]
    return table


def _fnv1a_32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def build_morfobyte_table(
    tokenizer_path,
    vocab_size: int = 16384,
    num_buckets: int = 16381,
    max_ngrams: int = 16,
    eos_token_id: int = 1,
    bos_token_id: int = 0,
):
    """Precalcula (vocab_size, max_ngrams) con índices de 2/3/4-gramas de bytes UTF-8 por token.

    El índice 0 se reserva como padding. Usa marcadores de frontera `^` y `$` para
    capturar prefijos y sufijos (especialmente útil en lenguas aglutinativas como el euskera).
    """
    tok_data = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    vocab = tok_data["model"]["vocab"]
    id_to_tok = {idx: tok for tok, idx in vocab.items()}
    table = [[0] * max_ngrams for _ in range(vocab_size)]
    counts = [0] * vocab_size
    for idx in range(vocab_size):
        if idx in (bos_token_id, eos_token_id):
            continue
        raw = id_to_tok.get(idx, "")
        clean = raw.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
        clean = unicodedata.normalize("NFKC", clean).lower()
        b = b"^" + clean.encode("utf-8", errors="replace") + b"$"
        ngrams = []
        for n in (2, 3, 4):
            if len(b) >= n:
                for i in range(len(b) - n + 1):
                    bucket = 1 + (_fnv1a_32(b[i : i + n]) % (num_buckets - 1))
                    ngrams.append(bucket)
        # Mantener n-gramas únicos en orden determinista hasta max_ngrams
        uniq = list(dict.fromkeys(ngrams))[:max_ngrams]
        for j, val in enumerate(uniq):
            table[idx][j] = val
        counts[idx] = len(uniq)
    return table, counts


class MoEEngramConfig(PretrainedConfig):
    model_type = "moe_engram"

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
            # Memoria condicional de n-gramas: "none" | "engram" | "ple"
            ngram_mode="engram",
            bigram_buckets=(49157, 49169),
            trigram_buckets=(49171, 49177),
            ngram_head_dim=32,
            engram_layers=(1, 5),
            ple_dim=32,
            # Embeddings morfológicos por bytes UTF-8 del token
            use_morfobyte=False,
            morfobyte_buckets=16381,
            morfobyte_max_ngrams=16,
            morfobyte_dim=128,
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
    # x: (B, H, T, D), cos/sin: (1, 1, T, D/2)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class MultiHeadNgramMemory(nn.Module):
    """Memoria O(1) de 2-gramas y 3-gramas con canonicalización y aislamiento por <eos>."""

    BI_SEEDS = ((64513, 92821), (131071, 524287))
    TRI_SEEDS = ((64513, 92821, 196613), (131071, 524287, 393241))

    def __init__(self, c: MoEEngramConfig):
        super().__init__()
        self.eos = c.eos_token_id
        self.bi_buckets = tuple(c.bigram_buckets)
        self.tri_buckets = tuple(c.trigram_buckets)
        self.head_dim = c.ngram_head_dim
        self.bi_tables = nn.ModuleList(nn.Embedding(b, self.head_dim) for b in self.bi_buckets)
        self.tri_tables = nn.ModuleList(nn.Embedding(b, self.head_dim) for b in self.tri_buckets)
        self.out_dim = (len(self.bi_buckets) + len(self.tri_buckets)) * self.head_dim
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)

    def set_canon_table(self, table_list):
        t = torch.tensor(table_list, dtype=torch.long, device=self.canon_table.device)
        if t.shape != self.canon_table.shape:
            raise ValueError(f"canon_table shape {t.shape} != {self.canon_table.shape}")
        self.canon_table.copy_(t)

    def lookup(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        t = ids.size(1)
        c0 = self.canon_table[ids]
        eos = self.eos
        is_eos0 = ids.eq(eos)
        ids_m1 = F.pad(ids, (1, 0), value=eos)[:, :t]
        is_eos1 = is_eos0 | ids_m1.eq(eos)
        c1 = F.pad(c0, (1, 0), value=eos)[:, :t].masked_fill(is_eos1, eos)
        ids_m2 = F.pad(ids, (2, 0), value=eos)[:, :t]
        is_eos2 = is_eos1 | ids_m2.eq(eos)
        c2 = F.pad(c0, (2, 0), value=eos)[:, :t].masked_fill(is_eos2, eos)

        parts = []
        for idx, (tbl, buckets) in enumerate(zip(self.bi_tables, self.bi_buckets)):
            s0, s1 = self.BI_SEEDS[idx % len(self.BI_SEEDS)]
            h = ((c1 * s0) ^ (c0 * s1)) % buckets
            parts.append(tbl(h).to(dtype))
        for idx, (tbl, buckets) in enumerate(zip(self.tri_tables, self.tri_buckets)):
            s0, s1, s2 = self.TRI_SEEDS[idx % len(self.TRI_SEEDS)]
            h = ((c2 * s0) ^ (c1 * s1) ^ (c0 * s2)) % buckets
            parts.append(tbl(h).to(dtype))
        return rms_norm(torch.cat(parts, dim=-1), eps=1e-6)


class EngramInject(nn.Module):
    """Inyección condicional estilo DeepSeek Engram: compuerta contextual + conv causal k=4."""

    def __init__(self, d_mem: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.w_k = nn.Linear(d_mem, d_model, bias=False)
        self.w_v = nn.Linear(d_mem, d_model, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(4, d_model))
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))

    def forward(self, h: torch.Tensor, mem: torch.Tensor, doc: torch.Tensor) -> torch.Tensor:
        k = self.w_k(mem)
        v = self.w_v(mem)
        score = (rms_norm(h, eps=1e-6) * rms_norm(k, eps=1e-6)).sum(dim=-1, keepdim=True) * (self.d_model ** -0.5)
        alpha = (score + self.gate_bias.to(score.dtype)).sigmoid()
        gv = alpha * v
        t = gv.size(1)
        w = self.conv_w.to(gv.dtype)
        conv = gv * w[0]
        for lag in (1, 2, 3):
            shifted = F.pad(gv, (0, 0, lag, 0))[:, :t]
            same_doc = (doc == F.pad(doc, (lag, 0), value=-1)[:, :t]).unsqueeze(-1)
            conv = conv + shifted * same_doc.to(gv.dtype) * w[lag]
        return h + gv + F.silu(conv)


class PLEInject(nn.Module):
    """Inyección por capa estilo N-gram PLE: proyección ligera + compuerta SiLU."""

    def __init__(self, d_mem: int, d_model: int, d_ple: int, num_layers: int):
        super().__init__()
        self.w_read = nn.Linear(d_mem, d_ple, bias=False)
        self.w_gate = nn.Linear(d_model, d_ple, bias=False)
        self.w_out = nn.Linear(d_ple, d_model, bias=False)
        nn.init.normal_(self.w_out.weight, std=0.02 / math.sqrt(2 * num_layers))

    def forward(self, h: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        m = rms_norm(self.w_read(mem), eps=1e-6)
        g = F.silu(self.w_gate(rms_norm(h, eps=1e-6)))
        return h + self.w_out(g * m)


class MorfoByteEmbedding(nn.Module):
    """Embeddings morfológicos por n-gramas de bytes UTF-8 de cada token (determinista)."""

    def __init__(self, c: MoEEngramConfig):
        super().__init__()
        self.embed = nn.Embedding(c.morfobyte_buckets, c.morfobyte_dim, padding_idx=0)
        self.proj = nn.Linear(c.morfobyte_dim, c.hidden_size, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.register_buffer(
            "token_ngrams",
            torch.zeros(c.vocab_size, c.morfobyte_max_ngrams, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "token_counts",
            torch.ones(c.vocab_size, dtype=torch.float32),
            persistent=True,
        )

    def set_morfobyte_table(self, table_list, counts_list):
        t = torch.tensor(table_list, dtype=torch.long, device=self.token_ngrams.device)
        cnt = torch.tensor(counts_list, dtype=torch.float32, device=self.token_counts.device).clamp_min(1.0)
        self.token_ngrams.copy_(t)
        self.token_counts.copy_(cnt)

    def forward(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # ids: (B, T) -> ng: (B, T, M)
        ng = self.token_ngrams[ids]
        mask = ng.ne(0).unsqueeze(-1).to(dtype)
        vecs = self.embed(ng).to(dtype) * mask
        denom = self.token_counts[ids].to(dtype).unsqueeze(-1)
        pooled = vecs.sum(dim=-2) / denom
        return self.proj(rms_norm(pooled, eps=1e-6)) * self.scale.to(dtype)


class GQAAttention(nn.Module):
    """Atención GQA con QK-Norm y RoPE (equivalente a Glm4Moe)."""

    def __init__(self, c: MoEEngramConfig):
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


class AuxFreeMoE(nn.Module):
    """MoE fino (32e top-2 + 1 compartido) con balanceo aux-loss-free y F.grouped_mm."""

    def __init__(self, c: MoEEngramConfig):
        super().__init__()
        d = c.hidden_size
        h = c.moe_intermediate_size
        self.n_experts = c.n_routed_experts
        self.top_k = c.num_experts_per_tok
        self.n_shared = c.n_shared_experts
        # Router en FP32 con sesgo de corrección de carga sin pérdida auxiliar
        self.gate = nn.Linear(d, self.n_experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_last_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)

        # Expertos enrutados (parámetros apilados 3D para F.grouped_mm ultrarrápido en RTX 5090)
        self.gate_up_proj = nn.Parameter(torch.empty(self.n_experts, 2 * h, d))
        self.down_proj = nn.Parameter(torch.empty(self.n_experts, d, h))

        # Experto compartido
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

        # Router estrictamente en FP32 (sigmoide + bias de balanceo, estilo DeepSeek-V3 / Glm4Moe)
        with torch.amp.autocast(flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.gate.weight.float())
            scores = logits.sigmoid()
            scores_for_choice = scores + self.e_score_correction_bias.float().unsqueeze(0)
            _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)
            topk_weight = scores.gather(1, topk_idx)
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        if self.training:
            with torch.no_grad():
                hist = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                self._last_counts.add_(hist)

        # Despacho agrupado para los K expertos por token
        exp_ids = topk_idx.reshape(-1)  # (N*K,)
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
            w_gu = self.gate_up_proj.to(flat.dtype)
            w_dn = self.down_proj.to(flat.dtype)
            gu = F.grouped_mm(sorted_x, w_gu.transpose(1, 2), offs=offs)
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            out_sorted = F.grouped_mm(act, w_dn.transpose(1, 2), offs=offs)
        else:
            chunks = sorted_x.split(counts.tolist(), dim=0)
            outs = []
            for e_idx, chunk in enumerate(chunks):
                if chunk.size(0) == 0:
                    continue
                gu = F.linear(chunk, self.gate_up_proj[e_idx].to(chunk.dtype))
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
                outs.append(F.linear(act, self.down_proj[e_idx].to(chunk.dtype)))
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
        total = self._last_counts.sum()
        if gamma > 0.0 and total > 0:
            avg = total / float(self.n_experts)
            delta = torch.sign(avg - self._last_counts) * gamma
            self.e_score_correction_bias.add_(delta)
        self._last_counts.zero_()


class MoEEngramLayer(nn.Module):
    def __init__(self, c: MoEEngramConfig, layer_idx: int, d_mem: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.self_attn = GQAAttention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = AuxFreeMoE(c)
        self.engram = (
            EngramInject(d_mem, c.hidden_size)
            if c.ngram_mode == "engram" and layer_idx in tuple(c.engram_layers)
            else None
        )
        self.ple = (
            PLEInject(d_mem, c.hidden_size, c.ple_dim, c.num_hidden_layers)
            if c.ngram_mode == "ple"
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mem: torch.Tensor | None,
        doc: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.engram is not None and mem is not None:
            x = self.engram(x, mem, doc)
        elif self.ple is not None and mem is not None:
            x = self.ple(x, mem)
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MoEEngramForCausalLM(PreTrainedModel):
    config_class = MoEEngramConfig
    _supports_sdpa = True
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: MoEEngramConfig):
        super().__init__(config)
        c = config
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.morfobyte = MorfoByteEmbedding(c) if c.use_morfobyte else None
        self.ngram_mem = MultiHeadNgramMemory(c) if c.ngram_mode in ("engram", "ple") else None
        d_mem = self.ngram_mem.out_dim if self.ngram_mem is not None else 0

        self.layers = nn.ModuleList(
            MoEEngramLayer(c, i, d_mem) for i in range(c.num_hidden_layers)
        )
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

        # RoPE cache
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._init_weights_custom()
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights_custom(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for name, p in self.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name.endswith("weight") and "norm" in name:
                nn.init.ones_(p)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.mlp.down_proj, mean=0.0, std=res_std)
            if layer.mlp.shared_down_proj is not None:
                nn.init.normal_(layer.mlp.shared_down_proj.weight, mean=0.0, std=res_std)
            if layer.ple is not None:
                nn.init.normal_(layer.ple.w_out.weight, mean=0.0, std=res_std)
            if layer.engram is not None:
                nn.init.zeros_(layer.engram.conv_w)
                layer.engram.gate_bias.data.fill_(-1.5)
        if self.morfobyte is not None:
            self.morfobyte.embed.weight.data[0].zero_()
            nn.init.normal_(self.morfobyte.proj.weight, mean=0.0, std=0.02)
            self.morfobyte.scale.data.fill_(0.1)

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
        for layer in self.layers:
            layer.mlp.update_balance_bias(gamma)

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
        if self.morfobyte is not None:
            x = x + self.morfobyte(input_ids, x.dtype)

        pos = torch.arange(t, device=input_ids.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]

        mem = self.ngram_mem.lookup(input_ids, x.dtype) if self.ngram_mem is not None else None
        doc = None
        if self.config.ngram_mode == "engram":
            eos_prev = F.pad(input_ids.eq(self.config.eos_token_id), (1, 0), value=False)[:, :t]
            doc = eos_prev.cumsum(dim=1)

        for layer in self.layers:
            x = layer(x, cos, sin, mem, doc)

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits)
