"""GPT causal denso (12 capas, 97,6M params) con soporte para experimentos de grokking (tanda 2):

- G1 (Don't Drop Dropout, arXiv:2609.05275): LayerDrop en bloques intermedios (1..L-2) durante
  entrenamiento, saltando realmente el bloque en forward, con contabilidad exacta de FLOPs.
- G2 (Output Embedding Centering, arXiv:2601.02031): centrado de la matriz de salida
  w_out = emb.weight - emb.weight.mean(dim=0, keepdim=True) en la proyección a logits.
"""
import torch
import torch.nn.functional as F
from torch import nn


def rope_cache(length, head_dim, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Block(nn.Module):
    def __init__(self, width, heads, mlp):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, mlp), nn.Linear(mlp, width)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = (y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
                   for y in self.qkv(self.ln1(x)).chunk(3, -1))
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GrokkingGPT(nn.Module):
    def __init__(self, vocab, layers=12, width=768, heads=12, mlp=3072, context=1000,
                 oec_center=False, layer_drop_prob=0.0):
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers debe ser >= 1, no {layers}")
        if not 0.0 <= layer_drop_prob < 1.0:
            raise ValueError(f"layer_drop_prob debe estar en [0, 1), no {layer_drop_prob}")
        self.layers, self.width, self.heads, self.mlp, self.context = layers, width, heads, mlp, context
        self.oec_center = bool(oec_center)
        self.layer_drop_prob = float(layer_drop_prob)
        self.last_active_blocks = tuple(range(layers))

        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, mlp) for _ in range(layers))
        self.ln = nn.LayerNorm(width)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def sample_active_blocks(self, drop_prob=None, generator=None):
        """Muestrea qué bloques se ejecutan en un paso de entrenamiento.

        Nunca se saltan el primer bloque (0) ni el último (L-1). En eval o con
        drop_prob <= 0 devuelve todos los bloques.
        """
        n = len(self.blocks)
        p = self.layer_drop_prob if drop_prob is None else float(drop_prob)
        if not self.training or p <= 0.0 or n <= 2:
            return tuple(range(n))
        active = [0]
        for l in range(1, n - 1):
            if torch.rand((), generator=generator).item() >= p:
                active.append(l)
        active.append(n - 1)
        return tuple(active)

    def output_weight(self):
        if self.oec_center:
            return self.emb.weight - self.emb.weight.mean(dim=0, keepdim=True)
        return self.emb.weight

    def forward(self, idx, active_blocks=None):
        t = idx.shape[1]
        if not self.training:
            active = tuple(range(len(self.blocks)))
        elif active_blocks is not None:
            active = tuple(active_blocks)
        elif self.layer_drop_prob > 0.0:
            active = self.sample_active_blocks()
        else:
            active = tuple(range(len(self.blocks)))
        self.last_active_blocks = active

        x = self.emb(idx)
        cos, sin = self.cos[:t], self.sin[:t]
        for i in active:
            x = self.blocks[i](x, cos, sin)
        return F.linear(self.ln(x), self.output_weight())


def n_params(model):
    """Parámetros totales del modelo."""
    return sum(p.numel() for p in model.parameters())


def n_block_params(model):
    """Parámetros de un bloque Transformer."""
    return sum(p.numel() for p in model.blocks[0].parameters())


def n_fixed_params(model):
    """Parámetros fuera de los bloques (embeddings + LayerNorm final)."""
    return n_params(model) - len(model.blocks) * n_block_params(model)


def n_executed_params(model, n_blocks_executed=None):
    """Parámetros ejecutados en un paso con `n_blocks_executed` bloques activos."""
    if n_blocks_executed is None:
        n_blocks_executed = len(model.blocks)
    return n_fixed_params(model) + int(n_blocks_executed) * n_block_params(model)


def step_flops(model, n_blocks_executed, batch_size, context):
    """FLOPs (6 * N_ejecutado * B * T) de un paso con `n_blocks_executed` bloques."""
    return 6 * n_executed_params(model, n_blocks_executed) * int(batch_size) * int(context)


def layer_drop_prob_at(flops_done, budget_flops, drop_max, drop_end):
    """Probabilidad de saltar cada bloque intermedio según la fracción de FLOPs consumida."""
    if drop_max <= 0.0 or drop_end <= 0.0:
        return 0.0
    frac = flops_done / max(budget_flops, 1)
    if frac >= drop_end:
        return 0.0
    return drop_max * (1.0 - frac / drop_end)

