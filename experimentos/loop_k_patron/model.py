"""GPT del baseline con bloques reutilizados en bucle («looping»).

Mismo bloque que baseline/model.py (pre-LayerNorm, RoPE, MLP GELU, embeddings compartidos). La red ejecuta
siempre `effective_layers` bloques, pero solo tiene `effective_layers // loops` bloques distintos.

Patrones de ejecución con L bloques únicos y k vueltas:
  ciclo: [0, 1, ..., L-1] * k              (k=3, L=4: 0,1,2,3, 0,1,2,3, 0,1,2,3)
  capa:  cada bloque k veces seguidas      (k=3, L=4: 0,0,0, 1,1,1, 2,2,2, 3,3,3)
"""
import torch
import torch.nn.functional as F
from torch import nn

PATTERNS = ("ciclo", "capa")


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


class LoopedGPT(nn.Module):
    def __init__(self, vocab, effective_layers=12, loops=1, pattern="ciclo", width=768, heads=12, mlp=3072,
                 context=1000):
        super().__init__()
        if loops < 1 or effective_layers % loops:
            raise ValueError(f"effective_layers ({effective_layers}) debe ser múltiplo de loops ({loops})")
        if pattern not in PATTERNS:
            raise ValueError(f"pattern debe ser uno de {PATTERNS}, no {pattern!r}")
        self.effective_layers, self.loops, self.pattern = effective_layers, loops, pattern
        self.width, self.heads, self.mlp, self.context = width, heads, mlp, context
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, mlp) for _ in range(effective_layers // loops))
        self.ln = nn.LayerNorm(width)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * effective_layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def execution_order(self):
        unique = len(self.blocks)
        if self.pattern == "ciclo":
            return list(range(unique)) * self.loops
        return [i for i in range(unique) for _ in range(self.loops)]

    def forward(self, idx):
        t = idx.shape[1]
        x = self.emb(idx)
        for i in self.execution_order():
            x = self.blocks[i](x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)


def n_params(model):
    """Parámetros distintos (los que se guardan)."""
    return sum(p.numel() for p in model.parameters())


def n_executed_params(model):
    """Parámetros que intervienen en un forward, contando cada bloque tantas veces como se ejecuta."""
    per_block = [sum(p.numel() for p in b.parameters()) for b in model.blocks]
    shared = n_params(model) - sum(per_block)
    return shared + sum(per_block[i] for i in model.execution_order())
