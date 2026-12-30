"""Smoke test mínimo: equivalencia numérica entre LoopedTransformer y Qwen3ForCausalLM exportado."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import LoopedTransformer, LoopLoRALinear
from train import ensure_tokenizer, save_hf


def check_export(lora_rank: int, tok_path: Path) -> None:
    torch.manual_seed(0)
    net = LoopedTransformer(
        width=128, heads=4, kv_heads=4, mlp=352, lora_rank=lora_rank
    ).eval()
    if lora_rank > 0:
        with torch.no_grad():
            for m in net.modules():
                if isinstance(m, LoopLoRALinear):
                    m.lora_b.normal_(0.0, 0.05)

    x = torch.randint(0, 16384, (2, 16))
    with torch.no_grad():
        logits_loop = net(x)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hf"
        save_hf(net, out, tok_path)
        logits_hf = AutoModelForCausalLM.from_pretrained(out).eval()(x).logits

    diff = (logits_loop - logits_hf).abs().max().item()
    print(f"[lora_rank={lora_rank}] max_abs_diff = {diff:.2e}")
    assert diff < 1e-4


if __name__ == "__main__":
    tok = ensure_tokenizer(
        ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    )
    check_export(lora_rank=0, tok_path=tok)
    check_export(lora_rank=16, tok_path=tok)
    print("OK")
