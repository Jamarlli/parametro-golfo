"""Pruebas en CPU para L1 (--truncate-bptt), L2 (--input-injection) y L3 (--grt-gate).

Verifica:
  1. Forward y backward en CPU para base, L1, L2 y L3 (configuración 2+4x2+2 en pequeño).
  2. Que L1 corta realmente los gradientes antes de la última vuelta del core.
  3. Que L2 preserva identidad al inicio (inject_alpha=0) y actualiza parámetros en backward.
  4. Que L3 aplica ruido gaussiano solo en train() (determinista en eval()) y suma sus parámetros/FLOPs.
  5. Que save_hf + AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
     produce logits idénticos (atol=1e-4) para base, L1 (Qwen3) y L2/L3 (LoopNuevo).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import LoopedTransformer, n_executed_params, n_params
from train import ROOT, ensure_tokenizer, save_hf

SMALL_CFG = dict(
    vocab=256,
    width=64,
    heads=4,
    kv_heads=4,
    mlp=128,
    n_prelude=2,
    n_core=4,
    n_coda=2,
    num_loops=2,
    lora_rank=0,
    context=32,
)


def test_l1_truncates_gradients() -> None:
    torch.manual_seed(42)
    x = torch.randint(0, SMALL_CFG["vocab"], (2, 16))
    y = torch.randint(0, SMALL_CFG["vocab"], (2, 16))

    base = LoopedTransformer(**SMALL_CFG, truncate_bptt=False)
    l1 = LoopedTransformer(**SMALL_CFG, truncate_bptt=True)
    l1.load_state_dict(base.state_dict())

    loss_base = F.cross_entropy(base(x).flatten(0, 1), y.flatten())
    loss_base.backward()

    loss_l1 = F.cross_entropy(l1(x).flatten(0, 1), y.flatten())
    loss_l1.backward()

    # Forward idéntico
    assert torch.allclose(loss_base.detach(), loss_l1.detach(), atol=1e-6), (
        f"L1 cambió el forward: {loss_base.item()} vs {loss_l1.item()}"
    )

    # En base el prelude recibe gradiente; en L1 queda cortado (None)
    prelude_base_norms = [
        p.grad.abs().max().item() for p in base.prelude.parameters() if p.grad is not None
    ]
    assert len(prelude_base_norms) > 0 and max(prelude_base_norms) > 0.0

    for name, p in l1.prelude.named_parameters():
        assert p.grad is None, f"L1 filtró gradiente al prelude en {name}"

    # Core y coda sí reciben gradiente en L1
    assert any(
        p.grad is not None and p.grad.abs().max().item() > 0.0
        for p in l1.core.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().max().item() > 0.0
        for p in l1.coda.parameters()
    )

    # El gradiente del core en L1 difiere del de base (porque no retropropaga la 1ª vuelta)
    core_diffs = [
        (pb.grad - pl.grad).abs().max().item()
        for pb, pl in zip(base.core.parameters(), l1.core.parameters())
    ]
    assert max(core_diffs) > 1e-5, "Los gradientes del core en L1 deberían diferir de base"
    print(f"[L1] OK | max_core_grad_diff={max(core_diffs):.3e} | prelude_grad=None")


def test_l2_input_injection() -> None:
    torch.manual_seed(43)
    x = torch.randint(0, SMALL_CFG["vocab"], (2, 16))
    y = torch.randint(0, SMALL_CFG["vocab"], (2, 16))

    base = LoopedTransformer(**SMALL_CFG)
    l2 = LoopedTransformer(**SMALL_CFG, input_injection=True)

    # inject_alpha inicializado a 0.0 y 1D (para que no entre en Muon)
    assert len(l2.inject_alpha) == SMALL_CFG["num_loops"] - 1
    for alpha in l2.inject_alpha:
        assert alpha.dim() == 1
        assert torch.all(alpha == 0.0)

    # Conteo de parámetros ejecutados incluye inject_norm + inject_alpha
    expected_extra = (SMALL_CFG["num_loops"] - 1) * 2 * SMALL_CFG["width"]
    assert n_executed_params(l2) == n_executed_params(base) + expected_extra

    loss = F.cross_entropy(l2(x).flatten(0, 1), y.flatten())
    loss.backward()
    assert l2.inject_alpha[0].grad is not None
    assert l2.inject_alpha[0].grad.abs().max().item() > 0.0
    assert l2.inject_norm.weight.grad is not None
    print(
        f"[L2] OK | loss={loss.item():.4f} | "
        f"alpha_grad_max={l2.inject_alpha[0].grad.abs().max().item():.3e} | "
        f"exec_params={n_executed_params(l2):,}"
    )


def test_l3_grt_gate() -> None:
    torch.manual_seed(44)
    x = torch.randint(0, SMALL_CFG["vocab"], (2, 16))
    y = torch.randint(0, SMALL_CFG["vocab"], (2, 16))

    base = LoopedTransformer(**SMALL_CFG)
    l3 = LoopedTransformer(**SMALL_CFG, grt_gate=True, grt_noise_std=0.01)

    gate_params = sum(p.numel() for p in l3.grt_gate.parameters())
    assert n_params(l3) == n_params(base) + gate_params
    assert n_executed_params(l3) == n_executed_params(base) + SMALL_CFG["num_loops"] * gate_params

    # En train() el ruido gaussiano cambia la salida entre llamadas
    l3.train()
    out_t1 = l3(x)
    out_t2 = l3(x)
    assert (out_t1 - out_t2).abs().max().item() > 0.0, "Falta ruido en train() para L3"

    loss = F.cross_entropy(out_t1.flatten(0, 1), y.flatten())
    loss.backward()
    assert l3.grt_gate.weight.grad is not None
    assert l3.grt_gate.weight.grad.abs().max().item() > 0.0
    assert l3.grt_gate.bias.grad is not None

    # En eval() es determinista (ruido = 0)
    l3.eval()
    with torch.no_grad():
        out_e1 = l3(x)
        out_e2 = l3(x)
    assert torch.equal(out_e1, out_e2), "L3 debería ser determinista en eval()"
    print(
        f"[L3] OK | loss={loss.item():.4f} | "
        f"gate_params={gate_params:,} | exec_params={n_executed_params(l3):,}"
    )


def check_hf_roundtrip(label: str, net: LoopedTransformer, tok_path: Path) -> None:
    net.eval()
    x = torch.randint(0, SMALL_CFG["vocab"], (2, 16))
    with torch.no_grad():
        logits_ref = net(x)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ck_test"
        save_hf(net, out, tok_path)
        if net.needs_custom_hf:
            assert (out / "configuration_loop_nuevo.py").exists()
            assert (out / "modeling_loop_nuevo.py").exists()
        reloaded = AutoModelForCausalLM.from_pretrained(
            out, trust_remote_code=True
        ).eval()
        with torch.no_grad():
            logits_hf = reloaded(x).logits

            # También comprobar llamada con attention_mask (estilo lm_eval con padding)
            mask = torch.ones_like(x)
            mask[1, 10:] = 0
            out_padded = reloaded(input_ids=x, attention_mask=mask).logits
            assert torch.isfinite(out_padded).all(), f"{label}: NaN/Inf con padding"
            # El elemento 0 sin padding debe coincidir con el forward sin máscara
            pad_diff = (out_padded[0] - logits_hf[0]).abs().max().item()
            assert pad_diff < 1e-4, f"{label}: diff con padding = {pad_diff:.2e}"

    diff = (logits_ref - logits_hf).abs().max().item()
    print(f"[HF {label}] max_abs_diff={diff:.2e} | cls={type(reloaded).__name__}")
    assert diff < 1e-4, f"{label}: max_abs_diff={diff:.2e} >= 1e-4"


def main() -> None:
    assert (ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json").exists(), (
        f"ROOT no apunta a parametro-golfo: {ROOT}"
    )
    tok = ensure_tokenizer(
        ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    )

    test_l1_truncates_gradients()
    test_l2_input_injection()
    test_l3_grt_gate()

    torch.manual_seed(100)
    check_hf_roundtrip("base", LoopedTransformer(**SMALL_CFG), tok)
    check_hf_roundtrip("L1", LoopedTransformer(**SMALL_CFG, truncate_bptt=True), tok)

    l2 = LoopedTransformer(**SMALL_CFG, input_injection=True)
    with torch.no_grad():
        for alpha in l2.inject_alpha:
            alpha.normal_(0.0, 0.25)
    check_hf_roundtrip("L2", l2, tok)

    l3 = LoopedTransformer(**SMALL_CFG, grt_gate=True)
    check_hf_roundtrip("L3", l3, tok)

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
