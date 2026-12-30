"""Pruebas en CPU para los experimentos G1 (LayerDrop) y G2 (OEC) de tanda 2.

Desde la raíz del repositorio:
  python -m pytest experimentos/tanda2/grokking/test_grokking_tanda2.py -v
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from model import (  # noqa: E402
    GrokkingGPT,
    layer_drop_prob_at,
    n_block_params,
    n_executed_params,
    n_fixed_params,
    n_params,
    step_flops,
)

VOCAB = 16384
SMALL_VOCAB = 256
SMALL = {"layers": 12, "width": 64, "heads": 4, "mlp": 128, "context": 32}


def test_full_size_matches_baseline_params_and_flops():
    net = GrokkingGPT(VOCAB)
    assert n_params(net) == 97_638_912
    assert n_fixed_params(net) + 12 * n_block_params(net) == 97_638_912
    assert n_executed_params(net, 12) == 97_638_912
    baseline_steps = 500_000_000 // (128 * 1000)
    assert step_flops(net, 12, 128, 1000) * baseline_steps == 292_897_989_328_896_000


def test_matches_baseline_without_flags():
    spec = importlib.util.spec_from_file_location("baseline_model", ROOT / "baseline/model.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    torch.manual_seed(7)
    ours = GrokkingGPT(SMALL_VOCAB, **SMALL).eval()
    torch.manual_seed(7)
    ref = baseline.GPT(SMALL_VOCAB, **SMALL).eval()

    for (na, a), (nb, b) in zip(ours.state_dict().items(), ref.state_dict().items()):
        assert na == nb and torch.equal(a, b), na
    idx = torch.randint(0, SMALL_VOCAB, (2, 16))
    with torch.no_grad():
        assert torch.equal(ours(idx), ref(idx))


def test_g1_layerdrop_skips_in_train_and_runs_all_in_eval():
    torch.manual_seed(0)
    net = GrokkingGPT(SMALL_VOCAB, layer_drop_prob=0.5, **SMALL)
    idx = torch.randint(0, SMALL_VOCAB, (2, 17))

    # Instrumentamos cada bloque para contar ejecuciones reales
    calls = [0] * len(net.blocks)
    hooks = [b.register_forward_hook(lambda m, inp, out, i=i: calls.__setitem__(i, calls[i] + 1))
             for i, b in enumerate(net.blocks)]
    try:
        net.train()
        skipped_any = False
        gen = torch.Generator().manual_seed(123)
        for _ in range(10):
            before = list(calls)
            active = net.sample_active_blocks(drop_prob=0.5, generator=gen)
            assert active[0] == 0 and active[-1] == len(net.blocks) - 1
            logits = net(idx[:, :-1], active_blocks=active)
            assert logits.shape == (2, 16, SMALL_VOCAB)
            ran = tuple(i for i in range(len(net.blocks)) if calls[i] > before[i])
            assert ran == active == net.last_active_blocks
            if len(ran) < len(net.blocks):
                skipped_any = True
        assert skipped_any, "G1 debería haber saltado al menos un bloque intermedio en train"

        # En eval SIEMPRE se ejecutan las 12 capas aunque layer_drop_prob > 0
        net.eval()
        before = list(calls)
        with torch.no_grad():
            _ = net(idx[:, :-1])
        ran_eval = tuple(i for i in range(len(net.blocks)) if calls[i] > before[i])
        assert ran_eval == tuple(range(len(net.blocks))) == net.last_active_blocks
    finally:
        for h in hooks:
            h.remove()


def test_g1_exact_flops_accounting_and_schedule():
    net = GrokkingGPT(SMALL_VOCAB, **SMALL)
    p_fixed = n_fixed_params(net)
    p_block = n_block_params(net)
    batch, ctx = 8, 16

    budget = step_flops(net, 12, batch, ctx) * 20
    assert layer_drop_prob_at(0, budget, 0.20, 0.80) == pytest.approx(0.20)
    assert layer_drop_prob_at(int(budget * 0.40), budget, 0.20, 0.80) == pytest.approx(0.10)
    assert layer_drop_prob_at(int(budget * 0.80), budget, 0.20, 0.80) == 0.0
    assert layer_drop_prob_at(int(budget * 0.95), budget, 0.20, 0.80) == 0.0

    # Contabilidad exacta paso a paso
    flops_acc = 0
    gen = torch.Generator().manual_seed(42)
    net.train()
    steps = 0
    while flops_acc < budget:
        p = layer_drop_prob_at(flops_acc, budget, 0.20, 0.80)
        active = net.sample_active_blocks(drop_prob=p, generator=gen)
        expected_step = 6 * (p_fixed + len(active) * p_block) * batch * ctx
        got_step = step_flops(net, len(active), batch, ctx)
        assert got_step == expected_step
        flops_acc += got_step
        steps += 1
    assert steps >= 20, "Con LayerDrop debe caber al menos tantos pasos como el baseline"


def test_g2_oec_centers_output_weight():
    torch.manual_seed(3)
    net = GrokkingGPT(SMALL_VOCAB, oec_center=True, **SMALL).eval()
    with torch.no_grad():
        net.emb.weight.add_(0.75)

    w_out = net.output_weight()
    assert w_out.mean(dim=0).abs().max().item() < 1e-6
    assert not torch.allclose(w_out, net.emb.weight)

    idx = torch.randint(0, SMALL_VOCAB, (2, 16))
    with torch.no_grad():
        x = net.emb(idx)
        for b in net.blocks:
            x = b(x, net.cos[:16], net.sin[:16])
        expected_logits = F.linear(net.ln(x), w_out)
        actual_logits = net(idx)
    assert torch.allclose(actual_logits, expected_logits, atol=1e-6)


def test_g2_oec_hf_export_matches(tmp_path):
    try:
        from transformers import GPTNeoXForCausalLM
        import train
    except ImportError as exc:
        pytest.skip(f"transformers no disponible en este entorno: {exc}")

    torch.manual_seed(3)
    net = GrokkingGPT(SMALL_VOCAB, oec_center=True, **SMALL).eval()
    with torch.no_grad():
        net.emb.weight.add_(0.75)
        for name, p in net.named_parameters():
            if name.endswith("bias") or ".ln" in name or name.startswith("ln."):
                p.add_(torch.randn_like(p) * 0.1)

    w_out = net.output_weight()
    idx = torch.randint(0, SMALL_VOCAB, (2, 16))
    with torch.no_grad():
        actual_logits = net(idx)

    # Exporta a HF y verifica coincidencia numérica exacta (< 1e-5) sin trust_remote_code
    train.save_hf(net, tmp_path)
    hf = GPTNeoXForCausalLM.from_pretrained(tmp_path, torch_dtype=torch.float32).eval()
    assert hf.config.tie_word_embeddings is False
    assert torch.allclose(hf.gpt_neox.embed_in.weight, net.emb.weight)
    assert torch.allclose(hf.embed_out.weight, w_out)
    with torch.no_grad():
        hf_logits = hf(idx).logits
    max_diff = (actual_logits - hf_logits).abs().max().item()
    assert max_diff < 1e-5, f"max_abs_diff={max_diff}"
