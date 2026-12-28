"""Pruebas en CPU de la batería de looping. Desde la raíz del repositorio:
  python -m pytest experimentos/loop_k_patron/test_loop_k_patron.py -v
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from model import LoopedGPT, n_executed_params, n_params  # noqa: E402

spec = importlib.util.spec_from_file_location("baseline_model", ROOT / "baseline/model.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

VOCAB = 16384
SMALL = {"width": 64, "heads": 4, "mlp": 128, "context": 32}
UNIQUE = {1: 97_638_912, 2: 55_111_680, 3: 40_935_936, 4: 33_848_064}
ORDERS = {
    (1, "ciclo"): list(range(12)), (1, "capa"): list(range(12)),
    (2, "ciclo"): [0, 1, 2, 3, 4, 5] * 2, (2, "capa"): [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    (3, "ciclo"): [0, 1, 2, 3] * 3, (3, "capa"): [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
    (4, "ciclo"): [0, 1, 2] * 4, (4, "capa"): [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
}
CASES = list(ORDERS)


@pytest.mark.parametrize("k,pattern", CASES)
def test_execution_order(k, pattern):
    net = LoopedGPT(VOCAB, loops=k, pattern=pattern, **SMALL)
    assert net.execution_order() == ORDERS[k, pattern]
    assert len(net.blocks) == 12 // k


def test_invalid_config():
    with pytest.raises(ValueError):
        LoopedGPT(VOCAB, loops=5, **SMALL)
    with pytest.raises(ValueError):
        LoopedGPT(VOCAB, loops=2, pattern="otro", **SMALL)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_param_counts_full_size(k):
    net = LoopedGPT(VOCAB, loops=k, pattern="capa")
    assert n_params(net) == UNIQUE[k]
    assert n_executed_params(net) == 97_638_912


def test_residual_init_uses_effective_layers():
    torch.manual_seed(0)
    net = LoopedGPT(VOCAB, loops=4, width=256, heads=4, mlp=1024, context=32)
    std = 0.02 / (2 * 12) ** 0.5
    for b in net.blocks:
        assert abs(b.down.weight.std().item() - std) / std < 0.05
        assert abs(b.qkv.weight.std().item() - 0.02) / 0.02 < 0.05


@pytest.mark.parametrize("k,pattern", CASES)
def test_forward_backward_cpu(k, pattern):
    torch.manual_seed(0)
    net = LoopedGPT(VOCAB, loops=k, pattern=pattern, **SMALL)
    idx = torch.randint(0, VOCAB, (2, 17))
    logits = net(idx[:, :-1])
    assert logits.shape == (2, 16, VOCAB)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), idx[:, 1:].flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_k1_equals_baseline():
    torch.manual_seed(7)
    ours = LoopedGPT(VOCAB, loops=1, **SMALL)
    torch.manual_seed(7)
    ref = baseline.GPT(VOCAB, layers=12, **SMALL)
    # misma semilla, misma inicialización
    for (na, a), (nb, b) in zip(ours.state_dict().items(), ref.state_dict().items()):
        assert na == nb and torch.equal(a, b), na
    idx = torch.randint(0, VOCAB, (2, 20))
    assert torch.equal(ours(idx), ref(idx))
    assert n_params(ours) == baseline.n_params(ref)


@pytest.mark.parametrize("pattern", ["ciclo", "capa"])
def test_save_hf_matches(pattern, tmp_path):
    pytest.importorskip("transformers")
    sys.path.insert(0, str(HERE))
    import train
    from transformers import GPTNeoXForCausalLM

    torch.manual_seed(3)
    net = LoopedGPT(VOCAB, loops=3, pattern=pattern, **SMALL).eval()
    with torch.no_grad():  # sesgos y LayerNorm no triviales para que el test detecte errores de mapeo
        for name, p in net.named_parameters():
            if name.endswith("bias") or ".ln" in name or name.startswith("ln."):
                p.add_(torch.randn_like(p) * 0.1)
    train.save_hf(net, tmp_path)
    hf = GPTNeoXForCausalLM.from_pretrained(tmp_path, torch_dtype=torch.float32).eval()
    assert hf.config.num_hidden_layers == 12
    idx = torch.randint(0, VOCAB, (2, 32))
    with torch.no_grad():
        ours, theirs = net(idx), hf(idx).logits
    assert torch.allclose(ours, theirs, atol=1e-4, rtol=1e-4), (ours - theirs).abs().max()
