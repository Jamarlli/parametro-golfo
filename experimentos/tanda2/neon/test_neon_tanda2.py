"""Tests de verificación en CPU para N1 (sin loop) y N2 (sin loop + sin AttnRes) de DoryNeon."""

import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

NEON_ROOT = Path(__file__).resolve().parent
if str(NEON_ROOT) not in sys.path:
    sys.path.insert(0, str(NEON_ROOT))

from parametrominigolfo.budget import BATCH, BUDGET, MILESTONES, ROWS, cost, muon_cost, plan
from parametrominigolfo.modeling_doryneon import BlockReadout, DoryNeonConfig, DoryNeonForCausalLM
from parametrominigolfo.train import save_model

TINY_PREFIX = ["linear_attention", "local", "moe"]
TINY_CORE = ["linear_attention", "mlp", "global"]
TINY_TAIL = ["local", "mlp"]


def tiny_config(*, use_attnres: bool = True) -> DoryNeonConfig:
    return DoryNeonConfig(
        vocab_size=128,
        hidden_size=32,
        layer_types=TINY_PREFIX + TINY_CORE + TINY_TAIL,
        n_input_layers=len(TINY_PREFIX),
        n_recurrent_layers=len(TINY_CORE),
        n_output_layers=len(TINY_TAIL),
        n_recurrent_loops=4,
        use_loop_conditioning=False,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_conv_kernel_dim=2,
        linear_num_householder=2,
        loop_conditioning_hidden_size=16,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=4,
        max_position_embeddings=32,
        window=8,
        experts=4,
        top_k_experts=2,
        expert_dim=16,
        shared_dim=16,
        use_attnres=use_attnres,
    )


@pytest.mark.parametrize("use_attnres", [True, False], ids=["N1_con_attnres", "N2_sin_attnres"])
def test_forward_backward_cpu(use_attnres: bool):
    torch.manual_seed(7)
    cfg = tiny_config(use_attnres=use_attnres)
    net = DoryNeonForCausalLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    out = net(x, labels=x, num_loops=1, use_loop_conditioning=False)

    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    out.loss.backward()
    assert net.embed.weight.grad is not None and torch.isfinite(net.embed.weight.grad).all()
    assert net.lm_head.weight.grad is not None and torch.isfinite(net.lm_head.weight.grad).all()
    assert net.lm_head.weight.grad.abs().sum().item() > 0


def test_sin_attnres_desactiva_block_readout():
    torch.manual_seed(11)
    cfg_n1 = tiny_config(use_attnres=True)
    cfg_n2 = tiny_config(use_attnres=False)
    n1 = DoryNeonForCausalLM(cfg_n1)
    n2 = DoryNeonForCausalLM(cfg_n2)

    assert isinstance(n1.readout, BlockReadout)
    assert n2.readout is None
    assert any(name.startswith("readout.") for name, _ in n1.named_parameters())
    assert not any(name.startswith("readout.") for name, _ in n2.named_parameters())
    assert n1.num_parameters() - n2.num_parameters() == 2 * cfg_n1.hidden_size

    # Copiar pesos comunes de N1 a N2: con readout.query == 0, AttnRes equivale a suma residual.
    common = {k: v for k, v in n1.state_dict().items() if not k.startswith("readout.")}
    n2.load_state_dict(common, strict=True)

    x = torch.randint(0, cfg_n1.vocab_size, (2, 12))
    with torch.no_grad():
        logits_n1_init = n1(x, num_loops=1, use_loop_conditioning=False).logits
        logits_n2 = n2(x, num_loops=1, use_loop_conditioning=False).logits
        assert torch.allclose(logits_n1_init, logits_n2, atol=1e-5)

        # Al perturbar query en N1, N1 cambia su salida pero N2 permanece invariante (no tiene AttnRes).
        n1.readout.query.fill_(1.5)
        logits_n1_mod = n1(x, num_loops=1, use_loop_conditioning=False).logits
        assert not torch.allclose(logits_n1_mod, logits_n2, atol=1e-4)


def test_plan_presupuesto_sin_loop_y_coste_attnres():
    cfg_n1 = DoryNeonConfig(use_attnres=True)
    cfg_n2 = DoryNeonConfig(use_attnres=False)

    c1 = cost(cfg_n1, 1, False)
    c2 = cost(cfg_n2, 1, False)
    assert c1["per_token"] - c2["per_token"] == 3 * cfg_n1.hidden_size * 12

    for cfg in (cfg_n1, cfg_n2):
        net = DoryNeonForCausalLM(tiny_config(use_attnres=cfg.use_attnres))
        steps = plan(cfg, muon_cost(net), seed=101, switch=1.0, rows=2 * ROWS)
        assert steps[-1].flops <= BUDGET
        assert steps[-1].flops >= 0.99 * BUDGET
        assert all(not s.mixed for s in steps)
        assert all(k == 1 for s in steps for _, k in s.chunks)
        assert tuple(s.checkpoint for s in steps if s.checkpoint is not None) == MILESTONES
        assert len(steps) * BATCH <= 2 * ROWS


@pytest.mark.parametrize("use_attnres", [True, False], ids=["N1_export", "N2_export"])
def test_export_hf_valida(tmp_path: Path, use_attnres: bool):
    torch.manual_seed(23)
    cfg = tiny_config(use_attnres=use_attnres)
    net = DoryNeonForCausalLM(cfg).eval()
    ck_dir = tmp_path / ("n1" if use_attnres else "n2")
    save_model(net, ck_dir, mixed=False)

    for required in (
        "config.json",
        "model.safetensors",
        "configuration_dory2.py",
        "modeling_dory2.py",
        "modeling_doryneon.py",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        assert (ck_dir / required).exists(), f"Falta {required} en {ck_dir}"

    saved_cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["model_type"] == "doryneon"
    assert saved_cfg["n_recurrent_loops"] == 1
    assert saved_cfg["use_loop_conditioning"] is False
    assert saved_cfg["use_attnres"] is use_attnres
    assert saved_cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_doryneon.DoryNeonForCausalLM"

    loaded_cfg = AutoConfig.from_pretrained(ck_dir, trust_remote_code=True)
    assert loaded_cfg.use_attnres is use_attnres
    loaded = AutoModelForCausalLM.from_pretrained(ck_dir, trust_remote_code=True).eval()
    assert (loaded.readout is not None) is use_attnres

    x = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        ref = net(x, num_loops=1, use_loop_conditioning=False).logits
        got = loaded(x).logits
    assert torch.allclose(ref, got, atol=1e-5)
