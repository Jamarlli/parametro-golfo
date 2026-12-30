"""Pruebas unitarias para LOOM-MoE: causalidad, routers independientes por vuelta, FLOPs y recarga HF."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "moe_engram"))

from modeling_loom_moe import LoomMoEConfig, LoomMoEForCausalLM
from optim import NorMuonAdamW
from train import TOKENIZADOR_OFICIAL, compute_accounting, max_steps_for_budget, save_hf_checkpoint


class TestLoomMoE(unittest.TestCase):
    def _small_cfg(self):
        return LoomMoEConfig(
            vocab_size=256,
            hidden_size=64,
            num_prelude_layers=1,
            num_core_layers=2,
            num_loops=2,
            num_epilogue_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            moe_intermediate_size=64,
            n_outer_experts=8,
            n_core_experts=12,
            n_shared_experts=1,
            num_experts_per_tok=2,
        )

    def test_causalidad_estricta(self):
        torch.manual_seed(13)
        model = LoomMoEForCausalLM(self._small_cfg()).eval()
        x1 = torch.randint(2, 200, (2, 16))
        x2 = x1.clone()
        x2[:, 9:] = torch.randint(2, 200, (2, 7))
        with torch.no_grad():
            y1 = model(x1).logits
            y2 = model(x2).logits
        diff = (y1[:, :9] - y2[:, :9]).abs().max().item()
        self.assertLess(diff, 1e-5, f"Fuga causal en LoomMoE: {diff}")

    def test_routers_y_balance_por_vuelta(self):
        torch.manual_seed(17)
        model = LoomMoEForCausalLM(self._small_cfg()).train()
        opt = NorMuonAdamW(model)
        x = torch.randint(2, 200, (2, 12))
        loss = model(x, labels=x).loss
        loss.backward()
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(1e-3)
        self.assertTrue(torch.isfinite(loss))
        # Ambas vueltas deben tener bias actualizado independientemente
        bias = model.core[0].mlp.e_score_correction_bias
        self.assertEqual(bias.shape[0], 2)
        self.assertGreater(bias[0].abs().sum().item(), 0.0)
        self.assertGreater(bias[1].abs().sum().item(), 0.0)

    def test_presupuesto_oficial(self):
        cfg = LoomMoEConfig(n_core_experts=48)
        with torch.device("meta"):
            model = LoomMoEForCausalLM(cfg)
            opt = NorMuonAdamW(model)
        probe = compute_accounting(cfg, model, opt, 1, 64)
        steps = max_steps_for_budget(probe["f_tri_per_tok"], 64)
        acct = compute_accounting(cfg, model, opt, steps, 64)
        self.assertLessEqual(acct["flops_ftri"], 3 * 10**17)
        self.assertGreater(acct["tokens"], 900_000_000)

    def test_recarga_hf_trust_remote_code(self):
        torch.manual_seed(19)
        model = LoomMoEForCausalLM(self._small_cfg()).eval()
        x = torch.randint(2, 200, (1, 10))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ck"
            save_hf_checkpoint(model, out, TOKENIZADOR_OFICIAL)
            reloaded = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
            with torch.no_grad():
                y1 = model(x).logits.bfloat16()
                y2 = reloaded(x).logits.bfloat16()
            self.assertLess((y1.float() - y2.float()).abs().max().item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
