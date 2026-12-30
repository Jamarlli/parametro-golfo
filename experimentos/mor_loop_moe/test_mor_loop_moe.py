"""Pruebas unitarias para MoR-Loop-MoE: causalidad estricta, profundidad dinámica, optimizador, presupuesto y recarga HF."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from modeling_mor_loop_moe import MoRLoopMoEConfig, MoRLoopMoEForCausalLM
from train import TOKENIZADOR_OFICIAL, compute_accounting, max_steps_for_budget, save_hf_checkpoint

sys.path.append(str(Path(__file__).resolve().parents[1] / "moe_engram"))
from optim import NorMuonAdamW  # noqa: E402


class TestMoRLoopMoE(unittest.TestCase):
    def _small_cfg(self):
        return MoRLoopMoEConfig(
            vocab_size=256,
            hidden_size=64,
            num_prelude_layers=1,
            num_core_layers=2,
            max_loops=3,
            num_epilogue_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            moe_intermediate_size=64,
            n_outer_experts=8,
            n_core_experts=12,
            n_shared_experts=1,
            num_experts_per_tok=2,
            target_mean_loops=1.45,
        )

    def test_causalidad_estricta(self):
        torch.manual_seed(7)
        model = MoRLoopMoEForCausalLM(self._small_cfg()).eval()
        x1 = torch.randint(2, 200, (2, 16))
        x2 = x1.clone()
        x2[:, 10:] = torch.randint(2, 200, (2, 6))
        with torch.no_grad():
            y1 = model(x1).logits
            y2 = model(x2).logits
        diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
        self.assertLess(diff, 1e-5, f"Fuga causal en MoR-Loop-MoE: {diff}")

    def test_step_optimizador_y_gradientes_depth_router(self):
        torch.manual_seed(3)
        model = MoRLoopMoEForCausalLM(self._small_cfg()).train()
        opt = NorMuonAdamW(model)
        x = torch.randint(2, 200, (2, 12))
        loss = model(x, labels=x).loss
        loss.backward()
        # Comprobar que el router de profundidad recibe gradiente
        self.assertIsNotNone(model.depth_routers[0].weight.grad)
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(1e-3)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(model.last_mean_loops, 1.0)
        self.assertLessEqual(model.last_mean_loops, 3.0)

    def test_presupuesto_oficial(self):
        cfg = MoRLoopMoEConfig()
        with torch.device("meta"):
            model = MoRLoopMoEForCausalLM(cfg)
            opt = NorMuonAdamW(model)
        probe = compute_accounting(cfg, model, opt, 1, 64)
        steps = max_steps_for_budget(probe["f_tri_per_tok"], 64)
        acct = compute_accounting(cfg, model, opt, steps, 64)
        self.assertLessEqual(acct["flops_ftri"], 3 * 10**17)
        self.assertGreater(acct["tokens"], 900_000_000)

    def test_recarga_hf_trust_remote_code(self):
        torch.manual_seed(5)
        model = MoRLoopMoEForCausalLM(self._small_cfg()).eval()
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
