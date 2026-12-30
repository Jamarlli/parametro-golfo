"""Pruebas unitarias para Soft-MTP: causalidad estricta, pérdida Soft-MTP con <eos>, optimizador, presupuesto y recarga HF."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from modeling_soft_mtp import SoftMTPConfig, SoftMTPForCausalLM
from train import TOKENIZADOR_OFICIAL, compute_accounting, max_steps_for_budget, save_hf_checkpoint

sys.path.append(str(Path(__file__).resolve().parents[1] / "moe_engram"))
from optim import NorMuonAdamW  # noqa: E402


class TestSoftMTP(unittest.TestCase):
    def _small_cfg(self):
        return SoftMTPConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            moe_intermediate_size=64,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            mtp_heads=2,
            mtp_weight=0.25,
        )

    def test_causalidad_estricta(self):
        torch.manual_seed(7)
        model = SoftMTPForCausalLM(self._small_cfg()).eval()
        x1 = torch.randint(2, 200, (2, 16))
        x2 = x1.clone()
        x2[:, 10:] = torch.randint(2, 200, (2, 6))
        with torch.no_grad():
            y1 = model(x1).logits
            y2 = model(x2).logits
        diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
        self.assertLess(diff, 1e-5, f"Fuga causal en Soft-MTP: {diff}")

    def test_step_optimizador_y_gradientes_mtp(self):
        torch.manual_seed(3)
        model = SoftMTPForCausalLM(self._small_cfg()).train()
        opt = NorMuonAdamW(model)
        x = torch.randint(2, 200, (2, 12))
        x[:, 5] = 1  # <eos> en medio para probar aislamiento
        loss = model(x, labels=x).loss
        loss.backward()
        self.assertIsNotNone(model.mtp_heads[0].proj.weight.grad)
        self.assertGreater(model.mtp_heads[0].proj.weight.grad.abs().sum().item(), 0.0)
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(1e-3)
        self.assertTrue(torch.isfinite(loss))

    def test_presupuesto_oficial(self):
        cfg = SoftMTPConfig()
        with torch.device("meta"):
            model = SoftMTPForCausalLM(cfg)
            opt = NorMuonAdamW(model)
        probe = compute_accounting(cfg, model, opt, 1, 64)
        steps = max_steps_for_budget(probe["f_tri_per_tok"], 64)
        acct = compute_accounting(cfg, model, opt, steps, 64)
        self.assertLessEqual(acct["flops_ftri"], 3 * 10**17)
        self.assertGreater(acct["tokens"], 600_000_000)

    def test_recarga_hf_trust_remote_code(self):
        torch.manual_seed(5)
        model = SoftMTPForCausalLM(self._small_cfg()).eval()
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
