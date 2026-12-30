"""Pruebas unitarias para DeltaNet-Híbrido: equivalencia WY chunkwise vs recurrente, causalidad, <eos>, presupuesto y HF."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from modeling_deltanet_hibrido import (
    DeltaNetHibridoConfig,
    DeltaNetHibridoForCausalLM,
    gated_deltanet_chunkwise,
    gated_deltanet_recurrent,
)
from train import TOKENIZADOR_OFICIAL, compute_accounting, max_steps_for_budget, save_hf_checkpoint

sys.path.append(str(Path(__file__).resolve().parents[1] / "moe_engram"))
from optim import NorMuonAdamW  # noqa: E402


class TestDeltaNetHibrido(unittest.TestCase):
    def _small_cfg(self):
        return DeltaNetHibridoConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            moe_intermediate_size=64,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            attn_layers=(3,),
            deltanet_chunk_size=8,
            deltanet_conv_kernel=4,
        )

    def test_equivalencia_chunkwise_vs_recurrente(self):
        torch.manual_seed(42)
        b, h, t, d = 2, 3, 21, 16
        q = F.normalize(torch.randn(b, h, t, d), p=2, dim=-1)
        k = F.normalize(torch.randn(b, h, t, d), p=2, dim=-1)
        v = torch.randn(b, h, t, d)
        log_alpha = F.logsigmoid(torch.randn(b, h, t) + 1.5)
        log_alpha[:, :, 11] = -30.0  # simular corte <eos>
        alpha = torch.exp(log_alpha)
        beta = torch.sigmoid(torch.randn(b, h, t))

        y_ref = gated_deltanet_recurrent(q, k, v, alpha, beta)
        y_chk = gated_deltanet_chunkwise(q, k, v, log_alpha, beta, chunk_size=8)
        diff = (y_ref - y_chk).abs().max().item()
        self.assertLess(diff, 1e-4, f"Divergencia WY chunkwise vs recurrente: {diff}")

    def test_causalidad_estricta(self):
        torch.manual_seed(7)
        model = DeltaNetHibridoForCausalLM(self._small_cfg()).eval()
        x1 = torch.randint(2, 200, (2, 20))
        x2 = x1.clone()
        x2[:, 12:] = torch.randint(2, 200, (2, 8))
        with torch.no_grad():
            y1 = model(x1).logits
            y2 = model(x2).logits
        diff = (y1[:, :12] - y2[:, :12]).abs().max().item()
        self.assertLess(diff, 1e-5, f"Fuga causal en DeltaNet-Híbrido: {diff}")

    def test_step_optimizador_y_balance(self):
        torch.manual_seed(3)
        model = DeltaNetHibridoForCausalLM(self._small_cfg()).train()
        opt = NorMuonAdamW(model)
        x = torch.randint(2, 200, (2, 18))
        x[:, 7] = 1  # <eos> en medio
        loss = model(x, labels=x).loss
        loss.backward()
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(1e-3)
        self.assertTrue(torch.isfinite(loss))

    def test_presupuesto_oficial(self):
        cfg = DeltaNetHibridoConfig()
        with torch.device("meta"):
            model = DeltaNetHibridoForCausalLM(cfg)
            opt = NorMuonAdamW(model)
        probe = compute_accounting(cfg, model, opt, 1, 64)
        steps = max_steps_for_budget(probe["f_tri_per_tok"], 64)
        acct = compute_accounting(cfg, model, opt, steps, 64)
        self.assertLessEqual(acct["flops_ftri"], 3 * 10**17)
        self.assertGreater(acct["tokens"], 700_000_000)

    def test_recarga_hf_trust_remote_code(self):
        torch.manual_seed(5)
        model = DeltaNetHibridoForCausalLM(self._small_cfg()).eval()
        x = torch.randint(2, 200, (1, 14))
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
