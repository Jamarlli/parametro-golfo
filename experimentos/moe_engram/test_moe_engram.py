"""Pruebas unitarias para MoE-Engram: causalidad estricta, aislamiento <eos>, MorfoByte, FLOPs y recarga HF."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from modeling_moe_engram import (
    MoEEngramConfig,
    MoEEngramForCausalLM,
    build_canon_table,
    build_morfobyte_table,
)
from optim import NorMuonAdamW
from train import TOKENIZADOR_OFICIAL, compute_accounting, max_steps_for_budget, save_hf_checkpoint


class TestMoEEngram(unittest.TestCase):
    def _small_cfg(self, ngram_mode="engram", use_morfobyte=False):
        return MoEEngramConfig(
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
            ngram_mode=ngram_mode,
            bigram_buckets=(503, 509),
            trigram_buckets=(521, 523),
            ngram_head_dim=8,
            engram_layers=(0, 2),
            ple_dim=16,
            use_morfobyte=use_morfobyte,
            morfobyte_buckets=509,
            morfobyte_max_ngrams=8,
            morfobyte_dim=16,
        )

    def test_causalidad_estricta(self):
        for mode in ("engram", "ple"):
            for morfo in (False, True):
                torch.manual_seed(7)
                cfg = self._small_cfg(mode, morfo)
                model = MoEEngramForCausalLM(cfg).eval()
                if morfo:
                    tbl = [[1 + ((i + j) % 500) for j in range(8)] for i in range(256)]
                    cnt = [8] * 256
                    model.morfobyte.set_morfobyte_table(tbl, cnt)
                x1 = torch.randint(2, 200, (2, 16))
                x2 = x1.clone()
                x2[:, 10:] = torch.randint(2, 200, (2, 6))
                with torch.no_grad():
                    y1 = model(x1).logits
                    y2 = model(x2).logits
                diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
                self.assertLess(diff, 1e-5, f"Fuga causal en mode={mode} morfo={morfo}: {diff}")

    def test_aislamiento_eos_ngramas(self):
        torch.manual_seed(11)
        cfg = self._small_cfg("engram", False)
        model = MoEEngramForCausalLM(cfg).eval()
        # Dos secuencias que difieren antes de <eos>=1 pero son idénticas después
        x1 = torch.tensor([[10, 20, 30, 1, 40, 50, 60]])
        x2 = torch.tensor([[99, 88, 77, 1, 40, 50, 60]])
        mem1 = model.ngram_mem.lookup(x1, torch.float32)
        mem2 = model.ngram_mem.lookup(x2, torch.float32)
        diff = (mem1[:, 4:] - mem2[:, 4:]).abs().max().item()
        self.assertEqual(diff, 0.0, f"Fuga entre documentos en n-gramas: {diff}")

    def test_step_optimizador_y_balance(self):
        torch.manual_seed(3)
        cfg = self._small_cfg("engram", True)
        model = MoEEngramForCausalLM(cfg).train()
        opt = NorMuonAdamW(model)
        x = torch.randint(2, 200, (2, 12))
        loss = model(x, labels=x).loss
        loss.backward()
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(1e-3)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.layers[0].mlp.e_score_correction_bias.abs().sum().item(), 0.0)

    def test_presupuesto_oficial_y_tablas_tokenizador(self):
        tok_json = TOKENIZADOR_OFICIAL / "tokenizer.json"
        canon = build_canon_table(tok_json, 16384, 1, 0)
        self.assertEqual(len(canon), 16384)
        self.assertEqual(canon[0], 0)
        self.assertEqual(canon[1], 1)

        tbl, cnt = build_morfobyte_table(tok_json, 16384, 16381, 16, 1, 0)
        self.assertEqual(len(tbl), 16384)
        self.assertGreater(sum(1 for c in cnt if c > 0), 15000)

        for mode, morfo in (("engram", False), ("ple", False), ("engram", True)):
            cfg = MoEEngramConfig(ngram_mode=mode, use_morfobyte=morfo)
            with torch.device("meta"):
                model = MoEEngramForCausalLM(cfg)
                opt = NorMuonAdamW(model)
            probe = compute_accounting(cfg, model, opt, 1, 64)
            steps = max_steps_for_budget(probe["f_tri_per_tok"], 64)
            acct = compute_accounting(cfg, model, opt, steps, 64)
            self.assertLessEqual(acct["flops_ftri"], 3 * 10**17)
            self.assertGreater(acct["tokens"], 850_000_000)

    def test_recarga_hf_trust_remote_code(self):
        torch.manual_seed(5)
        cfg = self._small_cfg("engram", True)
        model = MoEEngramForCausalLM(cfg).eval()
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
