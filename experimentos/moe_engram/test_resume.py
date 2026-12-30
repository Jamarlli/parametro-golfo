"""Prueba unitaria de corte y reanudación exacta en CPU (pesos, NorMuonAdamW 3D, RNG y rotación de 2 ficheros)."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from modeling_moe_engram import MoEEngramConfig, MoEEngramForCausalLM
from optim import NorMuonAdamW
from resume_utils import (
    RESUME_LATEST,
    RESUME_PREV,
    capture_rng_state,
    cleanup_resume_checkpoints,
    load_resume_checkpoint,
    restore_rng_state,
    save_resume_checkpoint,
)


class TestResumeExacto(unittest.TestCase):
    def _small_cfg(self):
        return MoEEngramConfig(
            vocab_size=128,
            hidden_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            moe_intermediate_size=48,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            ngram_mode="engram",
            bigram_buckets=(251, 257),
            trigram_buckets=(263, 269),
            ngram_head_dim=8,
            engram_layers=(0,),
            use_morfobyte=False,
        )

    def _run_step(self, model, opt, x, y, step, total_steps=6):
        lr_scale = 0.2 + 0.8 * (step / total_steps)
        opt.set_lr_scale(lr_scale)
        logits = model(input_ids=x, use_cache=False).logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.update_moe_balance(1e-3)
        return float(loss.detach().item())

    def test_corte_y_reanudacion_identica_en_cpu(self):
        cfg = self._small_cfg()
        gen = torch.Generator().manual_seed(1234)
        batches = [(torch.randint(2, 120, (2, 12), generator=gen), torch.randint(2, 120, (2, 12), generator=gen)) for _ in range(6)]

        # Corrida A: 6 pasos continuos
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        model_a = MoEEngramForCausalLM(cfg).train()
        opt_a = NorMuonAdamW(model_a)
        losses_a = [self._run_step(model_a, opt_a, *batches[i], step=i + 1) for i in range(6)]

        # Corrida B: 3 pasos -> guardar resume -> destruir -> cargar resume -> pasos 4..6
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            random.seed(99)
            np.random.seed(99)
            torch.manual_seed(99)
            model_b = MoEEngramForCausalLM(cfg).train()
            opt_b = NorMuonAdamW(model_b)
            losses_b = []
            for i in range(3):
                losses_b.append(self._run_step(model_b, opt_b, *batches[i], step=i + 1))
                # Guardar en paso 2 y paso 3 para probar rotación de 2 ficheros
                if i in (1, 2):
                    save_resume_checkpoint(
                        out,
                        {
                            "step": i + 1,
                            "model": {k: v.detach().cpu() for k, v in model_b.state_dict().items()},
                            "opt": opt_b.state_dict(),
                            "rng": capture_rng_state(),
                        },
                    )

            self.assertTrue((out / RESUME_LATEST).exists())
            self.assertTrue((out / RESUME_PREV).exists())

            # Nuevo modelo y optimizador desde cero
            model_r = MoEEngramForCausalLM(cfg).train()
            opt_r = NorMuonAdamW(model_r)
            state, path = load_resume_checkpoint(out)
            self.assertEqual(path.name, RESUME_LATEST)
            self.assertEqual(state["step"], 3)
            model_r.load_state_dict(state["model"], strict=True)
            opt_r.load_state_dict(state["opt"])
            restore_rng_state(state["rng"])

            for i in range(3, 6):
                losses_b.append(self._run_step(model_r, opt_r, *batches[i], step=i + 1))

            for la, lb in zip(losses_a, losses_b):
                self.assertAlmostEqual(la, lb, places=5)

            model_a.eval()
            model_r.eval()
            probe = batches[0][0]
            with torch.no_grad():
                ya = model_a(probe).logits
                yr = model_r(probe).logits
            self.assertLess((ya - yr).abs().max().item(), 1e-5)

            # Probar fallback a resume_prev.pt si resume_latest.pt se corrompe
            (out / RESUME_LATEST).write_bytes(b"corrupto")
            state_fb, path_fb = load_resume_checkpoint(out)
            self.assertEqual(path_fb.name, RESUME_PREV)
            self.assertEqual(state_fb["step"], 2)

            cleanup_resume_checkpoints(out)
            self.assertFalse((out / RESUME_LATEST).exists())
            self.assertFalse((out / RESUME_PREV).exists())


if __name__ == "__main__":
    unittest.main()
