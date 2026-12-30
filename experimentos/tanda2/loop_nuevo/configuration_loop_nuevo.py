"""Configuración Hugging Face para LoopedTransformer con input injection (L2) o puerta GRT (L3)."""

from __future__ import annotations

from transformers import PretrainedConfig


class LoopNuevoConfig(PretrainedConfig):
    model_type = "loop_nuevo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        intermediate_size: int = 2048,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 12,
        head_dim: int | None = None,
        max_position_embeddings: int = 1000,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        num_loops: int = 2,
        loop_order: str = "block",
        unrolled_core: bool = False,
        input_injection: bool = False,
        grt_gate: bool = False,
        grt_noise_std: float = 0.01,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = (
            head_dim if head_dim is not None else hidden_size // num_attention_heads
        )
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.loop_order = loop_order
        self.unrolled_core = unrolled_core
        self.input_injection = input_injection
        self.grt_gate = grt_gate
        self.grt_noise_std = grt_noise_std
        self.num_hidden_layers = n_prelude + n_core * num_loops + n_coda

        kwargs.setdefault(
            "auto_map",
            {
                "AutoConfig": "configuration_loop_nuevo.LoopNuevoConfig",
                "AutoModelForCausalLM": "modeling_loop_nuevo.LoopNuevoForCausalLM",
            },
        )
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
