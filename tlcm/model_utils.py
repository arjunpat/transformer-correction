"""Model loading helpers. Set the HF_TOKEN environment variable for gated models."""

import os

from transformers import AutoModelForCausalLM, AutoTokenizer

HF_TOKEN = os.environ.get("HF_TOKEN")

LLAMA_ID = "meta-llama/Llama-3.1-8B-Instruct"


def load_model(model_id, device_map="auto", custom=False, revision=None):
    """Load a model + tokenizer.

    If custom=True (Llama only), uses tlcm.modeling_llama_tlcm, which supports the
    return_mlp_attn / alpha_layer / jacobian_layer kwargs used by the intervention
    experiments.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=HF_TOKEN, revision=revision)
    if custom:
        assert "llama" in model_id.lower(), "custom modeling code is Llama-only"
        from tlcm.modeling_llama_tlcm import LlamaForCausalLM

        model = LlamaForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            token=HF_TOKEN,
            revision=revision,
            torch_dtype="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            token=HF_TOKEN,
            revision=revision,
            torch_dtype="auto",
        )
    return model, tokenizer
