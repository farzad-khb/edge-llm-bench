import os
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


_ORIGINAL_NUM_THREADS = torch.get_num_threads()


def _pretrained_kwargs_for_model(model_name: str) -> dict:
    model_name_lower = model_name.lower()
    kwargs = {}

    if "qwen" in model_name_lower or "phi-2" in model_name_lower:
        kwargs["trust_remote_code"] = True

    return kwargs

def load_model_and_tokenizer(
    model_name: str,
    device: str = "cuda",
    quantization: str = "fp16",
    cpu_threads: Optional[int] = None,
):
    """Load a causal LM. quantization is one of fp16, fp32, 4bit (NF4) or 8bit."""
    print(f"[model_loader] Loading model={model_name} device={device} quant={quantization}")

    if device == "cpu":
        n_threads = cpu_threads if cpu_threads is not None else (os.cpu_count() or 1)
        torch.set_num_threads(n_threads)
        print(f"[model_loader] device=cpu: torch.set_num_threads({n_threads})")
    else:
        # The thread count is process-wide; undo what an earlier CPU mode set.
        torch.set_num_threads(_ORIGINAL_NUM_THREADS)

    pretrained_kwargs = _pretrained_kwargs_for_model(model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name, **pretrained_kwargs)

    model_kwargs = dict(pretrained_kwargs)
    if os.environ.get("LLM_ATTN_IMPLEMENTATION"):
        model_kwargs["attn_implementation"] = os.environ["LLM_ATTN_IMPLEMENTATION"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quantization in ("4bit", "8bit"):
        if device != "cuda":
            raise ValueError("4bit/8bit quantization is only supported on GPU in this setup.")

        if quantization == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            quant_config = BitsAndBytesConfig(
                load_in_8bit=True,
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.float16,
            **model_kwargs,
        )
    else:
        if quantization == "fp32":
            dtype = torch.float32
        elif device == "cuda":
            dtype = torch.float16
        elif device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            **model_kwargs,
        )
        model.to(device)

    model.eval()
    return model, tokenizer


def describe_model(model) -> dict:
    """Model and threading attributes recorded with every run."""
    return {
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "num_parameters": model.num_parameters(),
        "torch_dtype": str(model.dtype),
        "num_attention_heads": getattr(model.config, "num_attention_heads", None),
        "num_key_value_heads": getattr(model.config, "num_key_value_heads", None),
        "cpu_num_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
    }
