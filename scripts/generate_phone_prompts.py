#!/usr/bin/env python3
"""Write the prompts used by run_llamacpp_scenario.py to a JSON file."""

import argparse
import json
import sys

sys.path.insert(0, ".")

from transformers import AutoTokenizer

from src.prompts import build_prompt_for_scenario

HF_MODELS = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen05": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen15": "Qwen/Qwen2.5-1.5B-Instruct",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="phone_prompts.json")
    parser.add_argument("--prompt-length", type=int, default=256,
                         help="Prompt length in tokens.")
    parser.add_argument("--seed", type=int, default=None,
                         help="Defaults to --prompt-length, as in mode_sweep.")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else args.prompt_length

    scenario = {"prompt_source": "sharegpt"}
    out = {}
    for key, hf_name in HF_MODELS.items():
        tok = AutoTokenizer.from_pretrained(hf_name)
        prompt = build_prompt_for_scenario(scenario, args.prompt_length, tok, seed=seed)
        n_tokens_hf = len(tok(prompt, add_special_tokens=False)["input_ids"])
        out[key] = {"model": hf_name, "prompt": prompt, "n_tokens_hf_tokenizer": n_tokens_hf}
        print(f"{key}: {n_tokens_hf} tokens (HF tokenizer), {len(prompt)} chars")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
