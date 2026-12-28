"""vLLM versions of the batch-size and prompt-length sweeps.

vLLM can interleave prefill and decode across requests, so only TTFT and TPOT
are reported, not separate prefill and decode times.
"""

from contextlib import ExitStack
from typing import Any, Dict, List, Optional, Tuple
import csv
import os
import time

from src.prompts import build_prompt_for_scenario, build_distinct_prompts_for_scenario
from src.scenarios import with_sentinel

# Prompts are already cut to an exact length; do not let vLLM add a BOS token.
TOKENIZATION_KWARGS = {"add_special_tokens": False}


def _requests_sidecar_path(outfile: str) -> str:
    return os.path.splitext(outfile)[0] + "_requests.csv"


def _extract_request_metrics(output, wall_start_ts: float) -> Optional[Dict[str, Any]]:
    m = output.metrics
    if m is None:
        return None

    num_gen = len(output.outputs[0].token_ids) if output.outputs else 0
    ttft_s = m.first_token_latency

    n_subsequent = num_gen - 1
    if n_subsequent > 0 and m.last_token_ts > m.first_token_ts:
        tpot_s = (m.last_token_ts - m.first_token_ts) / n_subsequent
    else:
        tpot_s = 0.0

    return {
        "ttft_s": ttft_s,
        "client_ttft_s": m.arrival_time + m.first_token_latency - wall_start_ts,
        "tpot_s": tpot_s,
        "num_generated_tokens": num_gen,
        "num_prompt_tokens": len(output.prompt_token_ids or []),
    }


def _generate_and_measure(
    llm,
    prompts: List[str],
    sampling_params,
) -> Tuple[List[Dict[str, Any]], float, float]:
    wall_start_ts = time.time()
    outputs = llm.generate(
        prompts, sampling_params, use_tqdm=False,
        tokenization_kwargs=TOKENIZATION_KWARGS,
    )
    wall_end_ts = time.time()

    per_request = []
    for out in outputs:
        rm = _extract_request_metrics(out, wall_start_ts)
        if rm is not None:
            per_request.append(rm)
    return per_request, wall_start_ts, wall_end_ts


def _aggregate_row(per_request: List[Dict[str, Any]]) -> Dict[str, float]:
    """Batch means; per-request values go to the _requests.csv file."""
    n = len(per_request)
    if n == 0:
        return {
            "n_prompt_tokens_total": 0, "n_prompt_tokens_mean": 0.0,
            "n_generated_tokens_total": 0, "n_generated_tokens_per_seq": 0.0,
            "ttft_ms": 0.0, "tpot_ms": 0.0, "decode_toks_per_sec": 0.0, "client_ttft_ms": 0.0,
        }
    n_prompt_total = sum(r["num_prompt_tokens"] for r in per_request)
    n_gen_total = sum(r["num_generated_tokens"] for r in per_request)
    mean_ttft_s = sum(r["ttft_s"] for r in per_request) / n
    mean_tpot_s = sum(r["tpot_s"] for r in per_request) / n
    return {
        "n_prompt_tokens_total": n_prompt_total,
        "n_prompt_tokens_mean": n_prompt_total / n,
        "n_generated_tokens_total": n_gen_total,
        "n_generated_tokens_per_seq": n_gen_total / n,
        "ttft_ms": mean_ttft_s * 1000.0,
        "tpot_ms": mean_tpot_s * 1000.0,
        "decode_toks_per_sec": (1.0 / mean_tpot_s) if mean_tpot_s > 0 else 0.0,
        "client_ttft_ms": sum(r["client_ttft_s"] for r in per_request) / n * 1000.0,
    }


def _write_requests(writer: "csv.writer", config_id: str, per_request: List[Dict[str, Any]]) -> None:
    for req_idx, r in enumerate(per_request):
        writer.writerow([
            config_id, req_idx,
            r["num_prompt_tokens"], r["num_generated_tokens"],
            r["ttft_s"] * 1000.0, r["tpot_s"] * 1000.0, r["client_ttft_s"] * 1000.0,
        ])


def _open_result_writers(outfile: str, stack: ExitStack) -> Tuple["csv.writer", "csv.writer"]:
    f = stack.enter_context(open(outfile, "w", newline=""))
    fr = stack.enter_context(open(_requests_sidecar_path(outfile), "w", newline=""))
    writer = csv.writer(f)
    requests_writer = csv.writer(fr)
    requests_writer.writerow([
        "config_id", "request_idx",
        "n_prompt_tokens", "n_generated_tokens", "ttft_ms", "tpot_ms", "client_ttft_ms",
    ])
    return writer, requests_writer


def _warmup(llm, prompts: List[str], sampling_params, n_warmup: int) -> None:
    for _ in range(max(0, n_warmup)):
        llm.generate(
            prompts, sampling_params, use_tqdm=False,
            tokenization_kwargs=TOKENIZATION_KWARGS,
        )


_COMMON_HEADER = [
    "scenario", "engine", "config_id", "batch_size",
    "prompt_length_target", "max_new_tokens",
    "n_prompt_tokens_total", "n_prompt_tokens_mean",
    "n_generated_tokens_total", "n_generated_tokens_per_seq",
    "ttft_ms", "tpot_ms", "decode_toks_per_sec",
    "wall_start_ts", "wall_end_ts", "is_sentinel", "prompt_example", "client_ttft_ms",
]


def _write_row(
    writer: "csv.writer",
    scenario_name: str,
    config_id: str,
    batch_size: int,
    prompt_length: int,
    max_new_tokens: int,
    agg: Dict[str, float],
    wall_start_ts: float,
    wall_end_ts: float,
    is_sentinel: bool,
    prompt_example: str,
) -> None:
    writer.writerow([
        scenario_name, "vllm", config_id, batch_size,
        prompt_length, max_new_tokens,
        agg["n_prompt_tokens_total"], agg["n_prompt_tokens_mean"],
        agg["n_generated_tokens_total"], agg["n_generated_tokens_per_seq"],
        agg["ttft_ms"], agg["tpot_ms"], agg["decode_toks_per_sec"],
        wall_start_ts, wall_end_ts, is_sentinel,
        prompt_example[:200], agg["client_ttft_ms"],
    ])


def run_vllm_batch_sweep(
    llm,
    tokenizer,
    scenario: Dict[str, Any],
    outfile: str,
) -> None:
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    prompt_length = scenario["prompt_length"]
    max_new_tokens = scenario["max_new_tokens"]
    batch_sizes = scenario["batch_sizes"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    sentinel_repeat = scenario.get("sentinel_repeat", False)

    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)

    with ExitStack() as stack:
        writer, requests_writer = _open_result_writers(outfile, stack)
        writer.writerow(_COMMON_HEADER)

        for bs, is_sentinel in with_sentinel(batch_sizes, sentinel_repeat):
            prompts = build_distinct_prompts_for_scenario(
                scenario, bs, prompt_length, tokenizer, seed=bs,
            )
            _warmup(llm, prompts, sampling_params, warmup_runs)
            suffix = "_sentinel" if is_sentinel else ""
            for run_idx in range(runs_per):
                config_id = f"batch={bs}{suffix}_run={run_idx}"
                per_request, wall_start_ts, wall_end_ts = _generate_and_measure(
                    llm, prompts, sampling_params,
                )
                agg = _aggregate_row(per_request)
                _write_requests(requests_writer, config_id, per_request)
                _write_row(
                    writer, "vllm_batch_sweep", config_id, bs,
                    prompt_length, max_new_tokens, agg,
                    wall_start_ts, wall_end_ts, is_sentinel, prompts[0],
                )


def run_vllm_prompt_length_sweep(
    llm,
    tokenizer,
    scenario: Dict[str, Any],
    outfile: str,
) -> None:
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    prompt_lengths = scenario["prompt_lengths"]
    max_new_tokens = scenario["max_new_tokens"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    sentinel_repeat = scenario.get("sentinel_repeat", False)

    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)

    with ExitStack() as stack:
        writer, requests_writer = _open_result_writers(outfile, stack)
        writer.writerow(_COMMON_HEADER)

        for pl, is_sentinel in with_sentinel(prompt_lengths, sentinel_repeat):
            prompt = build_prompt_for_scenario(scenario, pl, tokenizer, seed=pl)
            _warmup(llm, [prompt], sampling_params, warmup_runs)
            suffix = "_sentinel" if is_sentinel else ""
            for run_idx in range(runs_per):
                config_id = f"promptlen={pl}{suffix}_run={run_idx}"
                per_request, wall_start_ts, wall_end_ts = _generate_and_measure(
                    llm, [prompt], sampling_params,
                )
                agg = _aggregate_row(per_request)
                _write_requests(requests_writer, config_id, per_request)
                _write_row(
                    writer, "vllm_prompt_length_sweep", config_id, 1,
                    pl, max_new_tokens, agg,
                    wall_start_ts, wall_end_ts, is_sentinel, prompt,
                )
