"""Sample ShareGPT and Alpaca prompts, cut to an exact token count."""

import html
import json
import os
import random
import re
from typing import List, Optional


SHAREGPT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_RAW_CACHE = os.path.expanduser(
    "~/.cache/edge-llm-bench/sharegpt_vicuna_raw.json"
)
SHAREGPT_TURNS_CACHE = os.path.expanduser(
    "~/.cache/edge-llm-bench/sharegpt_turns.jsonl"
)
SHAREGPT_JSON_URL = (
    f"https://huggingface.co/datasets/{SHAREGPT_REPO}/resolve/main/{SHAREGPT_FILENAME}"
)

_SHAREGPT_TURNS_CACHE: Optional[List[str]] = None


ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
)
ALPACA_CACHE_PATH = os.path.expanduser(
    "~/.cache/edge-llm-bench/alpaca_data.json"
)

_ALPACA_CACHE: Optional[List[dict]] = None


def _strip_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_to_exact_tokens(tokenizer, text: str, target_tokens: int) -> Optional[str]:
    """Cut text to target_tokens tokens, or return None if it is too short."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < target_tokens:
        return None
    return tokenizer.decode(ids[:target_tokens], skip_special_tokens=True)


def _write_jsonl(path: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _read_jsonl(path: str) -> List[str]:
    out: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _extract_sharegpt_turns(conversations: List[dict]) -> List[str]:
    """Conversation prefixes ending at each user turn, plus the user turns alone."""
    turns: List[str] = []
    buf: List[str] = []

    for msg in conversations:
        role = (msg.get("from") or "").lower()
        text = _strip_html(msg.get("value") or "")
        if not text:
            continue

        if role in ("human", "user"):
            buf.append(f"USER: {text}")
            turns.append("\n\n".join(buf))
        elif role in ("gpt", "assistant", "chatgpt"):
            buf.append(f"ASSISTANT: {text}")

    for msg in conversations:
        role = (msg.get("from") or "").lower()
        if role in ("human", "user"):
            text = _strip_html(msg.get("value") or "")
            if text:
                turns.append(text)

    return turns


def _download_sharegpt_raw(force: bool = False) -> str:
    if not force and os.path.isfile(SHAREGPT_RAW_CACHE) and os.path.getsize(SHAREGPT_RAW_CACHE) > 0:
        return SHAREGPT_RAW_CACHE

    os.makedirs(os.path.dirname(SHAREGPT_RAW_CACHE), exist_ok=True)
    print(f"[prompts] Downloading ShareGPT from {SHAREGPT_REPO} ...")

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=SHAREGPT_REPO,
            filename=SHAREGPT_FILENAME,
            repo_type="dataset",
        )
        if downloaded != SHAREGPT_RAW_CACHE:
            import shutil
            shutil.copy2(downloaded, SHAREGPT_RAW_CACHE)
        print(f"[prompts] ShareGPT raw JSON cached at {SHAREGPT_RAW_CACHE}")
        return SHAREGPT_RAW_CACHE
    except ImportError:
        pass

    import httpx

    with httpx.stream("GET", SHAREGPT_JSON_URL, follow_redirects=True, timeout=600.0) as resp:
        resp.raise_for_status()
        with open(SHAREGPT_RAW_CACHE, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
    print(f"[prompts] ShareGPT raw JSON cached at {SHAREGPT_RAW_CACHE}")
    return SHAREGPT_RAW_CACHE


def _build_sharegpt_turn_cache(
    raw_path: str,
    max_conversations: Optional[int] = None,
) -> List[str]:
    print(f"[prompts] Extracting ShareGPT turns from {raw_path} ...")
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_turns: List[str] = []
    seen: set = set()
    limit = max_conversations or len(data)

    for i, example in enumerate(data):
        if i >= limit:
            break
        if (i + 1) % 5000 == 0:
            print(f"[prompts]   processed {i + 1} conversations, {len(all_turns)} turns so far")
        convs = example.get("conversations") or example.get("conversation") or []
        for turn in _extract_sharegpt_turns(convs):
            if turn not in seen:
                seen.add(turn)
                all_turns.append(turn)

    if not all_turns:
        raise RuntimeError("ShareGPT cache build produced zero turns")
    return all_turns


def load_sharegpt_turns(
    force: bool = False,
    cache_path: Optional[str] = None,
    max_conversations: Optional[int] = None,
) -> List[str]:
    """Load ShareGPT prompts, downloading (~1 GB) and caching them on first use."""
    global _SHAREGPT_TURNS_CACHE
    if _SHAREGPT_TURNS_CACHE is not None and not force:
        return _SHAREGPT_TURNS_CACHE

    path = cache_path or SHAREGPT_TURNS_CACHE
    if not force and os.path.isfile(path):
        _SHAREGPT_TURNS_CACHE = _read_jsonl(path)
        print(f"[prompts] Loaded {len(_SHAREGPT_TURNS_CACHE)} ShareGPT turns from cache")
        return _SHAREGPT_TURNS_CACHE

    raw_path = _download_sharegpt_raw(force=force)
    all_turns = _build_sharegpt_turn_cache(raw_path, max_conversations=max_conversations)

    _write_jsonl(path, all_turns)
    _SHAREGPT_TURNS_CACHE = all_turns
    print(f"[prompts] Cached {len(all_turns)} ShareGPT turns to {path}")
    return all_turns


def sample_sharegpt_prompt(
    tokenizer,
    target_tokens: int,
    seed: Optional[int] = None,
    force: bool = False,
    cache_path: Optional[str] = None,
) -> str:
    turns = load_sharegpt_turns(force=force, cache_path=cache_path)
    rng = random.Random(seed)
    indices = list(range(len(turns)))
    rng.shuffle(indices)

    for idx in indices:
        result = truncate_to_exact_tokens(tokenizer, turns[idx], target_tokens)
        if result is not None:
            return result

    raise ValueError(
        f"No ShareGPT turn with >={target_tokens} tokens. "
        "Rebuild cache or use a shorter prompt_length target."
    )


def sample_distinct_sharegpt_prompts(
    tokenizer,
    n: int,
    target_tokens: int,
    seed: Optional[int] = None,
    force: bool = False,
    cache_path: Optional[str] = None,
) -> List[str]:
    turns = load_sharegpt_turns(force=force, cache_path=cache_path)
    rng = random.Random(seed)
    indices = list(range(len(turns)))
    rng.shuffle(indices)

    prompts: List[str] = []
    used: set = set()

    for idx in indices:
        if len(prompts) >= n:
            break
        result = truncate_to_exact_tokens(tokenizer, turns[idx], target_tokens)
        if result is not None and result not in used:
            used.add(result)
            prompts.append(result)

    if len(prompts) < n:
        raise ValueError(
            f"Found only {len(prompts)} distinct ShareGPT prompts "
            f"with >={target_tokens} tokens (requested {n})."
        )
    return prompts


def load_alpaca(force: bool = False, cache_path: Optional[str] = None) -> List[dict]:
    global _ALPACA_CACHE
    if _ALPACA_CACHE is not None and not force:
        return _ALPACA_CACHE

    path = cache_path or ALPACA_CACHE_PATH
    if not force and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        _ALPACA_CACHE = data
        return data

    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("[prompts] Downloading Alpaca ...")
    import httpx

    resp = httpx.get(ALPACA_URL, timeout=120.0, follow_redirects=True)
    resp.raise_for_status()
    with open(path, "w", encoding="utf-8") as f:
        f.write(resp.text)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _ALPACA_CACHE = data
    print(f"[prompts] Cached Alpaca dataset ({len(data)} examples) to {path}")
    return data


def format_alpaca_prompt(item: dict) -> str:
    instruction = (item.get("instruction") or "").strip()
    inp = (item.get("input") or "").strip()

    parts = [
        "Below is an instruction that describes a task"
        + (", paired with an input that provides further context." if inp else ".")
        + " Write a response that appropriately completes the request.",
        "",
        "### Instruction:",
        instruction,
    ]
    if inp:
        parts += ["", "### Input:", inp]
    parts += ["", "### Response:"]
    return "\n".join(parts)


def sample_alpaca_prompt(
    tokenizer,
    target_tokens: int,
    seed: Optional[int] = None,
    force: bool = False,
    cache_path: Optional[str] = None,
) -> str:
    data = load_alpaca(force=force, cache_path=cache_path)
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)

    for idx in indices:
        text = format_alpaca_prompt(data[idx])
        result = truncate_to_exact_tokens(tokenizer, text, target_tokens)
        if result is not None:
            return result

    raise ValueError(
        f"No Alpaca prompt with >={target_tokens} tokens. "
        "Alpaca prompts are typically <200 tokens; use sharegpt for longer targets."
    )


def sample_distinct_alpaca_prompts(
    tokenizer,
    n: int,
    target_tokens: int,
    seed: Optional[int] = None,
    force: bool = False,
    cache_path: Optional[str] = None,
) -> List[str]:
    data = load_alpaca(force=force, cache_path=cache_path)
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)

    prompts: List[str] = []
    used: set = set()

    for idx in indices:
        if len(prompts) >= n:
            break
        text = format_alpaca_prompt(data[idx])
        result = truncate_to_exact_tokens(tokenizer, text, target_tokens)
        if result is not None and result not in used:
            used.add(result)
            prompts.append(result)

    if len(prompts) < n:
        raise ValueError(
            f"Found only {len(prompts)} distinct Alpaca prompts "
            f"with >={target_tokens} tokens (requested {n})."
        )
    return prompts


def build_prompt_for_scenario(
    scenario: dict,
    target_tokens: int,
    tokenizer,
    seed: Optional[int] = None,
) -> str:
    base = scenario.get("prompt_base")
    source = scenario.get("prompt_source", "sharegpt")

    if tokenizer is None:
        raise ValueError("Tokenizer is required for prompt sampling.")

    if base:
        ids = tokenizer(base, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("prompt_base tokenized to empty string.")
        result = truncate_to_exact_tokens(tokenizer, base, target_tokens)
        if result is None:
            reps = max(1, (target_tokens // len(ids)) + 1)
            long_text = tokenizer.decode((ids * reps)[:target_tokens], skip_special_tokens=True)
            return long_text
        return result

    if source == "alpaca" or source.startswith("alpaca:"):
        return sample_alpaca_prompt(tokenizer, target_tokens, seed=seed)

    return sample_sharegpt_prompt(tokenizer, target_tokens, seed=seed)


def build_distinct_prompts_for_scenario(
    scenario: dict,
    n: int,
    target_tokens: int,
    tokenizer,
    seed: Optional[int] = None,
) -> List[str]:
    source = scenario.get("prompt_source", "sharegpt")

    if source == "alpaca" or source.startswith("alpaca:"):
        return sample_distinct_alpaca_prompts(
            tokenizer, n, target_tokens, seed=seed,
        )
    return sample_distinct_sharegpt_prompts(
        tokenizer, n, target_tokens, seed=seed,
    )
