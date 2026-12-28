import json
import os
import re
from datetime import datetime, timezone
from typing import Optional


def model_slug(model_name: str) -> str:
    """Filesystem-safe name for a Hub ID or local model path."""
    base = os.path.basename(os.path.normpath(model_name)) or model_name
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return slug or "model"


def results_root(device_slug: str, engine: str, power_source: str) -> str:
    return os.path.join("results", device_slug, engine, power_source)


def _session_path(root: str, slug: str) -> str:
    return os.path.join(root, slug, ".active_run")


def read_active_run(root: str, slug: str) -> Optional[str]:
    path = _session_path(root, slug)
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("timestamp")


def create_run_session(root: str, slug: str) -> str:
    """Create results/.../<timestamp>/ and mark it as the active session."""
    base_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stamp = base_stamp
    suffix = 1
    while True:
        run_dir = os.path.join(root, slug, stamp)
        if not os.path.exists(run_dir):
            break
        suffix += 1
        stamp = f"{base_stamp}-{suffix}"

    os.makedirs(run_dir, exist_ok=True)

    session = {
        "timestamp": stamp,
        "model_slug": slug,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": run_dir,
    }
    os.makedirs(os.path.dirname(_session_path(root, slug)), exist_ok=True)
    with open(_session_path(root, slug), "w") as f:
        json.dump(session, f, indent=2)

    with open(os.path.join(run_dir, ".run_started"), "w") as f:
        f.write(session["created_at_utc"] + "\n")

    return stamp


def resolve_run_timestamp(root: str, slug: str, new_run: bool) -> str:
    """Reuse the active session, or start a new one."""
    if new_run:
        return create_run_session(root, slug)

    existing = read_active_run(root, slug)
    if existing is not None:
        run_dir = os.path.join(root, slug, existing)
        os.makedirs(run_dir, exist_ok=True)
        return existing

    return create_run_session(root, slug)


def output_path(root: str, scenario_name: str, slug: str, run_stamp: str) -> str:
    return os.path.join(root, slug, run_stamp, f"{scenario_name}.csv")
