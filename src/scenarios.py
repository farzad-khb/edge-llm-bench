from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


def load_scenarios(config_path: str = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "scenarios.yaml"
    else:
        config_path = Path(config_path)

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_scenario(name: str, config_path: str = None) -> Dict[str, Any]:
    scenarios = load_scenarios(config_path)
    if name not in scenarios:
        raise KeyError(f"Scenario '{name}' not found in scenarios.yaml")
    return scenarios[name]


def with_sentinel(values: List[Any], enabled: bool) -> List[Tuple[Any, bool]]:
    """Pair each value with is_sentinel; if enabled, repeat the first value at the end as a drift check."""
    plan = [(v, False) for v in values]
    if enabled and values:
        plan.append((values[0], True))
    return plan
