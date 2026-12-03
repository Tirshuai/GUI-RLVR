"""EasyR1 / verl custom reward function bridging batch rollouts to `gui_rlvr.rewards`.

Usage in EasyR1 YAML:
    worker:
      reward:
        reward_function: ./plugins/easyr1_reward.py:compute_score
"""

from __future__ import annotations

import json
import os
from typing import Any

from gui_rlvr.rewards import RewardMode, compute_score as core_compute_score


def _parse_ground_truth(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    raise TypeError(f"Unsupported ground_truth payload type: {type(raw)!r}")


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.2,
    reward_mode: RewardMode | None = None,
) -> list[dict[str, float]]:
    """Batch reward entrypoint following EasyR1's `reward_inputs -> list[dict]` contract."""
    mode: RewardMode = reward_mode or os.environ.get("GUI_REWARD_MODE", "distance_shaped")  # type: ignore[assignment]
    acc_weight = max(0.0, 1.0 - format_weight)

    outputs: list[dict[str, float]] = []
    for item in reward_inputs:
        response = str(item.get("response", ""))
        gt = _parse_ground_truth(item["ground_truth"])
        breakdown = core_compute_score(
            response,
            gt,
            reward_mode=mode,
            format_weight=format_weight,
            accuracy_weight=acc_weight,
        )
        outputs.append(
            {
                "overall": float(breakdown.total),
                "format": float(breakdown.format_score),
                "accuracy": float(breakdown.accuracy_score),
            }
        )
    return outputs
