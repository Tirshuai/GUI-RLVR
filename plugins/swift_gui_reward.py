"""ms-swift external reward plugin bridging GRPO rollouts to `gui_rlvr.rewards`.

Usage with ms-swift 4.x:
    swift rlhf --rlhf_type grpo \
        --external_plugins plugins/swift_gui_reward.py \
        --reward_funcs gui_binary gui_format ...
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from gui_rlvr.rewards import RewardMode, compute_score as core_compute_score


def _parse_solution(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    raise TypeError(f"Unsupported solution payload type: {type(raw)!r}")


def score_swift_batch(
    completions: Sequence[str],
    solutions: Sequence[Any],
    *,
    reward_mode: RewardMode = "binary",
    format_weight: float = 0.2,
    accuracy_weight: float = 0.8,
    only_format: bool = False,
) -> list[float]:
    """Pure-Python scorer decoupled from `swift` for easy local unit testing."""
    results: list[float] = []
    for completion, sol in zip(completions, solutions, strict=True):
        gt = _parse_solution(sol)
        breakdown = core_compute_score(
            completion,
            gt,
            reward_mode=reward_mode,
            format_weight=format_weight,
            accuracy_weight=accuracy_weight,
        )
        results.append(float(breakdown.format_score if only_format else breakdown.total))
    return results


try:
    from swift.rewards import ORM, orms  # ms-swift >= 4.x
except ImportError:
    try:
        from swift.plugin import ORM, orms  # ms-swift < 4.x fallback
    except ImportError:  # Allows importing/testing scoring helpers without ms-swift installed.
        ORM = object  # type: ignore[misc, assignment]
        orms = {}  # type: ignore[assignment]


class GuiGroundingORM(ORM):  # type: ignore[valid-type, misc]
    """Configurable ORM adapter for GUI Grounding GRPO in ms-swift."""

    default_reward_mode: RewardMode = "binary"
    default_format_weight: float = 0.2
    default_accuracy_weight: float = 0.8
    default_only_format: bool = False

    def __init__(
        self,
        *args: Any,
        reward_mode: RewardMode | None = None,
        format_weight: float | None = None,
        accuracy_weight: float | None = None,
        only_format: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if ORM is not object:
            try:
                super().__init__(*args, **kwargs)
            except TypeError:
                super().__init__()
        self.reward_mode: RewardMode = (
            self.default_reward_mode if reward_mode is None else reward_mode
        )
        self.format_weight: float = (
            self.default_format_weight if format_weight is None else format_weight
        )
        self.accuracy_weight: float = (
            self.default_accuracy_weight if accuracy_weight is None else accuracy_weight
        )
        self.only_format: bool = (
            self.default_only_format if only_format is None else only_format
        )

    def __call__(self, completions: list[str], solution: list[Any], **kwargs: Any) -> list[float]:
        return score_swift_batch(
            completions,
            solution,
            reward_mode=self.reward_mode,
            format_weight=self.format_weight,
            accuracy_weight=self.accuracy_weight,
            only_format=self.only_format,
        )


def _make_orm_class(
    name: str,
    *,
    reward_mode: RewardMode,
    format_weight: float = 0.2,
    accuracy_weight: float = 0.8,
    only_format: bool = False,
) -> type[GuiGroundingORM]:
    """Build a subclass compatible with ms-swift `orms[name](...)` class instantiation."""
    return type(
        name,
        (GuiGroundingORM,),
        {
            "default_reward_mode": reward_mode,
            "default_format_weight": format_weight,
            "default_accuracy_weight": accuracy_weight,
            "default_only_format": only_format,
        },
    )


orms["gui_binary"] = _make_orm_class("GuiBinaryORM", reward_mode="binary")
orms["gui_distance_shaped"] = _make_orm_class(
    "GuiDistanceShapedORM", reward_mode="distance_shaped"
)
orms["gui_bbox_iou"] = _make_orm_class("GuiBboxIouORM", reward_mode="bbox_iou")
orms["gui_format"] = _make_orm_class(
    "GuiFormatORM", reward_mode="binary", only_format=True
)
orms["gui_binary_acc_only"] = _make_orm_class(
    "GuiBinaryAccOnlyORM", reward_mode="binary", format_weight=0.0, accuracy_weight=1.0
)
orms["gui_distance_acc_only"] = _make_orm_class(
    "GuiDistanceAccOnlyORM",
    reward_mode="distance_shaped",
    format_weight=0.0,
    accuracy_weight=1.0,
)
