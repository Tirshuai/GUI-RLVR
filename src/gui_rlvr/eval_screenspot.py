"""Offline evaluation harness for GUI grounding predictions (ScreenSpot-style)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from gui_rlvr.coords import point_in_bbox
from gui_rlvr.rewards import TargetMode, parse_model_output


@dataclass(frozen=True)
class EvalSummary:
    total: int
    valid_format_count: int
    hit_count: int
    by_platform: dict[str, dict[str, float]]

    @property
    def format_rate(self) -> float:
        return self.valid_format_count / self.total if self.total else 0.0

    @property
    def accuracy(self) -> float:
        return self.hit_count / self.total if self.total else 0.0


def evaluate_predictions(
    records: Iterable[dict[str, Any]],
    target_mode: TargetMode = "point",
) -> EvalSummary:
    """Evaluate model predictions against ground-truth bounding boxes.

    Each record expects:
      - ``prediction``: raw model output string
      - ``bbox``: [x1, y1, x2, y2] in the same coordinate frame as prediction
      - ``platform`` (optional): e.g. ``"desktop"``, ``"web"``, ``"mobile"``
    """
    total = 0
    valid_cnt = 0
    hit_cnt = 0
    bucket: dict[str, list[int]] = {}

    for rec in records:
        total += 1
        platform = str(rec.get("platform", "unknown"))
        if platform not in bucket:
            bucket[platform] = [0, 0]  # [hits, count]
        bucket[platform][1] += 1

        parsed = parse_model_output(rec["prediction"], target_mode=target_mode)
        if parsed.valid_format and parsed.point is not None:
            valid_cnt += 1
            if point_in_bbox(parsed.point, rec["bbox"]):
                hit_cnt += 1
                bucket[platform][0] += 1

    by_platform = {
        k: {"count": v[1], "accuracy": v[0] / v[1] if v[1] else 0.0}
        for k, v in bucket.items()
    }
    return EvalSummary(
        total=total,
        valid_format_count=valid_cnt,
        hit_count=hit_cnt,
        by_platform=by_platform,
    )


def evaluate_jsonl(path: Path, target_mode: TargetMode = "point") -> EvalSummary:
    with path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return evaluate_predictions(records, target_mode=target_mode)
