"""Offline evaluation harness for GUI grounding predictions (ScreenSpot-style)."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from gui_rlvr.coords import point_in_bbox
from gui_rlvr.rewards import ReasoningMode, TargetMode, extract_raw_coords, parse_model_output


@dataclass(frozen=True)
class EvalSummary:
    total: int
    valid_format_count: int
    hit_count: int
    raw_hit_count: int
    by_platform: dict[str, dict[str, float]]
    by_data_type: dict[str, dict[str, float]]
    by_platform_and_type: dict[str, dict[str, float]]

    @property
    def format_rate(self) -> float:
        return self.valid_format_count / self.total if self.total else 0.0

    @property
    def accuracy(self) -> float:
        return self.hit_count / self.total if self.total else 0.0

    @property
    def raw_hit_rate(self) -> float:
        return self.raw_hit_count / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "valid_format_count": self.valid_format_count,
            "hit_count": self.hit_count,
            "raw_hit_count": self.raw_hit_count,
            "format_rate": self.format_rate,
            "accuracy": self.accuracy,
            "raw_hit_rate": self.raw_hit_rate,
            "by_platform": self.by_platform,
            "by_data_type": self.by_data_type,
            "by_platform_and_type": self.by_platform_and_type,
        }


def _finalize_buckets(raw: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "hits": v[0],
            "count": v[1],
            "accuracy": v[0] / v[1] if v[1] else 0.0,
        }
        for k, v in sorted(raw.items())
    }


def _bump_bucket(raw: dict[str, list[int]], key: str, is_hit: bool) -> None:
    if key not in raw:
        raw[key] = [0, 0]
    raw[key][1] += 1
    if is_hit:
        raw[key][0] += 1


def evaluate_predictions(
    records: Iterable[dict[str, Any]],
    target_mode: TargetMode = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> EvalSummary:
    """Evaluate model predictions against ground-truth bounding boxes.

    Each record expects:
      - ``prediction``: raw model output string
      - ``bbox``: [x1, y1, x2, y2] in the same coordinate frame as prediction
      - ``platform`` (optional): e.g. ``"desktop"``, ``"web"``, ``"mobile"``
      - ``data_type`` (optional): e.g. ``"text"``, ``"icon"``
    """
    total = 0
    valid_cnt = 0
    hit_cnt = 0
    raw_hit_cnt = 0
    platform_buckets: dict[str, list[int]] = {}
    type_buckets: dict[str, list[int]] = {}
    cross_buckets: dict[str, list[int]] = {}

    for rec in records:
        total += 1
        platform = str(rec.get("platform", "unknown")).lower()
        data_type = str(rec.get("data_type", "unknown")).lower()

        parsed = parse_model_output(
            rec["prediction"],
            target_mode=target_mode,
            reasoning_mode=reasoning_mode,
        )
        is_valid = parsed.valid_format and parsed.point is not None
        is_hit = False
        if is_valid:
            valid_cnt += 1
            if point_in_bbox(parsed.point, rec["bbox"]):  # type: ignore[arg-type]
                hit_cnt += 1
                is_hit = True

        raw_pt, _ = extract_raw_coords(rec["prediction"], target_mode=target_mode)
        if raw_pt is not None and point_in_bbox(raw_pt, rec["bbox"]):
            raw_hit_cnt += 1

        _bump_bucket(platform_buckets, platform, is_hit)
        _bump_bucket(type_buckets, data_type, is_hit)
        _bump_bucket(cross_buckets, f"{platform}/{data_type}", is_hit)

    return EvalSummary(
        total=total,
        valid_format_count=valid_cnt,
        hit_count=hit_cnt,
        raw_hit_count=raw_hit_cnt,
        by_platform=_finalize_buckets(platform_buckets),
        by_data_type=_finalize_buckets(type_buckets),
        by_platform_and_type=_finalize_buckets(cross_buckets),
    )


def sample_balanced_records(
    records: Sequence[dict[str, Any]],
    *,
    per_platform: int | None = None,
    num_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample records evenly across platforms and ``data_type`` (text/icon).

    If neither ``per_platform`` nor ``num_samples`` is provided (or <= 0), returns
    all records in their original order.
    """
    if (per_platform is None or per_platform <= 0) and (num_samples is None or num_samples <= 0):
        return list(records)

    rng = random.Random(seed)
    # Group by platform -> data_type -> shuffled list of records
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in records:
        plat = str(rec.get("platform", "unknown")).lower()
        dtype = str(rec.get("data_type", "unknown")).lower()
        grouped.setdefault(plat, {}).setdefault(dtype, []).append(rec)

    for plat_map in grouped.values():
        for bucket in plat_map.values():
            rng.shuffle(bucket)

    def _draw_from_platform(plat_map: dict[str, list[dict[str, Any]]], quota: int) -> list[dict[str, Any]]:
        # Round-robin across data_type buckets (e.g., text vs icon) for balance.
        drawn: list[dict[str, Any]] = []
        keys = sorted(plat_map.keys())
        cursors = {k: 0 for k in keys}
        while len(drawn) < quota:
            progressed = False
            for k in keys:
                if len(drawn) >= quota:
                    break
                idx = cursors[k]
                if idx < len(plat_map[k]):
                    drawn.append(plat_map[k][idx])
                    cursors[k] += 1
                    progressed = True
            if not progressed:
                break
        return drawn

    platforms = sorted(grouped.keys())
    if per_platform is not None and per_platform > 0:
        selected: list[dict[str, Any]] = []
        for plat in platforms:
            selected.extend(_draw_from_platform(grouped[plat], per_platform))
        return selected

    # When only num_samples is given, interleave platforms evenly.
    assert num_samples is not None and num_samples > 0
    per_plat_streams = {
        plat: _draw_from_platform(grouped[plat], sum(len(v) for v in grouped[plat].values()))
        for plat in platforms
    }
    selected = []
    cursors = {plat: 0 for plat in platforms}
    while len(selected) < num_samples:
        progressed = False
        for plat in platforms:
            if len(selected) >= num_samples:
                break
            idx = cursors[plat]
            if idx < len(per_plat_streams[plat]):
                selected.append(per_plat_streams[plat][idx])
                cursors[plat] += 1
                progressed = True
        if not progressed:
            break
    return selected


def format_eval_report(summary: EvalSummary) -> str:
    """Format a readable multi-platform x data_type 2D cross-accuracy table."""
    lines = [
        f"Eval Summary ({summary.total} samples): "
        f"format_rate={summary.format_rate:.2%}, accuracy={summary.accuracy:.2%} "
        f"({summary.hit_count}/{summary.total}), raw_hit_rate={summary.raw_hit_rate:.2%} "
        f"({summary.raw_hit_count}/{summary.total})",
        "",
        "| Platform | Text | Icon | Overall |",
        "| :--- | :---: | :---: | :---: |",
    ]

    def _fmt_cell(stats: dict[str, float] | None) -> str:
        if not stats or stats["count"] == 0:
            return "-"
        return f"{stats['accuracy']:.2%} ({int(stats['hits'])}/{int(stats['count'])})"

    for plat, plat_stats in summary.by_platform.items():
        text_cell = _fmt_cell(summary.by_platform_and_type.get(f"{plat}/text"))
        icon_cell = _fmt_cell(summary.by_platform_and_type.get(f"{plat}/icon"))
        overall_cell = _fmt_cell(plat_stats)
        lines.append(f"| {plat} | {text_cell} | {icon_cell} | {overall_cell} |")

    all_text = _fmt_cell(summary.by_data_type.get("text"))
    all_icon = _fmt_cell(summary.by_data_type.get("icon"))
    all_overall = f"{summary.accuracy:.2%} ({summary.hit_count}/{summary.total})"
    lines.append(f"| **all** | {all_text} | {all_icon} | **{all_overall}** |")
    return "\n".join(lines)


def evaluate_jsonl(
    path: Path,
    target_mode: TargetMode = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> EvalSummary:
    with path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return evaluate_predictions(records, target_mode=target_mode, reasoning_mode=reasoning_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved GUI prediction JSONL offline.")
    parser.add_argument("jsonl_path", type=Path, help="Path to prediction JSONL file.")
    parser.add_argument("--target-mode", choices=["point", "bbox", "auto"], default="auto")
    parser.add_argument("--reasoning-mode", choices=["fast", "cot"], default="fast")
    args = parser.parse_args()

    summary = evaluate_jsonl(
        args.jsonl_path,
        target_mode=args.target_mode,
        reasoning_mode=args.reasoning_mode,
    )
    print(format_eval_report(summary))


if __name__ == "__main__":
    main()
