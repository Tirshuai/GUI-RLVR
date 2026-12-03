"""Verifiable reward functions (RLVR) for GUI Grounding GRPO training."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from gui_rlvr.coords import (
    bbox_area,
    bbox_iou,
    normalized_center_distance,
    point_in_bbox,
)

RewardMode = Literal["binary", "distance_shaped", "bbox_iou"]
TargetMode = Literal["point", "bbox", "auto"]
ReasoningMode = Literal["fast", "cot"]

_COT_FORMAT_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*$",
    re.DOTALL,
)
_FAST_FORMAT_RE = re.compile(
    r"^\s*<answer>(?P<answer>.*?)</answer>\s*$",
    re.DOTALL,
)
_ANSWER_EXTRACT_RE = re.compile(r"<answer>(?P<answer>.*?)</answer>", re.DOTALL)
_POINT_RE = re.compile(
    r"point\s*=\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    r"|\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    r"|\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
)
_BBOX_RE = re.compile(
    r"(?:bbox|box|start_box)\s*=\s*[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
    r"\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
    r"|\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
    r"\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


@dataclass(frozen=True)
class ParsedAction:
    """Structured parse result from a model completion."""

    valid_format: bool
    thought: str
    answer: str
    point: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed reward components for logging and Reward Hacking analysis."""

    total: float
    format_score: float
    accuracy_score: float
    parsed: ParsedAction
    area_ratio: float | None = None


def _extract_coords_from_text(
    text: str,
    target_mode: TargetMode,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None]:
    """Extract point and/or bbox from answer text according to ``target_mode``."""
    bbox: tuple[float, float, float, float] | None = None
    point: tuple[float, float] | None = None

    if target_mode == "point":
        if not _BBOX_RE.search(text):
            pt_match = _POINT_RE.search(text)
            if pt_match:
                nums = [float(g) for g in pt_match.groups() if g is not None]
                point = (nums[0], nums[1])
    elif target_mode == "bbox":
        bbox_match = _BBOX_RE.search(text)
        if bbox_match:
            nums = [float(g) for g in bbox_match.groups() if g is not None]
            x1, y1, x2, y2 = nums
            bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            point = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
    elif target_mode == "auto":
        bbox_match = _BBOX_RE.search(text)
        if bbox_match:
            nums = [float(g) for g in bbox_match.groups() if g is not None]
            x1, y1, x2, y2 = nums
            bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            point = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
        else:
            pt_match = _POINT_RE.search(text)
            if pt_match:
                nums = [float(g) for g in pt_match.groups() if g is not None]
                point = (nums[0], nums[1])
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    return point, bbox


def extract_raw_coords(
    completion: str,
    target_mode: TargetMode = "point",
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None]:
    """Best-effort coordinate extraction (ignoring strict tag checks) for diagnostic eval."""
    ans_match = _ANSWER_EXTRACT_RE.search(completion)
    snippet = ans_match.group("answer").strip() if ans_match else completion
    return _extract_coords_from_text(snippet, target_mode=target_mode)


def parse_model_output(
    completion: str,
    target_mode: TargetMode = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> ParsedAction:
    """Parse completion under strict ``fast`` (<answer> only) or ``cot`` (<think>+<answer>) format."""
    if reasoning_mode == "fast":
        match = _FAST_FORMAT_RE.match(completion)
        if not match:
            return ParsedAction(valid_format=False, thought="", answer="")
        thought = ""
        answer = match.group("answer").strip()
    elif reasoning_mode == "cot":
        match = _COT_FORMAT_RE.match(completion)
        if not match:
            return ParsedAction(valid_format=False, thought="", answer="")
        thought = match.group("think").strip()
        answer = match.group("answer").strip()
    else:
        raise ValueError(f"Unsupported reasoning_mode: {reasoning_mode}")

    # Reject nested or duplicated XML-like tags inside blocks.
    if any(tag in thought or tag in answer for tag in ("<think>", "</think>", "<answer>", "</answer>")):
        return ParsedAction(valid_format=False, thought=thought, answer=answer)

    point, bbox = _extract_coords_from_text(answer, target_mode=target_mode)
    return ParsedAction(
        valid_format=True,
        thought=thought,
        answer=answer,
        point=point,
        bbox=bbox,
    )


def format_reward(
    parsed: ParsedAction,
    min_thought_chars: int = 8,
    reasoning_mode: ReasoningMode = "fast",
) -> float:
    """Return 1.0 when structure matches ``reasoning_mode`` and coordinates are parsed."""
    if not parsed.valid_format:
        return 0.0
    if reasoning_mode == "cot" and len(parsed.thought) < min_thought_chars:
        return 0.0
    if parsed.point is None and parsed.bbox is None:
        return 0.0
    return 1.0


def compute_score(
    predict_str: str,
    ground_truth: dict[str, Any],
    *,
    reward_mode: RewardMode = "binary",
    target_mode: TargetMode | None = None,
    reasoning_mode: ReasoningMode | None = None,
    format_weight: float = 0.2,
    accuracy_weight: float = 0.8,
    distance_decay: float = 8.0,
    max_area_ratio: float = 4.0,
    min_thought_chars: int = 8,
) -> RewardBreakdown:
    """Compute verifiable GUI grounding reward for a single rollout.

    Args:
        predict_str: Raw model completion text.
        ground_truth: Dict containing ``bbox`` ([x1, y1, x2, y2]) and optionally
            ``image_size`` ([width, height], required for ``distance_shaped``).
        reward_mode: ``"binary"``, ``"distance_shaped"``, or ``"bbox_iou"``.
        target_mode: ``"point"``, ``"bbox"``, or ``"auto"``.
        reasoning_mode: ``"fast"`` (<answer> only) or ``"cot"`` (<think>+<answer>).
    """
    resolved_target: TargetMode = (
        target_mode
        or ground_truth.get("target_mode")
        or ("bbox" if reward_mode == "bbox_iou" else "point")
    )
    if reward_mode == "bbox_iou" and resolved_target == "point":
        raise ValueError(
            "Configuration mismatch: reward_mode='bbox_iou' requires target_mode='bbox' (or 'auto'), "
            "got target_mode='point'."
        )

    resolved_reasoning: ReasoningMode = reasoning_mode or ground_truth.get("reasoning_mode", "fast")

    parsed = parse_model_output(
        predict_str,
        target_mode=resolved_target,
        reasoning_mode=resolved_reasoning,
    )
    fmt = format_reward(
        parsed,
        min_thought_chars=min_thought_chars,
        reasoning_mode=resolved_reasoning,
    )
    gt_bbox: Sequence[float] = ground_truth["bbox"]

    acc = 0.0
    area_ratio: float | None = None

    if reward_mode == "binary":
        if parsed.point is not None and point_in_bbox(parsed.point, gt_bbox):
            acc = 1.0
    elif reward_mode == "distance_shaped":
        if parsed.point is not None:
            if point_in_bbox(parsed.point, gt_bbox):
                acc = 1.0
            else:
                image_size = tuple(ground_truth["image_size"])
                dist = normalized_center_distance(parsed.point, gt_bbox, image_size)
                # Smooth positive signal capped below 0.5 so an actual hit is always strictly better.
                acc = 0.5 * math.exp(-distance_decay * dist)
    elif reward_mode == "bbox_iou":
        if parsed.bbox is not None:
            gt_area = bbox_area(gt_bbox)
            pred_area = bbox_area(parsed.bbox)
            area_ratio = pred_area / max(gt_area, 1.0)
            if area_ratio <= max_area_ratio:
                acc = bbox_iou(parsed.bbox, gt_bbox)
            else:
                # Guard against reward hacking via predicting huge boxes that cover half the screen.
                acc = 0.0
    else:
        raise ValueError(f"Unsupported reward_mode: {reward_mode}")

    total = format_weight * fmt + accuracy_weight * acc
    return RewardBreakdown(
        total=total,
        format_score=fmt,
        accuracy_score=acc,
        parsed=parsed,
        area_ratio=area_ratio,
    )


def compute_scores(
    predicts: Sequence[str],
    ground_truths: Sequence[dict[str, Any]],
    **kwargs: Any,
) -> list[float]:
    """Batch interface compatible with verl / EasyR1 custom reward hooks."""
    return [
        compute_score(pred, gt, **kwargs).total
        for pred, gt in zip(predicts, ground_truths, strict=True)
    ]
