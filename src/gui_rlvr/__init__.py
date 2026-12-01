"""GUI-RLVR: GUI Grounding Post-Training toolkit."""

from gui_rlvr.coords import (
    IMAGE_FACTOR,
    MAX_PIXELS,
    MIN_PIXELS,
    bbox_area,
    bbox_iou,
    normalized_center_distance,
    point_in_bbox,
    scale_bbox,
    scale_point,
    smart_resize,
)
from gui_rlvr.rewards import (
    ParsedAction,
    RewardBreakdown,
    RewardMode,
    TargetMode,
    compute_score,
    compute_scores,
    format_reward,
    parse_model_output,
)

__all__ = [
    "IMAGE_FACTOR",
    "MAX_PIXELS",
    "MIN_PIXELS",
    "ParsedAction",
    "RewardBreakdown",
    "RewardMode",
    "TargetMode",
    "bbox_area",
    "bbox_iou",
    "compute_score",
    "compute_scores",
    "format_reward",
    "normalized_center_distance",
    "parse_model_output",
    "point_in_bbox",
    "scale_bbox",
    "scale_point",
    "smart_resize",
]
