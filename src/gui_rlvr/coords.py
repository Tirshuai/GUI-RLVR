"""Coordinate transforms, Qwen-VL smart_resize alignment, and geometry helpers."""

from __future__ import annotations

import math
from typing import Sequence

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 16384 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_RATIO = 200


def round_by_factor(number: float, factor: int) -> int:
    """Return the integer closest to ``number`` that is divisible by ``factor``."""
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    """Return the smallest integer >= ``number`` divisible by ``factor``."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    """Return the largest integer <= ``number`` divisible by ``factor``."""
    return math.floor(number / factor) * factor

"""此函数求目标的Height，Width。
Qwen模型的要求：
1.长宽必须是28的倍数 —— 需要缩放的目标必须是 k * IMAGE_FACTOR
2.总像素数有上下限
3.长宽比必须小于200 太奇怪的图片不处理
"""
def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Compute target (height, width) matching Qwen-VL's dynamic resolution rules.

    Ensures both dimensions are divisible by ``factor`` (default 28), total
    pixels remain within [``min_pixels``, ``max_pixels``], and aspect ratio
    stays below ``MAX_RATIO``.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width}).")
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"Absolute aspect ratio must be <= {MAX_RATIO}, got {max(height, width) / min(height, width):.2f}."
        )

    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)

    return h_bar, w_bar


def scale_point(
    point: Sequence[float],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    round_output: bool = True,
) -> tuple[float, float]:
    """Map (x, y) from ``src_size`` (width, height) to ``dst_size`` (width, height)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"Sizes must be positive, got src={src_size}, dst={dst_size}.")

    x = float(point[0]) * (dst_w / src_w)
    y = float(point[1]) * (dst_h / src_h)
    x = max(0.0, min(float(dst_w), x))
    y = max(0.0, min(float(dst_h), y))
    if round_output:
        return float(round(x)), float(round(y))
    return x, y


def scale_bbox(
    bbox: Sequence[float],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    round_output: bool = True,
) -> tuple[float, float, float, float]:
    """Map [x1, y1, x2, y2] from ``src_size`` (width, height) to ``dst_size`` (width, height)."""
    x1, y1 = scale_point((bbox[0], bbox[1]), src_size, dst_size, round_output=round_output)
    x2, y2 = scale_point((bbox[2], bbox[3]), src_size, dst_size, round_output=round_output)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

#归一化坐标与绝对坐标的互换
def norm_to_abs_bbox(
    bbox: Sequence[float],
    image_size: tuple[int, int],
    scale: float = 1.0,
    round_output: bool = True,
) -> tuple[float, float, float, float]:
    """Convert normalized [x1, y1, x2, y2] (in [0, scale]) to absolute pixels on (width, height)."""
    w, h = image_size
    x1 = (float(bbox[0]) / scale) * w
    y1 = (float(bbox[1]) / scale) * h
    x2 = (float(bbox[2]) / scale) * w
    y2 = (float(bbox[3]) / scale) * h
    if round_output:
        return float(round(x1)), float(round(y1)), float(round(x2)), float(round(y2))
    return x1, y1, x2, y2


def abs_to_norm_point(
    point: Sequence[float],
    image_size: tuple[int, int],
    scale: float = 1000.0,
    round_output: bool = True,
) -> tuple[float, float]:
    """Convert absolute (x, y) on (width, height) to normalized coordinates in [0, scale]."""
    w, h = image_size
    x = max(0.0, min(scale, (float(point[0]) / w) * scale))
    y = max(0.0, min(scale, (float(point[1]) / h) * scale))
    if round_output:
        return float(round(x)), float(round(y))
    return x, y

#点是否在框里面的判断
def point_in_bbox(point: Sequence[float], bbox: Sequence[float]) -> bool:
    """Return True if (x, y) lies inside or on the boundary of [x1, y1, x2, y2]."""
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return x1 <= x <= x2 and y1 <= y <= y2

#面积计算小函数
def bbox_area(bbox: Sequence[float]) -> float:
    """Return area of [x1, y1, x2, y2], clamped at zero for degenerate boxes."""
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))

#计算交并比
def bbox_iou(bbox_a: Sequence[float], bbox_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    
    ix1 = max(float(bbox_a[0]), float(bbox_b[0]))
    iy1 = max(float(bbox_a[1]), float(bbox_b[1])) 
    ix2 = min(float(bbox_a[2]), float(bbox_b[2]))
    iy2 = min(float(bbox_a[3]), float(bbox_b[3]))

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    union = bbox_area(bbox_a) + bbox_area(bbox_b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def normalized_center_distance(
    point: Sequence[float],
    bbox: Sequence[float],
    image_size: tuple[int, int],
) -> float:
    """Euclidean distance between ``point`` and ``bbox`` center, normalized by image diagonal."""
    w, h = image_size
    diag = math.hypot(w, h)
    if diag <= 0.0:
        raise ValueError(f"Image size must be positive, got {image_size}.")

    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
    return math.hypot(float(point[0]) - cx, float(point[1]) - cy) / diag
