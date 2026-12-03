"""Adapters for real-world GUI grounding datasets (GUI-R1-3K and ScreenSpot-v2)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from gui_rlvr.data_prep import RawGuiSample


def xywh_to_xyxy(bbox: tuple[float, float, float, float] | list[float]) -> tuple[float, float, float, float]:
    """Convert [x, y, width, height] to [x1, y1, x2, y2]."""
    x, y, w, h = (float(v) for v in bbox)
    return (x, y, x + w, y + h)


def parse_bbox_field(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    """Parse a bbox list/array/string into a 4-float tuple, or None if invalid."""
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, str):
        stripped = raw_bbox.strip()
        if not stripped:
            return None
        try:
            raw_bbox = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return None

    try:
        vals = [float(v) for v in raw_bbox]
    except TypeError:
        return None

    if len(vals) != 4:
        return None
    x1, y1, x2, y2 = vals
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _persist_image_entry(image_entry: Any, out_path: Path) -> Path:
    """Save a HuggingFace parquet image dict/bytes/PIL object to disk if not already present."""
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(image_entry, dict) and image_entry.get("bytes") is not None:
        with Image.open(io.BytesIO(image_entry["bytes"])) as img:
            img.convert("RGB").save(out_path)
        return out_path
    if isinstance(image_entry, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_entry)) as img:
            img.convert("RGB").save(out_path)
        return out_path
    if isinstance(image_entry, Image.Image):
        image_entry.convert("RGB").save(out_path)
        return out_path
    if isinstance(image_entry, (str, Path)):
        src = Path(image_entry)
        if src.exists():
            return src
    raise ValueError(f"Unsupported image entry type: {type(image_entry)!r}")


def load_guir1_records(
    parquet_or_jsonl_paths: list[Path],
    image_save_dir: Path,
    *,
    action_filter: str | None = "click",
    limit: int | None = None,
) -> list[RawGuiSample]:
    """Load samples from ``ritzzai/GUI-R1`` (GUI-R1-3K) parquet or jsonl files.

    GUI-R1 stores ``gt_bbox`` as normalized ``[xmin, ymin, xmax, ymax]`` in ``[0, 1]``
    and embeds screenshot bytes inside the ``image`` column.
    """
    frames: list[pd.DataFrame] = []
    for path in parquet_or_jsonl_paths:
        if path.suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        elif path.suffix == ".jsonl":
            frames.append(pd.read_json(path, lines=True))
        else:
            raise ValueError(f"Unsupported GUI-R1 file format: {path}")

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    samples: list[RawGuiSample] = []

    for idx, row in df.iterrows():
        if limit is not None and len(samples) >= limit:
            break

        action_type = str(row.get("action_type", "click")).strip().lower()
        if action_filter and action_type != action_filter.lower():
            continue

        bbox = parse_bbox_field(row.get("gt_bbox"))
        if bbox is None:
            continue

        instruction = str(row.get("instruction", "")).strip()
        if not instruction:
            continue

        raw_id = row.get("id", idx)
        sample_id = f"guir1_{raw_id}_{idx}"
        img_out = image_save_dir / f"{sample_id}.png"
        img_path = _persist_image_entry(row["image"], img_out)

        # Infer normalized [0, 1] vs absolute pixel coordinates defensively.
        coord_scale = 1.0 if max(bbox) <= 1.0 + 1e-6 else None
        samples.append(
            RawGuiSample(
                sample_id=sample_id,
                image_path=img_path,
                instruction=instruction,
                bbox=bbox,
                coord_scale=coord_scale,
            )
        )

    return samples


def load_screenspot_v2_records(
    json_path: Path,
    images_dir: Path,
    *,
    platform: str | None = None,
    limit: int | None = None,
) -> list[tuple[RawGuiSample, dict[str, Any]]]:
    """Load ``OS-Copilot/ScreenSpot-v2`` annotations (``bbox`` in absolute ``[x, y, w, h]``)."""
    with json_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    inferred_platform = platform
    if inferred_platform is None:
        stem = json_path.stem.lower()
        for cand in ("desktop", "web", "mobile"):
            if cand in stem:
                inferred_platform = cand
                break

    results: list[tuple[RawGuiSample, dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        if limit is not None and len(results) >= limit:
            break

        raw_box = row.get("bbox")
        if not raw_box or len(raw_box) != 4:
            continue
        xyxy = xywh_to_xyxy(raw_box)
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue

        img_name = row.get("img_filename") or row.get("image")
        if not img_name:
            continue
        img_path = images_dir / str(img_name)
        if not img_path.exists():
            raise FileNotFoundError(f"ScreenSpot image not found: {img_path}")

        instruction = str(row.get("instruction", "")).strip()
        if not instruction:
            continue

        sample_id = f"ssv2_{inferred_platform or 'gui'}_{idx:05d}"
        sample = RawGuiSample(
            sample_id=sample_id,
            image_path=img_path,
            instruction=instruction,
            bbox=xyxy,
            coord_scale=None,
        )
        meta = {
            "platform": inferred_platform or str(row.get("data_source", "unknown")).lower(),
            "data_type": str(row.get("data_type", "unknown")).lower(),
            "data_source": str(row.get("data_source", "unknown")),
        }
        results.append((sample, meta))

    return results
