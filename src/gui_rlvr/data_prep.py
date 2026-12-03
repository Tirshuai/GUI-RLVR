"""Dataset conversion (ms-swift SFT JSONL / EasyR1 RL Parquet) and visual overlay debugger."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
from PIL import Image, ImageDraw

from gui_rlvr.coords import (
    IMAGE_FACTOR,
    MIN_PIXELS,
    norm_to_abs_bbox,
    scale_bbox,
    smart_resize,
)
from gui_rlvr.rewards import ReasoningMode

# Cap GUI screenshots around ~1.0MP (1280 * 28 * 28) by default for fast 3B training.
DEFAULT_GUI_MAX_PIXELS = 1280 * IMAGE_FACTOR * IMAGE_FACTOR

TargetFormat = Literal["point", "bbox"]

_SYSTEM_PROMPTS: dict[tuple[TargetFormat, ReasoningMode], str] = {
    ("point", "fast"): (
        "You are a GUI grounding assistant. Given a screenshot and a user instruction, "
        "directly output the click coordinate on the resized image inside "
        "<answer>click(point=[x, y])</answer> without extra reasoning."
    ),
    ("point", "cot"): (
        "You are a GUI grounding assistant. Given a screenshot and a user instruction, "
        "briefly reason about the target UI element inside <think>...</think>, then output "
        "the click coordinate on the resized image inside <answer>click(point=[x, y])</answer>."
    ),
    ("bbox", "fast"): (
        "You are a GUI grounding assistant. Given a screenshot and a user instruction, "
        "directly output the bounding box on the resized image inside "
        "<answer>bbox=[x1, y1, x2, y2]</answer> without extra reasoning."
    ),
    ("bbox", "cot"): (
        "You are a GUI grounding assistant. Given a screenshot and a user instruction, "
        "briefly reason about the target UI element inside <think>...</think>, then output "
        "the bounding box on the resized image inside <answer>bbox=[x1, y1, x2, y2]</answer>."
    ),
}

# Backward-compatible default alias (Fast Point Grounding).
SYSTEM_PROMPT = _SYSTEM_PROMPTS[("point", "fast")]


def get_system_prompt(
    target_mode: TargetFormat = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> str:
    """Return the system prompt aligned with ``target_mode`` and ``reasoning_mode``."""
    key = (target_mode, reasoning_mode)
    if key not in _SYSTEM_PROMPTS:
        raise ValueError(f"Unsupported prompt mode: target_mode={target_mode}, reasoning_mode={reasoning_mode}")
    return _SYSTEM_PROMPTS[key]


def _coarse_region_label(cx: float, cy: float, width: int, height: int) -> str:
    """Describe coarse screen region (e.g. 'top-right') without leaking exact target pixels."""
    rx = cx / max(width, 1)
    ry = cy / max(height, 1)
    v_pos = "top" if ry < 1 / 3 else ("middle" if ry < 2 / 3 else "bottom")
    h_pos = "left" if rx < 1 / 3 else ("center" if rx < 2 / 3 else "right")
    return "center" if (v_pos == "middle" and h_pos == "center") else f"{v_pos}-{h_pos}"


@dataclass(frozen=True)
class RawGuiSample:
    """Normalized representation of a single GUI grounding sample."""

    sample_id: str
    image_path: Path
    instruction: str
    bbox: tuple[float, float, float, float]  # [x1, y1, x2, y2]
    coord_scale: float | None = None  # None means absolute pixels; 1.0 or 1000.0 means normalized
    thought: str | None = None

# 对需要图片映射以满足要求的sample的计算，得到映射后的尺寸与框位置
def resolve_resized_bbox(
    sample: RawGuiSample,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
) -> tuple[tuple[int, int], tuple[int, int], tuple[float, float, float, float]]:
    """Compute original size, Qwen-VL smart_resize size, and mapped [x1, y1, x2, y2] bbox."""
    with Image.open(sample.image_path) as img:
        orig_w, orig_h = img.size

    if sample.coord_scale is not None:
        abs_bbox = norm_to_abs_bbox(
            sample.bbox,
            (orig_w, orig_h),
            scale=sample.coord_scale,
            round_output=False,
        )
    else:
        abs_bbox = sample.bbox

    resized_h, resized_w = smart_resize(
        height=orig_h,
        width=orig_w,
        factor=IMAGE_FACTOR,
        min_pixels=MIN_PIXELS,
        max_pixels=max_pixels,
    )
    mapped_bbox = scale_bbox(abs_bbox, (orig_w, orig_h), (resized_w, resized_h), round_output=True)
    return (orig_w, orig_h), (resized_w, resized_h), mapped_bbox

#创造一个监督微调的数据：监督微调的目标是学会根据指令回答问题（还是语言能力的模仿），适应问答模板。需要做成合适的问答模板，得到一个message
def build_sft_record(
    sample: RawGuiSample,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
    target_mode: TargetFormat = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> dict[str, Any]:
    """Build one ms-swift compatible multimodal SFT record."""
    _, (resized_w, resized_h), mapped_bbox = resolve_resized_bbox(sample, max_pixels=max_pixels)
    cx = round(0.5 * (mapped_bbox[0] + mapped_bbox[2]))
    cy = round(0.5 * (mapped_bbox[1] + mapped_bbox[3]))
    system_prompt = get_system_prompt(target_mode, reasoning_mode)

    if target_mode == "point":
        answer_str = f"click(point=[{cx}, {cy}])"
    elif target_mode == "bbox":
        x1, y1, x2, y2 = (round(v) for v in mapped_bbox)
        answer_str = f"bbox=[{x1}, {y1}, {x2}, {y2}]"
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    if reasoning_mode == "fast":
        response = f"<answer>\n{answer_str}\n</answer>"
    elif reasoning_mode == "cot":
        region = _coarse_region_label(cx, cy, resized_w, resized_h)
        thought = sample.thought or (
            f"The user wants to '{sample.instruction}'. "
            f"Looking at the {region} region of the {resized_w}x{resized_h} interface, "
            f"locate the matching UI control and return its coordinates."
        )
        response = f"<think>\n{thought}\n</think>\n<answer>\n{answer_str}\n</answer>"
    else:
        raise ValueError(f"Unsupported reasoning_mode: {reasoning_mode}")

    return {
        "id": sample.sample_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<image>\nLocate and click: {sample.instruction}"},
            {"role": "assistant", "content": response},
        ],
        "images": [str(sample.image_path)],
        "meta": {
            "resized_size": [resized_w, resized_h],
            "bbox": list(mapped_bbox),
            "target_mode": target_mode,
            "reasoning_mode": reasoning_mode,
        },
    }

#创造一条RL的数据，需要给出Verifiable的结果而不仅仅学说话。
def build_rl_record(
    sample: RawGuiSample,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
    target_mode: TargetFormat = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> dict[str, Any]:
    """Build one EasyR1 / verl compatible RLVR prompt record."""
    _, (resized_w, resized_h), mapped_bbox = resolve_resized_bbox(sample, max_pixels=max_pixels)
    system_prompt = get_system_prompt(target_mode, reasoning_mode)
    return {
        "id": sample.sample_id,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<image>\nLocate and click: {sample.instruction}"},
        ],
        "images": [str(sample.image_path)],
        "ground_truth": {
            "bbox": list(mapped_bbox),
            "image_size": [resized_w, resized_h],
            "target_mode": target_mode,
            "reasoning_mode": reasoning_mode,
        },
    }


def to_swift_rl_record(rl_record: dict[str, Any]) -> dict[str, Any]:
    """Convert an EasyR1 RL record into ms-swift GRPO JSONL format (messages + solution)."""
    return {
        "id": rl_record["id"],
        "messages": rl_record["prompt"],
        "images": rl_record["images"],
        "solution": json.dumps(rl_record["ground_truth"], ensure_ascii=False),
    }

#绘制便于查看的图片，把参考答案框，预测框，预测中心点画出来。
def render_debug_overlay(
    image_path: Path,
    gt_bbox: Sequence[float],
    out_path: Path,
    pred_point: Sequence[float] | None = None,
    pred_bbox: Sequence[float] | None = None,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
) -> Path:
    """Resize screenshot via smart_resize and draw GT bbox (green) + predictions (red/blue)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        resized_h, resized_w = smart_resize(
            height=orig_h,
            width=orig_w,
            factor=IMAGE_FACTOR,
            min_pixels=MIN_PIXELS,
            max_pixels=max_pixels,
        )
        canvas = rgb.resize((resized_w, resized_h), Image.Resampling.BICUBIC)

    draw = ImageDraw.Draw(canvas)
    draw.rectangle(list(gt_bbox), outline=(0, 200, 70), width=3)

    if pred_bbox is not None:
        draw.rectangle(list(pred_bbox), outline=(40, 120, 255), width=2)

    if pred_point is not None:
        px, py = float(pred_point[0]), float(pred_point[1])
        r = 7
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(240, 40, 40), width=3)
        draw.line([px - 12, py, px + 12, py], fill=(240, 40, 40), width=2)
        draw.line([px, py - 12, px, py + 12], fill=(240, 40, 40), width=2)

    canvas.save(out_path)
    return out_path

#冒烟测试，生成了三个debug用的GUI，并绘制图片。
def create_synthetic_samples(out_dir: Path) -> list[RawGuiSample]:
    """Create 3 synthetic UI screenshots locally to smoke-test alignment without downloads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sample_01", 1920, 1080, "Click the Save button in the top-right toolbar", (1680, 36, 1860, 96)),
        ("sample_02", 1280, 720, "Click the Sign In button below the password field", (520, 430, 760, 490)),
        ("sample_03", 1080, 2400, "Open the Wi-Fi settings row", (80, 520, 1000, 650)),
    ]

    samples: list[RawGuiSample] = []
    for sid, w, h, instr, box in specs:
        img = Image.new("RGB", (w, h), color=(242, 245, 250))
        draw = ImageDraw.Draw(img)
        # Draw header bar & target button
        draw.rectangle([0, 0, w, 120], fill=(35, 45, 65))
        draw.rectangle(list(box), fill=(52, 120, 246), outline=(25, 80, 190), width=3)
        img_path = out_dir / f"{sid}.png"
        img.save(img_path)
        samples.append(
            RawGuiSample(
                sample_id=sid,
                image_path=img_path,
                instruction=instr,
                bbox=box,
                coord_scale=None,
            )
        )
    return samples

#数据存储：SFT数据量较小用JSONL，而RL数据较大用parquet存储（以后可以多用用，列式存储处理大数据）
def export_datasets(
    samples: Sequence[RawGuiSample],
    sft_jsonl_path: Path,
    rl_parquet_path: Path,
    vis_dir: Path | None = None,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
    target_mode: TargetFormat = "point",
    reasoning_mode: ReasoningMode = "fast",
) -> tuple[int, int, bool]:
    """Export SFT JSONL, RL JSONL (+ Parquet when pyarrow/fastparquet is installed), and overlays."""
    sft_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    rl_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    sft_rows = [
        build_sft_record(s, max_pixels=max_pixels, target_mode=target_mode, reasoning_mode=reasoning_mode)
        for s in samples
    ]
    rl_rows = [
        build_rl_record(s, max_pixels=max_pixels, target_mode=target_mode, reasoning_mode=reasoning_mode)
        for s in samples
    ]

    with sft_jsonl_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rl_jsonl_path = rl_parquet_path.with_suffix(".jsonl")
    with rl_jsonl_path.open("w", encoding="utf-8") as f:
        for row in rl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    swift_rl_jsonl_path = rl_parquet_path.with_name(f"{rl_parquet_path.stem}_swift.jsonl")
    with swift_rl_jsonl_path.open("w", encoding="utf-8") as f:
        for row in rl_rows:
            f.write(json.dumps(to_swift_rl_record(row), ensure_ascii=False) + "\n")

    wrote_parquet = False
    try:
        pd.DataFrame(rl_rows).to_parquet(rl_parquet_path, index=False)
        wrote_parquet = True
    except ImportError:
        pass
    
    #可视化
    if vis_dir is not None:
        for s, rl_row in zip(samples, rl_rows, strict=True):
            gt_bbox = rl_row["ground_truth"]["bbox"]
            cx = 0.5 * (gt_bbox[0] + gt_bbox[2])
            cy = 0.5 * (gt_bbox[1] + gt_bbox[3])
            render_debug_overlay(
                image_path=s.image_path,
                gt_bbox=gt_bbox,
                pred_point=(cx, cy),
                out_path=vis_dir / f"{s.sample_id}_overlay.png",
                max_pixels=max_pixels,
            )

    return len(sft_rows), len(rl_rows), wrote_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GUI grounding datasets & debug overlays.")
    parser.add_argument("--create-sample", action="store_true", help="Generate synthetic local smoke samples.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--vis-out", type=Path, default=Path("debug_vis"))
    parser.add_argument("--target-mode", choices=["point", "bbox"], default="point")
    parser.add_argument("--reasoning-mode", choices=["fast", "cot"], default="fast")
    args = parser.parse_args()

    if args.create_sample:
        samples = create_synthetic_samples(args.data_dir / "images")
        n_sft, n_rl, wrote_parquet = export_datasets(
            samples,
            sft_jsonl_path=args.data_dir / "sft_smoke.jsonl",
            rl_parquet_path=args.data_dir / "rl_smoke.parquet",
            vis_dir=args.vis_out,
            target_mode=args.target_mode,
            reasoning_mode=args.reasoning_mode,
        )
        fmt = "Parquet+JSONL" if wrote_parquet else "JSONL (install pyarrow for Parquet)"
        print(f"Exported {n_sft} SFT rows, {n_rl} RL rows ({fmt}), and overlays in {args.vis_out}")


if __name__ == "__main__":
    main()
