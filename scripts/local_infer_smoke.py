"""4-bit local inference & evaluation for Qwen2.5-VL-3B on RTX 5060 (8GB VRAM)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from gui_rlvr.coords import MIN_PIXELS, point_in_bbox
from gui_rlvr.data_prep import DEFAULT_GUI_MAX_PIXELS, get_system_prompt, render_debug_overlay
from gui_rlvr.eval_screenspot import (
    evaluate_predictions,
    format_eval_report,
    sample_balanced_records,
)
from gui_rlvr.rewards import extract_raw_coords, parse_model_output


def _resolve_adapter_dir(adapter_path: Path) -> Path:
    """Accept either a direct LoRA adapter dir or a ms-swift run dir containing checkpoints."""
    if (adapter_path / "adapter_config.json").exists():
        return adapter_path
    candidates = [p.parent for p in adapter_path.rglob("adapter_config.json")]
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found under {adapter_path}")
    # Prefer highest checkpoint-<step> if present, else newest mtime.
    def _sort_key(p: Path) -> tuple[int, float]:
        step = int(p.name.split("-")[-1]) if p.name.startswith("checkpoint-") and p.name.split("-")[-1].isdigit() else -1
        return (step, p.stat().st_mtime)

    resolved = max(candidates, key=_sort_key)
    print(f"Resolved LoRA checkpoint: {resolved}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-bit Qwen2.5-VL-3B local eval & logging.")
    parser.add_argument("--model-path", required=True, help="Local model directory or HF repo ID.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional LoRA adapter or ms-swift output dir.")
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/processed/screenspot_v2_eval.jsonl"))
    parser.add_argument("--num-samples", type=int, default=30, help="Total balanced samples (0 = run all).")
    parser.add_argument("--per-platform", type=int, default=0, help="If >0, draw N balanced samples per platform.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_GUI_MAX_PIXELS)
    parser.add_argument("--target-mode", choices=["point", "bbox", "auto"], default="auto")
    parser.add_argument("--reasoning-mode", choices=["fast", "cot"], default="fast")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0 = auto (64 for fast, 256 for cot).")
    parser.add_argument("--save-jsonl", type=Path, default=Path("outputs/local_eval_preds.jsonl"))
    parser.add_argument("--vis-out", type=Path, default=Path("debug_vis/local_infer"))
    parser.add_argument("--vis-limit", type=int, default=15, help="Max normal overlays to save (errors always saved).")
    parser.add_argument("--no-4bit", action="store_true", help="Load full bfloat16 weights (recommended on 24GB/48GB cloud GPUs).")
    parser.add_argument("--print-full-raw", action="store_true", help="Print full raw model text to stdout.")
    args = parser.parse_args()

    load_kwargs: dict = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if args.no_4bit:
        print(f"Loading bfloat16 model from {args.model_path} ...")
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        print(f"Loading 4-bit model from {args.model_path} ...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)
    if args.adapter_path is not None:
        from peft import PeftModel

        resolved_adapter = _resolve_adapter_dir(args.adapter_path)
        print(f"Attaching LoRA adapter from {resolved_adapter} ...")
        model = PeftModel.from_pretrained(model, str(resolved_adapter))
    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=MIN_PIXELS,
        max_pixels=args.max_pixels,
    )

    with args.eval_jsonl.open("r", encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f if line.strip()]

    records = sample_balanced_records(
        all_records,
        per_platform=args.per_platform if args.per_platform > 0 else None,
        num_samples=args.num_samples if args.num_samples > 0 else None,
        seed=args.seed,
    )
    print(
        f"Evaluating {len(records)} / {len(all_records)} samples "
        f"(target_mode={args.target_mode}, reasoning_mode={args.reasoning_mode}) ..."
    )

    prompt_mode = "bbox" if args.target_mode == "bbox" else "point"
    system_prompt = get_system_prompt(prompt_mode, reasoning_mode=args.reasoning_mode)  # type: ignore[arg-type]
    max_new_tokens = args.max_new_tokens if args.max_new_tokens > 0 else (64 if args.reasoning_mode == "fast" else 256)

    args.save_jsonl.parent.mkdir(parents=True, exist_ok=True)
    evaluated_records: list[dict] = []
    vis_saved = 0

    with args.save_jsonl.open("w", encoding="utf-8") as log_f:
        for idx, rec in enumerate(records):
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": rec["image_path"],
                            "min_pixels": MIN_PIXELS,
                            "max_pixels": args.max_pixels,
                        },
                        {"type": "text", "text": f"Locate and click: {rec['instruction']}"},
                    ],
                },
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
            output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

            parsed = parse_model_output(
                output_text,
                target_mode=args.target_mode,
                reasoning_mode=args.reasoning_mode,
            )
            is_hit = bool(
                parsed.valid_format
                and parsed.point is not None
                and point_in_bbox(parsed.point, rec["bbox"])
            )
            raw_pt, raw_box = extract_raw_coords(output_text, target_mode=args.target_mode)
            is_raw_hit = bool(raw_pt is not None and point_in_bbox(raw_pt, rec["bbox"]))
            status = "HIT" if is_hit else "MISS"
            plat = rec.get("platform", "unknown")
            dtype = rec.get("data_type", "unknown")
            print(
                f"[{idx + 1}/{len(records)}] {rec['id']} ({plat}/{dtype}) -> {status} "
                f"| pred={parsed.point or raw_pt} | gt={rec['bbox']}"
            )
            if args.print_full_raw:
                print(f"  raw: {output_text.strip()}")

            full_record = {
                **rec,
                "reasoning_mode": args.reasoning_mode,
                "prediction": output_text,
                "valid_format": parsed.valid_format,
                "thought": parsed.thought,
                "answer": parsed.answer,
                "parsed_point": list(parsed.point) if parsed.point is not None else None,
                "parsed_bbox": list(parsed.bbox) if parsed.bbox is not None else None,
                "raw_point": list(raw_pt) if raw_pt is not None else None,
                "hit": is_hit,
                "raw_hit": is_raw_hit,
            }
            log_f.write(json.dumps(full_record, ensure_ascii=False) + "\n")
            evaluated_records.append(full_record)

            if not is_hit:
                render_debug_overlay(
                    Path(rec["image_path"]),
                    rec["bbox"],
                    args.vis_out / "errors" / f"{rec['id']}_miss.png",
                    pred_point=parsed.point or raw_pt,
                    pred_bbox=parsed.bbox or raw_box,
                    max_pixels=args.max_pixels,
                )
            elif vis_saved < args.vis_limit:
                render_debug_overlay(
                    Path(rec["image_path"]),
                    rec["bbox"],
                    args.vis_out / f"{rec['id']}_pred.png",
                    pred_point=parsed.point,
                    pred_bbox=parsed.bbox,
                    max_pixels=args.max_pixels,
                )
                vis_saved += 1

    summary = evaluate_predictions(
        evaluated_records,
        target_mode=args.target_mode,
        reasoning_mode=args.reasoning_mode,
    )
    summary_path = args.save_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + format_eval_report(summary))
    print(f"\nFull predictions saved to: {args.save_jsonl}")
    print(f"Summary JSON saved to: {summary_path}")
    print(f"Max CUDA memory allocated: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
