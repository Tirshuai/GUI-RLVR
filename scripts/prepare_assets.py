"""Download real GUI datasets / Qwen2.5-VL-3B weights and prepare aligned splits."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

from gui_rlvr.adapters import load_guir1_records, load_screenspot_v2_records
from gui_rlvr.data_prep import (
    DEFAULT_GUI_MAX_PIXELS,
    export_datasets,
    render_debug_overlay,
    resolve_resized_bbox,
)


def _default_cache_root() -> Path:
    """Use D: runtime cache in WSL2 or local data/ on Windows."""
    wsl_root = Path("/mnt/d/Research/runtime")
    if wsl_root.exists():
        return wsl_root
    return Path("data")


def download_hf_dataset(
    repo_id: str,
    local_dir: Path,
    hf_endpoint: str | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    return local_dir


def download_model(
    model_id: str,
    local_dir: Path,
    source: str = "modelscope",
    hf_endpoint: str | None = None,
) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    if source == "modelscope":
        from modelscope import snapshot_download as ms_snapshot_download

        ms_snapshot_download(model_id=model_id, local_dir=str(local_dir))
    elif source == "hf":
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
        from huggingface_hub import snapshot_download as hf_snapshot_download

        hf_snapshot_download(repo_id=model_id, local_dir=str(local_dir))
    else:
        raise ValueError(f"Unsupported model source: {source}")
    return local_dir


def _extract_screenspot_zips(ss_dir: Path) -> None:
    """Extract nested image archives if ScreenSpot-v2 distributes zipped screenshots."""
    for zip_path in ss_dir.rglob("*.zip"):
        marker = zip_path.with_suffix(".extracted")
        if marker.exists():
            continue
        print(f"Extracting {zip_path} -> {zip_path.parent}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(zip_path.parent)
        marker.write_text("ok", encoding="utf-8")


def prepare_guir1(
    raw_dir: Path,
    out_dir: Path,
    vis_dir: Path,
    *,
    val_ratio: float = 0.05,
    limit: int | None = None,
    target_mode: str = "point",
    reasoning_mode: str = "fast",
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
) -> None:
    train_parquet = raw_dir / "train.parquet"
    parquet_files = [train_parquet] if train_parquet.exists() else sorted(raw_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found under {raw_dir}")

    samples = load_guir1_records(
        parquet_files,
        image_save_dir=out_dir / "guir1_images",
        action_filter="click",
        limit=limit,
    )
    if not samples:
        raise RuntimeError("No valid click samples loaded from GUI-R1.")

    val_size = max(1, int(len(samples) * val_ratio)) if len(samples) > 10 else 0
    train_samples = samples[val_size:]
    val_samples = samples[:val_size]

    n_tr_sft, n_tr_rl, wrote_pq = export_datasets(
        train_samples,
        sft_jsonl_path=out_dir / "guir1_sft_train.jsonl",
        rl_parquet_path=out_dir / "guir1_rl_train.parquet",
        vis_dir=vis_dir / "guir1",
        max_pixels=max_pixels,
        target_mode=target_mode,  # type: ignore[arg-type]
        reasoning_mode=reasoning_mode,  # type: ignore[arg-type]
    )
    print(f"GUI-R1 train ({reasoning_mode}): {n_tr_sft} SFT, {n_tr_rl} RL (parquet={wrote_pq})")

    if val_samples:
        n_val_sft, n_val_rl, _ = export_datasets(
            val_samples,
            sft_jsonl_path=out_dir / "guir1_sft_val.jsonl",
            rl_parquet_path=out_dir / "guir1_rl_val.parquet",
            vis_dir=None,
            max_pixels=max_pixels,
            target_mode=target_mode,  # type: ignore[arg-type]
            reasoning_mode=reasoning_mode,  # type: ignore[arg-type]
        )
        print(f"GUI-R1 val: {n_val_sft} SFT, {n_val_rl} RL")


def prepare_screenspot_v2(
    raw_dir: Path,
    out_dir: Path,
    vis_dir: Path,
    *,
    limit_per_split: int | None = None,
    vis_count: int = 10,
    max_pixels: int = DEFAULT_GUI_MAX_PIXELS,
) -> None:
    _extract_screenspot_zips(raw_dir)
    json_files = sorted(raw_dir.rglob("screenspot_*_v2.json"))
    if not json_files:
        json_files = sorted(raw_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No ScreenSpot JSON files found under {raw_dir}")

    # Locate image root directory (either screenspotv2_image or images/ or raw_dir itself).
    candidates = [p for p in raw_dir.rglob("*") if p.is_dir() and "image" in p.name.lower()]
    images_dir = candidates[0] if candidates else raw_dir

    all_records: list[dict] = []
    vis_done = 0
    for jf in json_files:
        loaded = load_screenspot_v2_records(jf, images_dir=images_dir, limit=limit_per_split)
        for sample, meta in loaded:
            _, (resized_w, resized_h), mapped_bbox = resolve_resized_bbox(sample, max_pixels=max_pixels)
            all_records.append(
                {
                    "id": sample.sample_id,
                    "image_path": str(sample.image_path),
                    "instruction": sample.instruction,
                    "bbox": list(mapped_bbox),
                    "resized_size": [resized_w, resized_h],
                    "platform": meta["platform"],
                    "data_type": meta["data_type"],
                }
            )
            if vis_done < vis_count:
                cx = 0.5 * (mapped_bbox[0] + mapped_bbox[2])
                cy = 0.5 * (mapped_bbox[1] + mapped_bbox[3])
                render_debug_overlay(
                    sample.image_path,
                    mapped_bbox,
                    vis_dir / "screenspot_v2" / f"{sample.sample_id}.png",
                    pred_point=(cx, cy),
                    max_pixels=max_pixels,
                )
                vis_done += 1

    out_jsonl = out_dir / "screenspot_v2_eval.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"ScreenSpot-v2 eval exported: {len(all_records)} rows -> {out_jsonl}")


def main() -> None:
    default_root = _default_cache_root()
    parser = argparse.ArgumentParser(description="Download and prepare real GUI-RLVR assets.")
    parser.add_argument("--download-guir1", action="store_true")
    parser.add_argument("--download-screenspot", action="store_true")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--prepare-guir1", action="store_true")
    parser.add_argument("--prepare-screenspot", action="store_true")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--model-source", choices=["modelscope", "hf"], default="modelscope")
    parser.add_argument("--hf-endpoint", default=None, help="Optional mirror e.g. https://hf-mirror.com")
    parser.add_argument("--storage-root", type=Path, default=default_root)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--vis-dir", type=Path, default=Path("debug_vis"))
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for quick debug.")
    parser.add_argument("--target-mode", choices=["point", "bbox"], default="point")
    parser.add_argument("--reasoning-mode", choices=["fast", "cot"], default="fast")
    parser.add_argument(
        "--guir1-full",
        action="store_true",
        help="Download the entire ~77.7GB GUI-R1 repo instead of just the 3K train/test parquet (~482MB).",
    )
    args = parser.parse_args()

    raw_guir1 = args.storage_root / "datasets" / "GUI-R1"
    raw_ss = args.storage_root / "datasets" / "ScreenSpot-v2"
    model_dir = args.storage_root / "models" / args.model_id.split("/")[-1]

    if args.download_guir1:
        patterns = None if args.guir1_full else ["train.parquet", "test.parquet"]
        print(f"Downloading ritzzai/GUI-R1 (patterns={patterns}) -> {raw_guir1}")
        download_hf_dataset(
            "ritzzai/GUI-R1",
            raw_guir1,
            hf_endpoint=args.hf_endpoint,
            allow_patterns=patterns,
        )

    if args.download_screenspot:
        print(f"Downloading OS-Copilot/ScreenSpot-v2 -> {raw_ss}")
        download_hf_dataset("OS-Copilot/ScreenSpot-v2", raw_ss, hf_endpoint=args.hf_endpoint)

    if args.download_model:
        print(f"Downloading {args.model_id} via {args.model_source} -> {model_dir}")
        download_model(args.model_id, model_dir, source=args.model_source, hf_endpoint=args.hf_endpoint)

    if args.prepare_guir1:
        prepare_guir1(
            raw_guir1,
            args.out_dir,
            args.vis_dir,
            limit=args.limit,
            target_mode=args.target_mode,
            reasoning_mode=args.reasoning_mode,
        )

    if args.prepare_screenspot:
        prepare_screenspot_v2(
            raw_ss,
            args.out_dir,
            args.vis_dir,
            limit_per_split=args.limit,
        )


if __name__ == "__main__":
    main()
