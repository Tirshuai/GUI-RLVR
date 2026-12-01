"""Unit tests for coordinate alignment, RLVR rewards, data prep, and eval harness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gui_rlvr.coords import (
    IMAGE_FACTOR,
    bbox_iou,
    norm_to_abs_bbox,
    point_in_bbox,
    scale_bbox,
    smart_resize,
)
from gui_rlvr.data_prep import (
    DEFAULT_GUI_MAX_PIXELS,
    build_rl_record,
    build_sft_record,
    create_synthetic_samples,
    export_datasets,
    render_debug_overlay,
)
from gui_rlvr.eval_screenspot import evaluate_predictions
from gui_rlvr.rewards import compute_score, compute_scores, parse_model_output


class TestCoords(unittest.TestCase):
    def test_smart_resize_divisible_by_28_and_within_max_pixels(self) -> None:
        h, w = smart_resize(1080, 1920, max_pixels=DEFAULT_GUI_MAX_PIXELS)
        self.assertEqual(h % IMAGE_FACTOR, 0)
        self.assertEqual(w % IMAGE_FACTOR, 0)
        self.assertLessEqual(h * w, DEFAULT_GUI_MAX_PIXELS)

    def test_smart_resize_upscales_tiny_image(self) -> None:
        min_px = 4 * 28 * 28
        h, w = smart_resize(20, 20, min_pixels=min_px)
        self.assertEqual(h % IMAGE_FACTOR, 0)
        self.assertEqual(w % IMAGE_FACTOR, 0)
        self.assertGreaterEqual(h * w, min_px)

    def test_scale_bbox_preserves_relative_position(self) -> None:
        orig_size = (1920, 1080)
        dst_size = (1344, 756)
        orig_box = (960, 540, 1920, 1080)
        scaled = scale_bbox(orig_box, orig_size, dst_size, round_output=True)
        self.assertEqual(scaled, (672.0, 378.0, 1344.0, 756.0))

    def test_norm_to_abs_and_iou(self) -> None:
        abs_box = norm_to_abs_bbox((0.25, 0.5, 0.75, 1.0), (1000, 800), scale=1.0)
        self.assertEqual(abs_box, (250.0, 400.0, 750.0, 800.0))
        self.assertAlmostEqual(bbox_iou(abs_box, abs_box), 1.0)
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertTrue(point_in_bbox((500, 600), abs_box))
        self.assertFalse(point_in_bbox((100, 600), abs_box))


class TestRewards(unittest.TestCase):
    def test_parse_valid_and_reject_duplicate_tags(self) -> None:
        good = "<think>The Save icon is at the top right corner.</think><answer>click(point=[120, 45])</answer>"
        parsed = parse_model_output(good)
        self.assertTrue(parsed.valid_format)
        self.assertEqual(parsed.point, (120.0, 45.0))

        spam = "<think>ok</think><answer>click(point=[1,2])</answer><answer>hack</answer>"
        self.assertFalse(parse_model_output(spam).valid_format)

    def test_target_mode_isolation_and_mismatch_guard(self) -> None:
        point_out = "<think>Clicking the button center.</think><answer>click(point=[120, 120])</answer>"
        bbox_out = "<think>Locating the button box.</think><answer>bbox=[100, 100, 150, 150]</answer>"

        # Strict point mode rejects bbox outputs; strict bbox mode rejects point outputs.
        self.assertIsNone(parse_model_output(bbox_out, target_mode="point").point)
        self.assertIsNone(parse_model_output(point_out, target_mode="bbox").bbox)

        # Auto mode accepts both (for Zero-RL compatibility).
        self.assertEqual(parse_model_output(bbox_out, target_mode="auto").point, (125.0, 125.0))
        self.assertEqual(parse_model_output(point_out, target_mode="auto").point, (120.0, 120.0))

        # Running bbox_iou against point-mode ground truth must fail fast.
        point_gt = {"bbox": [100, 100, 150, 150], "image_size": [500, 500], "target_mode": "point"}
        with self.assertRaises(ValueError):
            compute_score(point_out, point_gt, reward_mode="bbox_iou")

    def test_binary_and_distance_shaped_rewards(self) -> None:
        gt = {"bbox": [100, 100, 200, 200], "image_size": [1000, 1000]}
        hit_out = "<think>Button is clearly centered inside the form.</think><answer>click(point=[150, 150])</answer>"
        near_out = "<think>Button is slightly below the header bar.</think><answer>click(point=[220, 150])</answer>"
        far_out = "<think>Button is near the bottom left corner.</think><answer>click(point=[900, 900])</answer>"

        hit_res = compute_score(hit_out, gt, reward_mode="binary")
        self.assertAlmostEqual(hit_res.total, 1.0)

        near_bin = compute_score(near_out, gt, reward_mode="binary")
        self.assertAlmostEqual(near_bin.total, 0.2)

        near_shaped = compute_score(near_out, gt, reward_mode="distance_shaped")
        far_shaped = compute_score(far_out, gt, reward_mode="distance_shaped")
        self.assertGreater(near_shaped.total, far_shaped.total)
        self.assertLess(near_shaped.total, hit_res.total)

    def test_bbox_iou_anti_reward_hacking(self) -> None:
        gt = {"bbox": [100, 100, 150, 150], "image_size": [1000, 1000]}
        oversized = "<think>Covering whole screen to game IoU.</think><answer>bbox=[0, 0, 999, 999]</answer>"
        res = compute_score(oversized, gt, reward_mode="bbox_iou", max_area_ratio=4.0)
        self.assertEqual(res.accuracy_score, 0.0)
        self.assertGreater(res.area_ratio or 0.0, 4.0)

    def test_batch_compute_scores(self) -> None:
        preds = [
            "<think>Top left menu button.</think><answer>click(point=[50, 50])</answer>",
            "invalid output",
        ]
        gts = [
            {"bbox": [10, 10, 80, 80], "image_size": [500, 500]},
            {"bbox": [10, 10, 80, 80], "image_size": [500, 500]},
        ]
        scores = compute_scores(preds, gts, reward_mode="binary")
        self.assertEqual(scores, [1.0, 0.0])


class TestDataPrepAndEval(unittest.TestCase):
    def test_synthetic_pipeline_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            samples = create_synthetic_samples(tmp_path / "images")
            self.assertEqual(len(samples), 3)

            sft_rec = build_sft_record(samples[0])
            rl_rec = build_rl_record(samples[0])

            # Ensure SFT assistant response achieves 1.0 reward against RL ground_truth.
            assistant_text = sft_rec["messages"][2]["content"]
            score = compute_score(assistant_text, rl_rec["ground_truth"], reward_mode="binary")
            self.assertAlmostEqual(score.total, 1.0)

            # Verify bbox target_mode alignment end-to-end as well.
            sft_bbox = build_sft_record(samples[0], target_mode="bbox")
            rl_bbox = build_rl_record(samples[0], target_mode="bbox")
            bbox_score = compute_score(
                sft_bbox["messages"][2]["content"],
                rl_bbox["ground_truth"],
                reward_mode="bbox_iou",
            )
            self.assertAlmostEqual(bbox_score.total, 1.0)

            vis_file = render_debug_overlay(
                samples[0].image_path,
                rl_rec["ground_truth"]["bbox"],
                tmp_path / "overlay.png",
                pred_point=score.parsed.point,
            )
            self.assertTrue(vis_file.exists())

            n_sft, n_rl, _ = export_datasets(
                samples,
                sft_jsonl_path=tmp_path / "sft.jsonl",
                rl_parquet_path=tmp_path / "rl.parquet",
                vis_dir=tmp_path / "vis",
            )
            self.assertEqual((n_sft, n_rl), (3, 3))
            self.assertTrue((tmp_path / "sft.jsonl").exists())
            self.assertTrue((tmp_path / "rl.jsonl").exists())

    def test_eval_screenspot_summary(self) -> None:
        records = [
            {
                "platform": "desktop",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click desktop icon.</think><answer>click(point=[30, 30])</answer>",
            },
            {
                "platform": "web",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click web icon.</think><answer>click(point=[200, 200])</answer>",
            },
        ]
        summary = evaluate_predictions(records)
        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.hit_count, 1)
        self.assertAlmostEqual(summary.accuracy, 0.5)
        self.assertAlmostEqual(summary.format_rate, 1.0)
        self.assertAlmostEqual(summary.by_platform["desktop"]["accuracy"], 1.0)
        self.assertAlmostEqual(summary.by_platform["web"]["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
