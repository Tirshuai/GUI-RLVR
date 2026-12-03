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
from gui_rlvr.eval_screenspot import (
    evaluate_predictions,
    format_eval_report,
    sample_balanced_records,
)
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
    def test_parse_fast_and_cot_and_reject_duplicate_tags(self) -> None:
        cot_good = "<think>The Save icon is at the top right corner.</think><answer>click(point=[120, 45])</answer>"
        parsed_cot = parse_model_output(cot_good, reasoning_mode="cot")
        self.assertTrue(parsed_cot.valid_format)
        self.assertEqual(parsed_cot.point, (120.0, 45.0))
        # Fast mode rejects extraneous <think> blocks so rollouts stay concise.
        self.assertFalse(parse_model_output(cot_good, reasoning_mode="fast").valid_format)

        fast_good = "<answer>click(point=[120, 45])</answer>"
        parsed_fast = parse_model_output(fast_good, reasoning_mode="fast")
        self.assertTrue(parsed_fast.valid_format)
        self.assertEqual(parsed_fast.point, (120.0, 45.0))
        # CoT mode rejects missing <think> blocks.
        self.assertFalse(parse_model_output(fast_good, reasoning_mode="cot").valid_format)

        spam = "<think>ok</think><answer>click(point=[1,2])</answer><answer>hack</answer>"
        self.assertFalse(parse_model_output(spam, reasoning_mode="cot").valid_format)

    def test_target_mode_isolation_and_mismatch_guard(self) -> None:
        point_out = "<answer>click(point=[120, 120])</answer>"
        bbox_out = "<answer>bbox=[100, 100, 150, 150]</answer>"

        # Strict point mode rejects bbox outputs; strict bbox mode rejects point outputs.
        self.assertIsNone(parse_model_output(bbox_out, target_mode="point", reasoning_mode="fast").point)
        self.assertIsNone(parse_model_output(point_out, target_mode="bbox", reasoning_mode="fast").bbox)

        # Auto mode accepts both (for Zero-RL compatibility).
        self.assertEqual(
            parse_model_output(bbox_out, target_mode="auto", reasoning_mode="fast").point,
            (125.0, 125.0),
        )
        self.assertEqual(
            parse_model_output(point_out, target_mode="auto", reasoning_mode="fast").point,
            (120.0, 120.0),
        )

        # Running bbox_iou against point-mode ground truth must fail fast.
        point_gt = {"bbox": [100, 100, 150, 150], "image_size": [500, 500], "target_mode": "point"}
        with self.assertRaises(ValueError):
            compute_score(point_out, point_gt, reward_mode="bbox_iou")

    def test_binary_and_distance_shaped_rewards(self) -> None:
        gt = {"bbox": [100, 100, 200, 200], "image_size": [1000, 1000], "reasoning_mode": "cot"}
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

        # Verify Fast-Thinking mode scores 1.0 without <think>.
        fast_gt = {"bbox": [100, 100, 200, 200], "image_size": [1000, 1000], "reasoning_mode": "fast"}
        fast_hit = "<answer>click(point=[150, 150])</answer>"
        self.assertAlmostEqual(compute_score(fast_hit, fast_gt, reward_mode="binary").total, 1.0)

    def test_bbox_iou_anti_reward_hacking(self) -> None:
        gt = {"bbox": [100, 100, 150, 150], "image_size": [1000, 1000]}
        oversized = "<answer>bbox=[0, 0, 999, 999]</answer>"
        res = compute_score(oversized, gt, reward_mode="bbox_iou", reasoning_mode="fast", max_area_ratio=4.0)
        self.assertEqual(res.accuracy_score, 0.0)
        self.assertGreater(res.area_ratio or 0.0, 4.0)

    def test_batch_compute_scores(self) -> None:
        preds = [
            "<answer>click(point=[50, 50])</answer>",
            "invalid output",
        ]
        gts = [
            {"bbox": [10, 10, 80, 80], "image_size": [500, 500], "reasoning_mode": "fast"},
            {"bbox": [10, 10, 80, 80], "image_size": [500, 500], "reasoning_mode": "fast"},
        ]
        scores = compute_scores(preds, gts, reward_mode="binary")
        self.assertEqual(scores, [1.0, 0.0])


class TestDataPrepAndEval(unittest.TestCase):
    def test_synthetic_pipeline_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            samples = create_synthetic_samples(tmp_path / "images")
            self.assertEqual(len(samples), 3)

            # Fast mode end-to-end check
            sft_fast = build_sft_record(samples[0], reasoning_mode="fast")
            rl_fast = build_rl_record(samples[0], reasoning_mode="fast")
            fast_score = compute_score(
                sft_fast["messages"][2]["content"],
                rl_fast["ground_truth"],
                reward_mode="binary",
            )
            self.assertAlmostEqual(fast_score.total, 1.0)
            self.assertNotIn("<think>", sft_fast["messages"][2]["content"])

            # CoT mode end-to-end check + verify thought doesn't leak exact target coordinates
            sft_cot = build_sft_record(samples[0], reasoning_mode="cot")
            rl_cot = build_rl_record(samples[0], reasoning_mode="cot")
            cot_text = sft_cot["messages"][2]["content"]
            cot_score = compute_score(cot_text, rl_cot["ground_truth"], reward_mode="binary")
            self.assertAlmostEqual(cot_score.total, 1.0)
            self.assertIn("top-right", cot_score.parsed.thought)
            cx = round(0.5 * (rl_cot["ground_truth"]["bbox"][0] + rl_cot["ground_truth"]["bbox"][2]))
            self.assertNotIn(str(cx), cot_score.parsed.thought)

            # Verify bbox target_mode alignment end-to-end as well.
            sft_bbox = build_sft_record(samples[0], target_mode="bbox", reasoning_mode="fast")
            rl_bbox = build_rl_record(samples[0], target_mode="bbox", reasoning_mode="fast")
            bbox_score = compute_score(
                sft_bbox["messages"][2]["content"],
                rl_bbox["ground_truth"],
                reward_mode="bbox_iou",
            )
            self.assertAlmostEqual(bbox_score.total, 1.0)

            vis_file = render_debug_overlay(
                samples[0].image_path,
                rl_fast["ground_truth"]["bbox"],
                tmp_path / "overlay.png",
                pred_point=fast_score.parsed.point,
            )
            self.assertTrue(vis_file.exists())

            n_sft, n_rl, _ = export_datasets(
                samples,
                sft_jsonl_path=tmp_path / "sft.jsonl",
                rl_parquet_path=tmp_path / "rl.parquet",
                vis_dir=tmp_path / "vis",
                reasoning_mode="fast",
            )
            self.assertEqual((n_sft, n_rl), (3, 3))
            self.assertTrue((tmp_path / "sft.jsonl").exists())
            self.assertTrue((tmp_path / "rl.jsonl").exists())

    def test_eval_screenspot_summary_and_balanced_sampling(self) -> None:
        records = [
            {
                "id": "d_t1",
                "platform": "desktop",
                "data_type": "text",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click desktop text.</think><answer>click(point=[30, 30])</answer>",
            },
            {
                "id": "d_i1",
                "platform": "desktop",
                "data_type": "icon",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click desktop icon.</think><answer>click(point=[200, 200])</answer>",
            },
            {
                "id": "w_t1",
                "platform": "web",
                "data_type": "text",
                "bbox": [10, 10, 50, 50],
                "prediction": "<answer>click(point=[30, 30])</answer>",  # Skipped <think> in CoT mode
            },
            {
                "id": "w_i1",
                "platform": "web",
                "data_type": "icon",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click web icon.</think><answer>click(point=[200, 200])</answer>",
            },
            {
                "id": "m_t1",
                "platform": "mobile",
                "data_type": "text",
                "bbox": [10, 10, 50, 50],
                "prediction": "<think>Click mobile text.</think><answer>click(point=[30, 30])</answer>",
            },
        ]
        summary = evaluate_predictions(records, reasoning_mode="cot")
        self.assertEqual(summary.total, 5)
        self.assertEqual(summary.valid_format_count, 4)
        self.assertEqual(summary.hit_count, 2)
        self.assertEqual(summary.raw_hit_count, 3)  # w_t1 hit spatially despite skipping <think>
        self.assertAlmostEqual(summary.accuracy, 0.4)
        self.assertAlmostEqual(summary.raw_hit_rate, 0.6)
        self.assertAlmostEqual(summary.format_rate, 0.8)
        self.assertAlmostEqual(summary.by_platform_and_type["desktop/text"]["accuracy"], 1.0)
        report = format_eval_report(summary)
        self.assertIn("raw_hit_rate=60.00%", report)
        self.assertIn("| Platform | Text | Icon | Overall |", report)
        self.assertAlmostEqual(summary.to_dict()["raw_hit_rate"], 0.6)

        sampled_per_plat = sample_balanced_records(records, per_platform=1, seed=42)
        self.assertEqual({r["platform"] for r in sampled_per_plat}, {"desktop", "web", "mobile"})
        self.assertEqual(len(sampled_per_plat), 3)

        sampled_total = sample_balanced_records(records, num_samples=3, seed=42)
        self.assertEqual({r["platform"] for r in sampled_total}, {"desktop", "web", "mobile"})


if __name__ == "__main__":
    unittest.main()
