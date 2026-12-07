"""Unit tests for ms-swift and EasyR1 reward plugins and swift GRPO JSONL export."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from gui_rlvr.data_prep import create_synthetic_samples, export_datasets, to_swift_rl_record

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.easyr1_reward import compute_score as easyr1_compute_score
from plugins.swift_gui_reward import orms, score_swift_batch


class TestPlugins(unittest.TestCase):
    def test_swift_plugin_scoring_and_registry(self) -> None:
        self.assertIn("gui_binary", orms)
        self.assertIn("gui_distance_shaped", orms)
        self.assertIn("gui_format", orms)
        # ms-swift 4.x instantiates registered ORM classes with `(args=args)` or `()`.
        self.assertIsInstance(orms["gui_distance_shaped"], type)
        orm_instance = orms["gui_distance_shaped"](args=None)

        sol = json.dumps(
            {
                "bbox": [100, 100, 200, 200],
                "image_size": [1000, 1000],
                "target_mode": "point",
                "reasoning_mode": "fast",
            }
        )
        preds = [
            "<answer>click(point=[150, 150])</answer>",
            "<answer>click(point=[220, 150])</answer>",
            "bad output",
        ]
        bin_scores = score_swift_batch(preds, [sol, sol, sol], reward_mode="binary")
        shaped_scores = score_swift_batch(preds, [sol, sol, sol], reward_mode="distance_shaped")
        fmt_scores = score_swift_batch(preds, [sol, sol, sol], only_format=True)

        self.assertAlmostEqual(bin_scores[0], 1.0)
        self.assertAlmostEqual(bin_scores[1], 0.2)
        self.assertAlmostEqual(bin_scores[2], 0.0)
        self.assertGreater(shaped_scores[1], bin_scores[1])
        self.assertLess(shaped_scores[1], shaped_scores[0])
        self.assertEqual(fmt_scores, [1.0, 1.0, 0.0])
        self.assertEqual(orm_instance(preds, [sol, sol, sol]), shaped_scores)

    def test_easyr1_plugin_batch_contract(self) -> None:
        gt = {
            "bbox": [100, 100, 200, 200],
            "image_size": [1000, 1000],
            "target_mode": "point",
            "reasoning_mode": "fast",
        }
        reward_inputs = [
            {"response": "<answer>click(point=[150, 150])</answer>", "ground_truth": gt},
            {"response": "<answer>click(point=[900, 900])</answer>", "ground_truth": gt},
        ]
        out = easyr1_compute_score(reward_inputs, format_weight=0.2, reward_mode="binary")
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], {"overall": 1.0, "format": 1.0, "accuracy": 1.0})
        self.assertAlmostEqual(out[1]["overall"], 0.2)
        self.assertAlmostEqual(out[1]["accuracy"], 0.0)

    def test_swift_rl_jsonl_exported_alongside_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            samples = create_synthetic_samples(tmp_path / "images")
            export_datasets(
                samples,
                sft_jsonl_path=tmp_path / "sft.jsonl",
                rl_parquet_path=tmp_path / "rl_train.parquet",
                reasoning_mode="fast",
            )
            swift_rl = tmp_path / "rl_train_swift.jsonl"
            self.assertTrue(swift_rl.exists())
            first = json.loads(swift_rl.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("messages", first)
            self.assertIn("solution", first)
            self.assertEqual(len(first["messages"]), 2)
            # Solution JSON should deserialize directly into ground_truth dict.
            parsed_sol = json.loads(first["solution"])
            self.assertEqual(parsed_sol["reasoning_mode"], "fast")
            self.assertEqual(
                to_swift_rl_record({"id": "x", "prompt": [], "images": [], "ground_truth": parsed_sol})["id"],
                "x",
            )


if __name__ == "__main__":
    unittest.main()
