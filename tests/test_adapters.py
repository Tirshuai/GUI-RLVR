"""Unit tests for real GUI dataset adapters (GUI-R1-3K and ScreenSpot-v2)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from gui_rlvr.adapters import (
    load_guir1_records,
    load_screenspot_v2_records,
    parse_bbox_field,
    xywh_to_xyxy,
)
from gui_rlvr.data_prep import resolve_resized_bbox


class TestAdapters(unittest.TestCase):
    def test_xywh_and_parse_bbox_field(self) -> None:
        self.assertEqual(xywh_to_xyxy([10, 20, 30, 40]), (10.0, 20.0, 40.0, 60.0))
        self.assertEqual(parse_bbox_field("[0.1, 0.2, 0.3, 0.4]"), (0.1, 0.2, 0.3, 0.4))
        self.assertIsNone(parse_bbox_field([-1, -1, -1, -1]))
        self.assertIsNone(parse_bbox_field([0.5, 0.5, 0.2, 0.6]))

    def test_load_guir1_jsonl_and_image_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            buf = io.BytesIO()
            Image.new("RGB", (1000, 500), color=(20, 40, 60)).save(buf, format="PNG")
            img_bytes = buf.getvalue()

            jsonl_path = tmp_path / "guir1_sample.jsonl"
            rows = [
                {
                    "id": 101,
                    "action_type": "click",
                    "instruction": "Click the Save button",
                    "gt_bbox": "[0.1, 0.2, 0.3, 0.4]",
                    "image": {"bytes": img_bytes},
                },
                {
                    "id": 102,
                    "action_type": "scroll",
                    "instruction": "Scroll down",
                    "gt_bbox": "[0.1, 0.2, 0.3, 0.4]",
                    "image": {"bytes": img_bytes},
                },
                {
                    "id": 103,
                    "action_type": "click",
                    "instruction": "Invalid box row",
                    "gt_bbox": "[-1, -1, -1, -1]",
                    "image": {"bytes": img_bytes},
                },
            ]
            with jsonl_path.open("w", encoding="utf-8") as f:
                for row in rows:
                    # Serialize bytes via hex/list? pandas read_json won't take raw bytes;
                    # write local image path for JSONL test to mirror disk-backed rows.
                    row_copy = dict(row)
                    img_file = tmp_path / f"raw_{row['id']}.png"
                    img_file.write_bytes(img_bytes)
                    row_copy["image"] = str(img_file)
                    f.write(json.dumps(row_copy) + "\n")

            loaded = load_guir1_records([jsonl_path], image_save_dir=tmp_path / "imgs")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].coord_scale, 1.0)
            self.assertEqual(loaded[0].bbox, (0.1, 0.2, 0.3, 0.4))

    def test_load_screenspot_v2_xywh_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            img_dir.mkdir()
            Image.new("RGB", (1920, 1080), color=(250, 250, 250)).save(img_dir / "pc_01.png")

            json_path = tmp_path / "screenspot_desktop_v2.json"
            json_path.write_text(
                json.dumps(
                    [
                        {
                            "img_filename": "pc_01.png",
                            "instruction": "Open settings",
                            "bbox": [100, 200, 80, 40],
                            "data_type": "icon",
                            "data_source": "Windows",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            loaded = load_screenspot_v2_records(json_path, images_dir=img_dir)
            self.assertEqual(len(loaded), 1)
            sample, meta = loaded[0]
            self.assertEqual(meta["platform"], "desktop")
            self.assertEqual(sample.bbox, (100.0, 200.0, 180.0, 240.0))

            _, (rw, rh), mapped = resolve_resized_bbox(sample)
            self.assertEqual(rw % 28, 0)
            self.assertEqual(rh % 28, 0)
            self.assertLess(mapped[0], mapped[2])
            self.assertLess(mapped[1], mapped[3])


if __name__ == "__main__":
    unittest.main()
