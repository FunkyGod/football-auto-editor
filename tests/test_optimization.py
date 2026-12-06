from __future__ import annotations

import dataclasses
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from football import media
from football.goals import ball_enters_goal, estimate_goal_regions
from football.intervals import around, coverage, subtract
from football.models import Reviewer, parse_event, suppress_balls, tile_regions
from football.pipeline import Config, candidates, needs_dense_review, read_json, run, select


class Intervals(unittest.TestCase):
    def test_model_boundary_rounding_cannot_create_negative_clip(self):
        import json
        with self.assertRaises(ValueError):
            parse_event(json.dumps({"event": "shot", "value": .8, "evidence": "x", "start": 4.02, "end": 4.08}), 4)

    def test_subtraction_both_sides_containment_multiple(self):
        self.assertEqual(subtract(0, 30, [(10, 15), (20, 25)]), [(0, 10), (15, 20), (25, 30)])
        self.assertEqual(subtract(5, 10, [(0, 30)]), [])
        self.assertEqual(subtract(5, 15, [(10, 20)]), [(5, 10)])
        self.assertEqual(subtract(10, 25, [(5, 15)]), [(15, 25)])

    def test_selection_all_orderings_no_overlap(self):
        events = [{"id": i, "start": a, "end": b, "peak": (a + b) / 2, "activity": strength}
                  for i, (a, b, strength) in enumerate([(0, 15, 1), (10, 25, 2), (3, 8, 3), (30, 45, 1)])]
        for ordering in itertools.permutations(events):
            clips = select(list(ordering), Config(target_seconds=35), 50)
            self.assertLessEqual(sum(c["end"] - c["start"] for c in clips), 35)
            for a, b in zip(clips, clips[1:]):
                self.assertLessEqual(a["end"], b["start"])
            self.assertTrue(all(0 <= c["start"] < c["end"] <= 50 for c in clips))

    def test_anchor_survives_length_limit(self):
        a, b = around(0, 30, 27, 10)
        self.assertTrue(a <= 27 <= b)
        self.assertEqual(b - a, 10)
        clips = select([{"id": 1, "start": 0, "end": 30, "peak": 27, "activity": 2}], Config(max_seconds=10), 30)
        self.assertTrue(clips[0]["start"] <= 27 <= clips[0]["end"])

    def test_silent_long_video_candidate_coverage(self):
        for duration in [.5, 16, 17, 60, 125]:
            signals = {"grid": np.arange(0, duration, .1).tolist(), "score": np.zeros(len(np.arange(0, duration, .1))).tolist()}
            events = candidates(signals, [], Config(scan_stride=120), duration)
            cov = coverage([(e["start"], e["end"]) for e in events], duration)
            self.assertAlmostEqual(cov["ratio"], 1)
            self.assertEqual(cov["gaps"], [])
            self.assertEqual(select(events, Config(), duration), [])

    def test_short_verified_action_extended_not_dropped(self):
        # 模型给出很短的动作边界时，已复核正例应扩到最短时长保留，而不是整体舍弃。
        event = {"id": 1, "start": 100.0, "end": 106.0, "activity": 0.3,
                 "review": {"event": "attack", "value": 0.8, "relative_start": 2.5, "relative_end": 3.4}}
        clips = select([event], Config(), 200)
        self.assertEqual(len(clips), 1)
        self.assertAlmostEqual(clips[0]["end"] - clips[0]["start"], Config().min_seconds)
        anchor = 100.0 + (2.5 + 3.4) / 2
        self.assertTrue(clips[0]["start"] <= anchor <= clips[0]["end"])
        self.assertEqual(clips[0]["event"], "attack")

    def test_short_verified_action_near_edges_stays_in_bounds(self):
        for start in [0.0, 197.0]:
            event = {"id": 1, "start": start, "end": start + 6, "activity": 0.3,
                     "review": {"event": "attack", "value": 0.8, "relative_start": 0, "relative_end": 0.5}}
            clips = select([event], Config(), 200)
            self.assertEqual(len(clips), 1)
            self.assertGreaterEqual(clips[0]["start"], 0)
            self.assertLessEqual(clips[0]["end"], 200)
            self.assertAlmostEqual(clips[0]["end"] - clips[0]["start"], Config().min_seconds)

    def test_rule_conflict_requests_recheck_not_forced_keep(self):
        event = {"id": 1, "start": 0, "end": 10, "activity": 2,
                 "review": {"event": "none", "value": 0, "relative_start": 0, "relative_end": 10}}
        self.assertTrue(needs_dense_review(event, event["review"]))
        self.assertEqual(select([event], Config(), 10), [])
        self.assertFalse(needs_dense_review(event | {"activity": 0}, event["review"]))

    def test_goal_anchor_boosts_but_does_not_jump_budget(self):
        from football.candidates import _pick_events
        anchored = {"id": 1, "start": 0, "end": 10, "peak": 5, "level": "probe", "activity": .1,
                    "goal_anchor": True,
                    "review": {"event": "shot", "value": .5, "relative_start": 2, "relative_end": 4}}
        plain = {"id": 2, "start": 20, "end": 30, "peak": 25, "level": "focus", "activity": .1,
                 "review": {"event": "shot", "value": .5, "relative_start": 2, "relative_end": 4}}
        # 模型给出正例时，锚点片段 +0.3 分（已实测：0.6285 → 0.9285）
        clips = select([plain, anchored], Config(), 40)
        by_id = {c["candidate_ids"][0]: c["score"] for c in clips}
        self.assertAlmostEqual(by_id[1] - by_id[2], .3, places=6)
        # 但锚点不再跳队占预算：实测锚点候选复核正例率低于平均，不应挤掉更有希望的候选
        candidates_ = [{k: v for k, v in e.items() if k != "review"} for e in (anchored, plain)]
        picked = _pick_events(candidates_, 1, .5)
        self.assertFalse(picked[0].get("goal_anchor"))
        self.assertEqual(picked[0]["level"], "focus")

    def test_tile_budget_and_coordinate_deduplication(self):
        tiles, total = tile_regions(3840, 2160, hints=[(3700, 1900)])
        self.assertEqual(len(tiles), 12)
        self.assertGreater(total, len(tiles))
        self.assertTrue(any(a <= 3700 < c and b <= 1900 < d for a, b, c, d in tiles))
        boxes = [{"xyxy": [10, 10, 30, 30], "confidence": .9}, {"xyxy": [11, 11, 31, 31], "confidence": .7},
                 {"xyxy": [80, 80, 90, 90], "confidence": .5}]
        self.assertEqual(len(suppress_balls(boxes)), 2)
        small, total = tile_regions(320, 180)
        self.assertEqual(small, [(0, 0, 320, 180)])


class GoalGeometry(unittest.TestCase):
    """球门几何：合成白框球门 + 移动球点，不依赖真实标注。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="goals_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "goal.mp4"
        frames = cls.root / "frames"
        frames.mkdir()
        from PIL import Image, ImageDraw
        for i in range(40):  # 4s @ 10fps
            img = Image.new("RGB", (320, 180), (34, 120, 34))
            draw = ImageDraw.Draw(img)
            # 球门：x=40/100 立柱（y100~160），y=100 横梁
            draw.line([(40, 100), (40, 160)], fill=(255, 255, 255), width=2)
            draw.line([(100, 100), (100, 160)], fill=(255, 255, 255), width=2)
            draw.line([(40, 100), (100, 100)], fill=(255, 255, 255), width=2)
            # 球从右向左滚入球门
            x = 280 - i * 6
            draw.ellipse([(x - 4, 146), (x + 4, 154)], fill=(255, 255, 255))
            img.save(frames / f"{i:03d}.png")
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-framerate", "10",
                       "-i", str(frames / "%03d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_estimate_goal_regions_on_synthetic(self):
        regions = estimate_goal_regions(str(self.src), 4.0, samples=8, min_support=0.5)
        self.assertTrue(regions)
        box = regions[0]["box"]
        # 球门中心应在画面左侧 1/3 附近
        self.assertLess((box[0] + box[2]) / 2, 0.45)
        self.assertGreater((box[0] + box[2]) / 2, 0.05)
        self.assertGreaterEqual(regions[0]["support"], 0.5)

    def test_goal_mouth_pressure_anchor(self):
        from football.goals import goal_mouth_pressure
        region = {"box": [0.1, 0.5, 0.35, 0.9], "support": 1.0}

        def people_row(t, positions):
            return {"t": t, "width": 320, "height": 180,
                    "boxes": [{"class": 0, "xyxy": [x * 320 - 5, (y - 0.1) * 180, x * 320 + 5, y * 180]}
                              for x, y in positions]}
        rows = [people_row(t, [(0.2, 0.8), (0.22, 0.82), (0.25, 0.79)]) for t in
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]]                                # 3 人持续 2.5s
        rows += [people_row(3.0, [(0.2, 0.8), (0.22, 0.82)]),                    # 人数回落
                 people_row(3.5, [(0.6, 0.7), (0.62, 0.72)])]
        anchors = goal_mouth_pressure(rows, [region])
        self.assertEqual(len(anchors), 1)
        self.assertAlmostEqual(anchors[0]["t"], 0.0)
        self.assertEqual(anchors[0]["kind"], "goal_pressure")
        # 持续时间不足不出锚点
        self.assertEqual(goal_mouth_pressure(rows[:1], [region]), [])

    def test_ball_enters_goal_detects_anchor(self):
        region = {"box": [0.1, 0.5, 0.35, 0.9], "support": 1.0}
        rows = []
        for i, cx in enumerate([0.8, 0.6, 0.45, 0.25, 0.2]):
            rows.append({"t": float(i) * .5, "width": 320, "height": 180,
                         "boxes": [{"class": 32, "xyxy": [cx * 320 - 4, 126, cx * 320 + 4, 134]}]})
        anchors = ball_enters_goal(rows, [region])
        self.assertEqual(len(anchors), 1)
        self.assertAlmostEqual(anchors[0]["t"], 1.5)
        # 慢速滚入不算（小于 min_speed）
        slow = [{"t": float(i), "width": 320, "height": 180,
                 "boxes": [{"class": 32, "xyxy": [x * 320 - 4, 126, x * 320 + 4, 134]}]}
                for i, x in enumerate([0.5, 0.4, 0.32, 0.25])]
        self.assertEqual(ball_enters_goal(slow, [region], min_speed=0.5), [])


class WindowDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="football_windows_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "vfr.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=4",
                       "-vf", "select='if(lt(t,2),not(mod(n,2)),not(mod(n,3)))'", "-fps_mode", "vfr",
                       "-c:v", "libx264", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_open_per_window_actual_pts_cache_and_eof(self):
        reader = media.WindowReader()
        times = [.13, 1.13, 2.13, 3.99]
        with mock.patch("football.media.subprocess.run", wraps=media.subprocess.run) as process:
            frames = reader.read(str(self.src), times)
            self.assertEqual(reader.opens, 1)
            again = reader.read(str(self.src), [2.13, .13])
            self.assertEqual(process.call_count, 1)  # 一次旋转元数据探测，所有采样共用窗口解码。
        self.assertEqual(reader.opens, 1)
        self.assertEqual(reader.hits, 2)
        self.assertIs(again[0], frames[2])
        self.assertGreater(frames[0].actual, .13)
        self.assertLess(frames[-1].actual, 3.99)
        valid = [t for t, _ in media.samples(str(self.src), 100)]
        for frame in frames:
            self.assertTrue(any(abs(frame.actual - t) < 1e-6 for t in valid))
        self.assertLessEqual(reader.bytes, reader.max_bytes)

    def test_bounded_cache_and_file_version(self):
        reader = media.WindowReader(max_bytes=320 * 180 * 3 * 2)
        reader.read(str(self.src), [0, .5, 1, 1.5], width=320)
        self.assertLessEqual(len(reader.cache), 2)
        self.assertLessEqual(reader.bytes, reader.max_bytes)
        import os
        stat = self.src.stat()
        os.utime(self.src, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        reader.read(str(self.src), [1.5], width=320)
        self.assertEqual(reader.opens, 2)

    def test_phone_rotation_matches_ffmpeg_proxy(self):
        rotated = self.root / "rotated.mp4"
        proxy = self.root / "proxy.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-display_rotation:v:0", "90", "-i", str(self.src),
                       "-c", "copy", str(rotated)])
        media.proxy(str(rotated), proxy)
        reader = media.WindowReader()
        a = reader.read(str(rotated), [1], width=180)[0]
        b = reader.read(str(proxy), [1], width=180)[0]
        self.assertEqual(a.image.size, (180, 320))
        self.assertEqual(a.image.size, b.image.size)
        self.assertLess(np.abs(np.asarray(a.image, dtype=float) - np.asarray(b.image, dtype=float)).mean(), 12)

    def test_conflict_recheck_pipeline_and_cache(self):
        folder = self.root / "fusion"
        event = {"id": 1, "start": 0, "end": 4, "peak": 2, "source": "signal", "activity": 2}
        negative = {"event": "none", "value": 0, "relative_start": 0, "relative_end": 4, "evidence": "粗采样不清晰"}
        positive = {"event": "shot", "value": .8, "relative_start": 0, "relative_end": 4, "evidence": "合成测试响应"}
        ball = {"candidate_id": 1, "t": 2, "boxes": [{"xyxy": [1, 1, 5, 5]}], "partial_spatial_coverage": False}
        reviewer = mock.Mock()
        # 粗判（8 帧）给 none，加密复核（16 帧）给正例——两轮都由批量接口承担
        def by_frames(src, items, mode, pref):
            return [dict(positive) if item[1] == 16 else dict(negative) for item in items]
        reviewer.review_batch.side_effect = by_frames
        reviewer.review.side_effect = [positive]
        with mock.patch("football.pipeline.candidates", return_value=[dict(event)]), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[ball]), \
             mock.patch("football.models.Reviewer", return_value=reviewer) as factory:
            report = run(str(self.src), folder, Config(mode="sideline"))
            self.assertEqual(report["selected"], 1)
            self.assertTrue(report["validation"]["full_decode"])
            # 两轮都批量：粗判 + 加密各一次调用
            self.assertEqual(reviewer.review_batch.call_count, 2)
            frames_used = [item[1] for call in reviewer.review_batch.call_args_list for item in call.args[1]]
            self.assertEqual(sorted(frames_used), [8, 16])
            self.assertTrue(read_json(folder / "src_001" / "reviews.json")["1"]["dense_recheck"])
            factory.reset_mock()
            run(str(self.src), folder, Config(mode="sideline"))
            factory.assert_not_called()

    def test_failed_dense_review_does_not_fabricate_positive(self):
        folder = self.root / "dense_failure"
        event = {"id": 1, "start": 0, "end": 4, "peak": 2, "source": "signal", "activity": 2}
        negative = {"event": "none", "value": 0, "relative_start": 0, "relative_end": 4, "evidence": "不见动作"}
        reviewer = mock.Mock()
        def failing_dense(src, items, mode, pref):
            if any(item[1] == 16 for item in items):
                raise RuntimeError("加密输入失败")
            return [dict(negative) for _ in items]
        reviewer.review_batch.side_effect = failing_dense
        reviewer.review.side_effect = [RuntimeError("加密输入失败")]
        with mock.patch("football.pipeline.candidates", return_value=[event]), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(self.src), folder, Config())
            self.assertEqual(report["selected"], 0)
            self.assertTrue(any("加密复核失败" in w for w in report["warnings"]))


class ResponseRepair(unittest.TestCase):
    def test_invalid_enum_gets_schema_feedback_and_keeps_raw(self):
        import json
        import torch
        from PIL import Image

        class Inputs(dict):
            def to(self, device):
                return self

            def __getattr__(self, name):
                return self[name]

        reviewer = Reviewer.__new__(Reviewer)
        reviewer.reader = mock.Mock()
        reviewer.reader.read.return_value = [media.TimedFrame(t, t, Image.new("RGB", (16, 16))) for t in np.linspace(0, 3.8, 8)]
        reviewer.model = mock.Mock(device="cpu")
        reviewer.model.generate.return_value = torch.zeros((1, 4), dtype=torch.long)
        reviewer.processor = mock.Mock(return_value=Inputs(input_ids=torch.ones((1, 2), dtype=torch.long)))
        invalid = json.dumps({"event": "no_action", "value": 0, "evidence": "无动作", "start": 0, "end": 4})
        valid = invalid.replace("no_action", "none")
        reviewer.processor.batch_decode.side_effect = [[invalid], [valid]]
        result = reviewer.review("unused", {"start": 0, "end": 4}, "sideline", "mixed")
        self.assertEqual(result["event"], "none")
        self.assertEqual(result["format_repairs"][0]["raw"], invalid)
        self.assertEqual(reviewer.model.generate.call_count, 2)
        messages = reviewer.processor.apply_chat_template.call_args.args[0]
        self.assertIn("Validation error", messages[-1]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
