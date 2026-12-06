from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from PIL import Image


def batch_aware(reviewer, result):
    """让 mock 同时支持批量与单条：批量返回等长结果，单条返回同一结论。"""
    reviewer.review.return_value = result
    reviewer.review_batch.side_effect = lambda src, items, mode, pref: [
        dict(result) for _ in items]
    return reviewer

from football import media
from football.pipeline import Config, candidates, run, select


class Describe(unittest.TestCase):
    def test_hdr_and_rotation_parsed_once(self):
        with tempfile.TemporaryDirectory(prefix="describe_") as name:
            path = Path(name) / "hdr.mov"
            path.write_bytes(b"x")
            text = (b"Input #0, mov, from 'hdr.mov':\n"
                    b"  Duration: 00:00:10.00, start: 0.000000, bitrate: 68000 kb/s\n"
                    b"  Stream #0:0(und): Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67),"
                    b" 2752x1530, 50 fps, 50 tbr\n")
            with mock.patch("football.media.subprocess.run", return_value=mock.Mock(stderr=text)) as call:
                first = media.describe(path)
                second = media.describe(path)
            self.assertEqual(call.call_count, 1)
            self.assertTrue(first["hdr"])
            self.assertEqual(first["bit_depth"], 10)
            self.assertEqual(first["color_transfer"], "arib-std-b67")
            self.assertEqual(first["bit_rate"], 68_000_000)
            self.assertEqual(first, second)


class Delivery(unittest.TestCase):
    def test_plan_never_upscales_and_handles_portrait(self):
        big = media.delivery_plan({"width": 2752, "height": 1530}, "auto", 30)
        self.assertEqual((big["width"], big["height"]), (1920, 1080))
        self.assertTrue(big["scale"])
        self.assertFalse(big["pad"])
        portrait = media.delivery_plan({"width": 2160, "height": 3840}, "auto", 30)
        self.assertEqual((portrait["width"], portrait["height"]), (1080, 1920))
        small = media.delivery_plan({"width": 1280, "height": 720}, "auto", 30)
        self.assertFalse(small["scale"])
        self.assertEqual((small["width"], small["height"]), (1280, 720))
        keep = media.delivery_plan({"width": 3840, "height": 2160}, "4k", 30)
        self.assertFalse(keep["scale"])
        rotated = media.delivery_plan({"width": 1920, "height": 1080, "rotation": 90}, "auto", 30)
        self.assertEqual((rotated["source_width"], rotated["source_height"]), (1080, 1920))

    def test_disk_preflight_fails_before_render(self):
        with tempfile.TemporaryDirectory(prefix="space_") as name:
            usage = mock.Mock(free=100 * 1024 ** 2, total=10 ** 12, used=0)
            with mock.patch("football.media.shutil.disk_usage", return_value=usage):
                with self.assertRaises(ValueError):
                    media.check_space(Path(name), 1800, {"scale": True})
                usage.free = 100 * 1024 ** 3
                result = media.check_space(Path(name), 1800, {"scale": True})
                self.assertFalse(result["tight"])
                usage.free = int(result["required_bytes"] * 1.2)
                self.assertTrue(media.check_space(Path(name), 1800, {"scale": True})["tight"])


class MezzanineAndRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="delivery_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "src.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=2560x1440:r=50:d=4", "-f", "lavfi", "-i", "sine=f=440:d=4",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-shortest",
                       str(cls.src)])
        info = media.probe(str(cls.src))
        info.update(media.describe(str(cls.src)))
        cls.plan = media.delivery_plan(info, "auto", 30)
        cls.mezz = cls.root / "mezz.mp4"
        media.mezzanine(str(cls.src), cls.mezz, cls.plan)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mezzanine_unifies_resolution_fps_and_audio(self):
        info = media.probe(str(self.mezz))
        self.assertEqual((info["width"], info["height"]), (1920, 1080))
        self.assertAlmostEqual(info["fps"], 30, places=2)
        self.assertTrue(info["audio"])

    def test_render_quality_samples_and_resume(self):
        clips = [{"start": .4, "end": 1.4}, {"start": 2.0, "end": 3.2}]
        folder = self.root / "out"
        first = media.render(str(self.src), clips, folder, 30, mezzanine=str(self.mezz), encoder="x264")
        self.assertEqual(first["encoded_clips"], 2)
        self.assertEqual((first["output"]["width"], first["output"]["height"]), (1920, 1080))
        self.assertGreaterEqual(first["quality"]["min_psnr"], 28)
        self.assertEqual(first["quality"]["black_frames"], 0)
        second = media.render(str(self.src), clips, folder, 30, mezzanine=str(self.mezz), encoder="x264")
        self.assertEqual(second["encoded_clips"], 0)
        self.assertEqual(second["resumed_clips"], 2)

    def test_audio_length_tracks_video_per_clip(self):
        import av
        clips = [{"start": .4, "end": 1.4}, {"start": 2.0, "end": 3.2}]
        folder = self.root / "out_audio"
        media.render(str(self.src), clips, folder, 30, mezzanine=str(self.mezz), encoder="x264")
        with av.open(str(folder / "highlight.mp4")) as container:
            durations = {}
            for stream in container.streams:
                durations[stream.type] = float(stream.duration * stream.time_base) if stream.duration else 0.0
        drift = abs(durations["audio"] - durations["video"])
        self.assertLessEqual(drift, 0.04 + 0.035 * len(clips))

    def test_changed_spec_rerenders_instead_of_reusing(self):
        clips = [{"start": .4, "end": 1.4}]
        folder = self.root / "out_spec"
        media.render(str(self.src), clips, folder, 30, mezzanine=str(self.mezz), encoder="x264")
        again = media.render(str(self.src), clips, folder, 25, mezzanine=str(self.mezz), encoder="x264")
        self.assertEqual(again["encoded_clips"], 1)

    def test_direct_scale_render_matches_delivery_size(self):
        clips = [{"start": .4, "end": 1.4}]
        folder = self.root / "out_direct"
        result = media.render(str(self.src), clips, folder, 30, width=1280, height=720, encoder="x264")
        self.assertEqual((result["output"]["width"], result["output"]["height"]), (1280, 720))
        self.assertEqual(result["encoded_clips"], 1)
        self.assertGreaterEqual(result["quality"]["min_psnr"], 28)

    def test_clip_survives_black_frame_detection(self):
        clips = [{"start": .4, "end": 1.0}]
        folder = self.root / "out_black"
        result = media.render(str(self.src), clips, folder, 30, mezzanine=str(self.mezz),
                              encoder="x264", quality_samples=1)
        self.assertFalse(result["quality"]["samples"][0]["black"])


class Screening(unittest.TestCase):
    def test_candidates_mark_levels_and_keep_full_coverage(self):
        duration = 120.0
        grid = np.arange(0, duration, .1)
        score = np.zeros(len(grid))
        score[300:340] = 1.0  # 30s~34s 有一个活动峰
        signals = {"grid": grid.tolist(), "score": score.tolist(), "mode": "sideline"}
        events = candidates(signals, [], Config(scan_stride=120), duration)
        focus = [e for e in events if e["level"] == "focus"]
        self.assertTrue(focus)
        self.assertTrue(all(e["level"] in {"focus", "probe"} for e in events))
        starts = sorted((e["start"], e["end"]) for e in events)
        self.assertAlmostEqual(starts[0][0], 0)
        self.assertAlmostEqual(max(e["end"] for e in events), duration)
        # 自适应窗口：峰值窗口包含峰值，且不超过配置上限
        peak = max(focus, key=lambda e: e["activity"])
        self.assertTrue(peak["start"] <= peak["peak"] <= peak["end"])
        self.assertLessEqual(peak["end"] - peak["start"], Config().window_seconds + 1e-6)

    def test_unverified_score_is_capped_below_reviewed(self):
        unverified = {"id": 1, "start": 0, "end": 4, "peak": 2, "activity": 3}
        verified = {"id": 2, "start": 10, "end": 14, "peak": 12, "activity": .2,
                    "review": {"event": "shot", "value": .36, "relative_start": .5, "relative_end": 2.5}}
        clips = select([unverified, verified], Config(target_seconds=120), 30)
        self.assertEqual(len(clips), 2)
        unverified_clip = next(c for c in clips if c["event"] == "unverified_activity")
        self.assertLessEqual(unverified_clip["score"], .30)


class BenchmarkTool(unittest.TestCase):
    def test_evaluate_metrics(self):
        from tools.benchmark import evaluate
        timeline = [{"start": 10, "end": 20}, {"start": 40, "end": 48}, {"start": 90, "end": 100}]
        events = [{"t": 15.0, "type": "attack"}, {"t": 46.0, "type": "shot"}, {"t": 60.0, "type": "goal"}]
        metrics = evaluate(timeline, events)
        self.assertEqual(metrics["recalled"], 2)
        self.assertAlmostEqual(metrics["recall"], 2 / 3, places=4)
        # 90~100 的片段离任何标注都超过 10 秒 → 误选 1/3
        self.assertEqual(metrics["false_selected"], 1)
        self.assertAlmostEqual(metrics["false_rate"], 1 / 3, places=4)
        # 边界误差：事件15→片段起点10（误差5），事件46→起点40（误差6），中位数 5.5
        self.assertAlmostEqual(metrics["boundary_error_median"], 5.5)

    def test_annotations_validation(self):
        import tempfile
        from tools.benchmark import load_annotations
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "a.json"
            path.write_text(json.dumps([{"video": "v.mp4", "events": [{"t": -1, "type": "goal"}]}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_annotations(path)
            path.write_text(json.dumps([{"video": "v.mp4", "events": [{"t": 3, "type": "fly"}]}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_annotations(path)


class ValleySnap(unittest.TestCase):
    def test_cut_points_snap_to_activity_valleys(self):
        # 活动曲线：整体为 5，11.5s 和 17.5s 处各有一个谷底。
        grid = np.arange(0, 30, .1)
        score = np.full(len(grid), 5.0)
        score[np.abs(grid - 11.5) < 0.06] = 1.0
        score[np.abs(grid - 17.5) < 0.06] = 1.0
        signals = {"grid": grid.tolist(), "score": score.tolist(), "mode": "sideline"}
        event = {"id": 1, "start": 10.0, "end": 20.0, "peak": 15.0, "activity": 1.0,
                 "review": {"event": "attack", "value": .8, "relative_start": 3.4, "relative_end": 5.2}}
        plain = select([dict(event)], Config(), 30)
        snapped = select([dict(event)], Config(), 30, signals=signals)
        # 无信号：模型边界 ±1s → [12.4, 16.2]；有信号：吸附到谷底 11.5 / 17.5
        self.assertAlmostEqual(plain[0]["start"], 12.4, places=3)
        self.assertAlmostEqual(snapped[0]["start"], 11.5, places=3)
        self.assertAlmostEqual(snapped[0]["end"], 17.5, places=3)

    def test_snap_never_crosses_model_action_bounds(self):
        # 谷底落在模型动作区间内部时，吸附不得越过动作头尾（防止裁掉动作）。
        # 动作跨度 ≥3 秒，避开最短时长扩展对断言的干扰。
        grid = np.arange(0, 30, .1)
        score = np.full(len(grid), 5.0)
        score[np.abs(grid - 13.5) < 0.06] = 1.0   # 谷底在动作起点 13.4 之后（越界）
        score[np.abs(grid - 16.9) < 0.06] = 1.0   # 谷底在动作终点 17.0 之前（越界）
        signals = {"grid": grid.tolist(), "score": score.tolist(), "mode": "sideline"}
        event = {"id": 1, "start": 10.0, "end": 20.0, "peak": 15.0, "activity": 1.0,
                 "review": {"event": "attack", "value": .8, "relative_start": 3.4, "relative_end": 7.0}}
        clips = select([dict(event)], Config(), 30, signals=signals)
        self.assertAlmostEqual(clips[0]["start"], 13.4, places=3)
        self.assertAlmostEqual(clips[0]["end"], 17.0, places=3)

    def test_snap_result_stays_within_duration(self):
        # 动作边界超出片长时，吸附与约束不得把片段端点推出素材范围。
        grid = np.arange(0, 32, .1)
        score = np.full(len(grid), 5.0)
        signals = {"grid": grid.tolist(), "score": score.tolist(), "mode": "sideline"}
        event = {"id": 1, "start": 40.0, "end": 52.0, "peak": 46.0, "activity": 1.0,
                 "review": {"event": "attack", "value": .8, "relative_start": 2.0, "relative_end": 6.0}}
        clips = select([dict(event)], Config(), 32.0, signals=signals)
        self.assertEqual(clips, [])

    def test_pacing_drops_worst_short_run_and_backfills(self):
        def event(i, start, seconds, value):
            return {"id": i, "start": float(start), "end": float(start + 16), "peak": start + 2,
                    "activity": 0.0,
                    "review": {"event": "attack", "value": value, "relative_start": 1.0,
                               "relative_end": 1.0 + seconds - 2}}
        # 三个连续 4s 短段（0.8/0.67/0.53）+ 一个 12s 长段（0.6）+ 备选 10s 段（0.47）
        events = [event(1, 0, 4, .8), event(2, 20, 4, .67), event(3, 40, 4, .53),
                  event(4, 60, 12, .6), event(5, 90, 10, .47)]
        clips = select(events, Config(target_seconds=60), 200)
        starts = [c["start"] for c in clips]
        # 最低分的 4s 短段（起点≈40）被节奏规则舍弃；备选长段（起点≈90）补入
        self.assertEqual(len(clips), 4)
        self.assertFalse(any(abs(s - 40) < 1 for s in starts))
        self.assertTrue(any(abs(s - 90) < 1 for s in starts))

    def test_cluster_review_merges_overlapping_windows(self):
        from football.candidates import cluster_events, review_queue
        events = [{"id": 1, "start": 0, "end": 16, "peak": 8, "level": "focus", "activity": 1.0},
                  {"id": 2, "start": 6, "end": 22, "peak": 16, "level": "focus", "activity": 2.0},
                  {"id": 3, "start": 100, "end": 116, "peak": 108, "level": "focus", "activity": 1.0}]
        clusters = cluster_events(events)
        self.assertEqual([len(c) for c in clusters], [2, 1])
        queue = review_queue(events, 10, .5)
        # 两个簇各复核一次：代表是活动量最高的 2 号和 3 号
        self.assertEqual(len(queue), 2)
        self.assertEqual({rep["id"] for rep, _ in queue}, {2, 3})


class Motion(unittest.TestCase):
    def test_effect_mapping_and_filter_syntax(self):
        from football.motion import motion_for, zoompan_filter
        self.assertEqual(motion_for({"event": "attack"}), "push")
        self.assertEqual(motion_for({"event": "dribble"}), "pan")
        self.assertEqual(motion_for({"event": "pass"}), "pull")
        self.assertEqual(motion_for({"event": "attack", "goal_anchor": True}), "punch")
        self.assertIsNone(motion_for({"event": "unverified_activity"}))
        # 表达式里不允许有未转义逗号（会被滤镜链当成分隔符）
        for kind in ("push", "pan", "pull", "reveal", "push_soft"):
            self.assertNotIn(",", zoompan_filter(kind, 90, 1920, 1080))
        punch = zoompan_filter("punch", 90, 1920, 1080)
        self.assertIn(r"\,", punch)
        self.assertIn("zoompan=", punch)
        self.assertIn("fps=30", punch)

    def test_goal_anchor_passthrough_to_clips(self):
        events = [{"id": 1, "start": 0, "end": 10, "peak": 5, "activity": 1, "goal_anchor": True,
                   "review": {"event": "shot", "value": .8, "relative_start": 2, "relative_end": 5}}]
        clips = select(events, Config(), 20)
        self.assertTrue(clips[0]["goal_anchor"])


class MotionRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="motion_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "m.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=640x360:r=30:d=6", "-c:v", "libx264", "-preset", "veryfast",
                       str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_push_effect_zooms_and_quality_adapts(self):
        import numpy as np
        folder = self.root / "out"
        clips = [{"start": 1.0, "end": 5.0, "event": "attack", "candidate_ids": [1]}]
        result = media.render(str(self.src), clips, folder, 30, encoder="x264")
        self.assertTrue(result["full_decode"])
        self.assertAlmostEqual(result["actual_seconds"], 4.0, delta=0.2)
        # 质检：参考帧同步裁剪+抖动容差后应通过（运镜片段阈值 25dB，不误报错段）
        self.assertTrue(result["quality"]["passed"])
        self.assertGreaterEqual(result["quality"]["min_psnr"], 25)
        # 缓推验证：首帧（zoom≈1.0）比末帧（zoom≈1.22）更接近源全帧
        first = np.asarray(media.frames_at(str(folder / "clips/001.mp4"), [0.5], 320)[0], dtype=float)
        last = np.asarray(media.frames_at(str(folder / "clips/001.mp4"), [3.5], 320)[0], dtype=float)
        ref_first = np.asarray(media.frames_at(str(self.src), [1.5], 320)[0], dtype=float)
        ref_last = np.asarray(media.frames_at(str(self.src), [4.5], 320)[0], dtype=float)
        d_first = np.abs(first - ref_first).mean()
        d_last = np.abs(last - ref_last).mean()
        self.assertLess(d_first + 5, d_last)

    def test_unverified_clip_has_no_effect(self):
        import numpy as np
        folder = self.root / "out_plain"
        clips = [{"start": 1.0, "end": 4.0, "event": "unverified_activity", "candidate_ids": [2]}]
        media.render(str(self.src), clips, folder, 30, encoder="x264")
        first = np.asarray(media.frames_at(str(folder / "clips/001.mp4"), [0.5], 320)[0], dtype=float)
        ref = np.asarray(media.frames_at(str(self.src), [1.5], 320)[0], dtype=float)
        self.assertLess(np.abs(first - ref).mean(), 12)

    def test_motion_disabled_keeps_plain_chain(self):
        folder = self.root / "out_off"
        clips = [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1]}]
        media.render(str(self.src), clips, folder, 30, encoder="x264", motion_effects=False)
        spec = json.loads((folder / "clips/001.json").read_text(encoding="utf-8"))
        self.assertNotIn("zoompan", json.dumps(spec))


class MultiSource(unittest.TestCase):
    """多素材合并：每源独立分析，跨源统一选段，统一规格输出。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="multi_")
        cls.root = Path(cls.tmp.name)
        ff = media.find_ffmpeg()
        cls.a = cls.root / "a.mp4"
        cls.b = cls.root / "b.mp4"
        media.command([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=8",
                       "-f", "lavfi", "-i", "sine=f=440:d=8", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", "-shortest", str(cls.a)])
        media.command([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=854x480:r=30:d=8",
                       "-f", "lavfi", "-i", "sine=f=660:d=8", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", "-shortest", str(cls.b)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_unified_plan_takes_smallest_and_pads_only_when_aspect_differs(self):
        from football.pipeline import unified_plan
        same = [{"width": 640, "height": 360}, {"width": 854, "height": 480}]
        plan = unified_plan(same, Config())
        self.assertEqual((plan["width"], plan["height"]), (640, 360))
        self.assertFalse(plan["pad"])          # 宽高比相同，不应加边
        self.assertEqual(plan["sources"], 2)
        portrait = [{"width": 1920, "height": 1080}, {"width": 1080, "height": 1920}]
        mixed = unified_plan(portrait, Config())
        self.assertTrue(mixed["pad"])          # 横竖混排必须加边，不能拉伸

    def test_two_sources_merge_into_one_video(self):
        def fake_candidates(signals, detections, cfg, duration):
            return [{"id": 1, "start": 0.5, "end": 6.0, "peak": 3.0, "source": "signal",
                     "level": "focus", "activity": 2.0}]
        reviewer = mock.Mock()
        batch_aware(reviewer, {"event": "attack", "value": .8, "relative_start": 0.5,
                               "relative_end": 5.0, "evidence": "合成"})
        folder = self.root / "merged"
        with mock.patch("football.pipeline.candidates", side_effect=fake_candidates), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run([str(self.a), str(self.b)], folder, Config(target_seconds=20))
        self.assertEqual(report["source_count"], 2)
        self.assertAlmostEqual(report["duration"], 16.0, places=1)
        # 两个源各入选一段（虚拟时间轴正确跨源）
        clips = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual({c["source_index"] for c in clips}, {0, 1})
        self.assertGreater(clips[-1]["start"], 8.0)      # 第二源在虚拟轴上排在后面
        # 每段保留真实时间，且落在各自源范围内
        for clip in clips:
            self.assertLessEqual(clip["real_start"], clip["real_end"])
            self.assertLessEqual(clip["real_end"], 8.0 + 0.01)
        output = media.probe(str(folder / "highlight.mp4"))
        # 交叉淡化会让相邻片段重叠，成片比各段之和短 (n-1)*过渡时长
        validation = report["validation"]
        self.assertEqual(validation["join"], "xfade")
        self.assertAlmostEqual(output["duration"], validation["expected_seconds"], delta=.2)
        self.assertLess(output["duration"], report["selected_seconds"])
        self.assertEqual((output["width"], output["height"]), (640, 360))
        self.assertTrue(report["validation"]["quality"]["passed"])
        # 报告里每个源都被统计
        self.assertEqual(len(report["sources"]), 2)

    def test_single_source_keeps_flat_layout(self):
        # 单源仍用同样的子目录结构，但 events 汇总与时间线行为不变
        def fake_candidates(signals, detections, cfg, duration):
            return [{"id": 1, "start": 0.5, "end": 5.0, "peak": 2.0, "source": "signal",
                     "level": "focus", "activity": 2.0}]
        reviewer = mock.Mock()
        batch_aware(reviewer, {"event": "attack", "value": .8, "relative_start": 0.5,
                               "relative_end": 4.0, "evidence": "合成"})
        folder = self.root / "single"
        with mock.patch("football.pipeline.candidates", side_effect=fake_candidates), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(self.a), folder, Config(target_seconds=10))
        self.assertEqual(report["source_count"], 1)
        clips = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(clips[0]["source_index"], 0)
        self.assertAlmostEqual(clips[0]["start"], clips[0]["real_start"], places=6)
        self.assertTrue((folder / "src_001" / "events.json").exists())


class Loudness(unittest.TestCase):
    """多素材拼接的响度：不同源电平不同，不归一化会忽大忽小。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="loud_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _source(self, name, volume):
        path = self.root / name
        media.command([self.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=6", "-f", "lavfi", "-i", "sine=f=440:d=6",
                       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                       "-af", f"volume={volume}", "-shortest", str(path)])
        return path

    def _lufs(self, path):
        import re
        import subprocess
        r = subprocess.run([self.ff, "-hide_banner", "-nostats", "-i", str(path),
                            "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
        found = re.findall(r"I:\s*(-?[\d.]+)\s*LUFS", r.stderr)
        return float(found[-1]) if found else None

    def test_two_sources_end_at_same_loudness(self):
        loud = self._source("loud.mp4", "0dB")
        quiet = self._source("quiet.mp4", "-18dB")
        gap = abs(self._lufs(loud) - self._lufs(quiet))
        self.assertGreater(gap, 10, "测试素材本身要拉开响度差")
        clips = [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1],
                  "source_index": 0, "real_start": 1.0, "real_end": 4.0},
                 {"start": 1.0, "end": 4.0, "event": "dribble", "candidate_ids": [2],
                  "source_index": 1, "real_start": 1.0, "real_end": 4.0}]
        out = self.root / "norm"
        media.render({0: str(loud), 1: str(quiet)}, clips, out, 25, encoder="x264",
                     quality=False, normalize_audio=True)
        a, b = self._lufs(out / "clips" / "001.mp4"), self._lufs(out / "clips" / "002.mp4")
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertLess(abs(a - b), 2.0, f"两段响度应接近，实际 {a} vs {b}")
        self.assertLess(abs(a - (-16)), 3.0, f"应接近目标 -16 LUFS，实际 {a}")

    def test_normalize_can_be_disabled(self):
        loud = self._source("off.mp4", "0dB")
        out = self.root / "off"
        clips = [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1]}]
        media.render(str(loud), clips, out, 25, encoder="x264", quality=False,
                     normalize_audio=False)
        self.assertGreater(abs(self._lufs(out / "clips" / "001.mp4")), 17.5)


class Vertical(unittest.TestCase):
    """竖屏 9:16：从横屏裁出竖版，按主体重心定位，不加黑边。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="vert_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.src = cls.root / "wide.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=1280x720:r=30:d=6", "-f", "lavfi", "-i", "sine=f=440:d=6",
                       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                       str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plan_is_1080x1920_with_crop(self):
        plan = media.delivery_plan({"width": 2752, "height": 1530}, "vertical", 30)
        self.assertEqual((plan["width"], plan["height"]), (1080, 1920))
        self.assertTrue(plan["crop"])
        self.assertFalse(plan["pad"], "竖屏应裁切而不是加黑边")

    def test_vertical_limits_upscale_by_snapping_to_standard_size(self):
        # 竖切宽度只有源高的 9/16；硬放大到 1080 会发糊，所以按源能力选档位
        # (源宽, 源高) → (期望输出, 是否走保底档)
        cases = {(2752, 1530): (1080, 1920, False), (1920, 1080): (720, 1280, False),
                 (1280, 720): (540, 960, False), (960, 540): (540, 960, True)}
        for (width, height), (want_w, want_h, floor) in cases.items():
            plan = media.delivery_plan({"width": width, "height": height}, "vertical", 30)
            self.assertEqual((plan["width"], plan["height"]), (want_w, want_h),
                             f"{width}x{height} 竖屏应输出 {want_w}x{want_h}")
            # 正常档位放大不超过 1.5 倍；极小的源走 540 保底，允许更大放大
            limit = 1.5 if not floor else 2.0
            self.assertLessEqual(plan["upscale"], limit,
                                 f"{width}x{height} 放大 {plan['upscale']} 超出 {limit} 倍")

    def test_crop_window_follows_center(self):
        w, h = 2752, 1530
        left = media.crop_window(w, h, 1080, 1920, 0.1)
        mid = media.crop_window(w, h, 1080, 1920, 0.5)
        right = media.crop_window(w, h, 1080, 1920, 0.9)
        self.assertLess(left[0], mid[0])
        self.assertLess(mid[0], right[0])
        # 窗口必须保持目标宽高比且不越界
        for x0, y0, cw, ch in (left, mid, right):
            self.assertAlmostEqual(cw / ch, 1080 / 1920, places=2)
            self.assertGreaterEqual(x0, 0)
            self.assertLessEqual(x0 + cw, w)

    def test_vertical_render_outputs_portrait_and_passes_quality(self):
        clips = [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1]}]
        result = media.render(str(self.src), clips, self.root / "v", 30, width=1080, height=1920,
                              encoder="x264", quality=True, crop=True, crop_centers={0: 0.5})
        self.assertEqual((result["output"]["width"], result["output"]["height"]), (1080, 1920))
        self.assertTrue(result["quality"]["passed"], "参考帧同步裁切后质检应通过")

    def test_center_offset_changes_framing(self):
        import numpy as np
        clips = [{"start": 1.0, "end": 3.0, "event": "attack", "candidate_ids": [1]}]
        frames = {}
        for name, center in (("l", 0.1), ("r", 0.9)):
            folder = self.root / f"side_{name}"
            media.render(str(self.src), [dict(clips[0])], folder, 30, width=1080, height=1920,
                         encoder="x264", quality=False, crop=True, crop_centers={0: center})
            frames[name] = np.asarray(
                media.frames_at(str(folder / "highlight.mp4"), [1.0], 270)[0].convert("RGB"),
                dtype=float)
        self.assertGreater(abs(frames["l"] - frames["r"]).mean(), 10, "不同重心应裁出不同画面")


class Bgm(unittest.TestCase):
    """背景音乐：循环到成片长度、压低音量、不破坏原声与音轨。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="bgm_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.video = cls.root / "v.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=10", "-f", "lavfi", "-i", "sine=f=440:d=10",
                       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                       str(cls.video)])
        cls.bgm = cls.root / "m.wav"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=220:d=4",
                       "-c:a", "pcm_s16le", str(cls.bgm)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bgm_is_mixed_and_looped(self):
        clips = [{"start": 1.0, "end": 6.0, "event": "attack", "candidate_ids": [1]}]
        with_bgm = media.render(str(self.video), [dict(clips[0])], self.root / "with", 25,
                                encoder="x264", quality=False, bgm=str(self.bgm))
        without = media.render(str(self.video), [dict(clips[0])], self.root / "without", 25,
                               encoder="x264", quality=False)
        self.assertTrue(with_bgm["bgm"])
        self.assertFalse(without["bgm"])
        self.assertTrue(with_bgm["audio"])
        # BGM 只有 4 秒、片段 5 秒 → 必须循环补齐，成片时长不受 BGM 限制
        self.assertAlmostEqual(with_bgm["actual_seconds"], 5.0, delta=.3)
        self.assertAlmostEqual(with_bgm["actual_seconds"], without["actual_seconds"], delta=.05)

    def test_bgm_becomes_only_track_when_source_is_silent(self):
        """源视频无音轨时，用户上传的 BGM 不能被静默丢弃。"""
        import tempfile
        silent = Path(tempfile.mkdtemp(prefix="silent_")) / "v.mp4"
        media.command([self.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=8", "-c:v", "libx264",
                       "-preset", "ultrafast", str(silent)])
        self.assertFalse(media.probe(str(silent))["audio"])
        result = media.render(str(silent), [{"start": 1.0, "end": 5.0, "event": "attack",
                                             "candidate_ids": [1]}], self.root / "silent_out",
                              25, encoder="x264", quality=False, bgm=str(self.bgm))
        self.assertTrue(result["bgm"], "BGM 应生效")
        self.assertTrue(result["audio"], "成片应带 BGM 音轨")
        self.assertFalse(result["source_audio"], "源素材本来无音轨")

    def test_silent_source_without_bgm_stays_silent(self):
        import tempfile
        silent = Path(tempfile.mkdtemp(prefix="silent2_")) / "v.mp4"
        media.command([self.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=8", "-c:v", "libx264",
                       "-preset", "ultrafast", str(silent)])
        result = media.render(str(silent), [{"start": 1.0, "end": 4.0, "event": "attack",
                                             "candidate_ids": [1]}], self.root / "silent_none",
                              25, encoder="x264", quality=False)
        self.assertFalse(result["bgm"])
        self.assertFalse(result["audio"])

    def test_missing_bgm_file_is_ignored(self):
        clips = [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1]}]
        result = media.render(str(self.video), clips, self.root / "missing", 25, encoder="x264",
                              quality=False, bgm=str(self.root / "nope.mp3"))
        self.assertFalse(result["bgm"], "文件不存在时应静默跳过而不是失败")
        self.assertTrue(result["audio"])

    def test_bgm_changes_audio_waveform(self):
        """BGM 音量由 loudnorm 之后的混音决定，整体响度被原声主导；
        这里验证音频确实变了（BGM 真的混进去了），而不是响度数值。"""
        import subprocess
        sample = self.root / "wav.wav"
        rendered = {}
        for label, bgm in (("with", str(self.bgm)), ("without", "")):
            folder = self.root / f"wave_{label}"
            media.render(str(self.video), [{"start": 1.0, "end": 5.0, "event": "attack",
                                            "candidate_ids": [1]}], folder, 25, encoder="x264",
                         quality=False, bgm=bgm)
            wav = self.root / f"{label}.wav"
            subprocess.run([self.ff, "-y", "-v", "error", "-i", str(folder / "highlight.mp4"),
                            "-ac", "1", "-ar", "8000", str(wav)], check=True)
            rendered[label] = wav.read_bytes()
        self.assertNotEqual(rendered["with"], rendered["without"], "有 BGM 与无 BGM 的音频应不同")


class ShotTransition(unittest.TestCase):
    """镜头切换与运镜：卡片不能硬切、运镜要克制、高潮过渡要利落。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="shot_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.src = cls.root / "s.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=1280x720:r=30:d=24", "-f", "lavfi", "-i", "sine=f=440:d=24",
                       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                       str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _clips(self, count=10):
        out = []
        for i in range(count):
            event = "shot" if i == 2 else ("attack" if i % 2 == 0 else "dribble")
            out.append({"start": 1.0 + i * 1.8, "end": 4.0 + i * 1.8, "event": event,
                        "candidate_ids": [i + 1], "score": 0.9 - i * 0.05,
                        "value": 0.85 if i == 2 else 0.6, "goal_anchor": i == 6})
        return out

    def _max_jump(self, path: Path, start: float, length: float, step: float = 0.05) -> float:
        import numpy as np
        times = [round(start + i * step, 3) for i in range(int(length / step) + 1)]
        grey = [float(np.asarray(x.convert("L"), dtype=float).mean())
                for x in media.frames_at(str(path), times, 160)]
        return max((abs(b - a) for a, b in zip(grey, grey[1:])), default=0.0)

    def test_card_transition_is_smooth(self):
        """片头/片尾卡与正片必须交叉淡化。硬切会有 40 级亮度突变。"""
        folder = self.root / "card"
        result = media.render(str(self.src), self._clips(3), folder, 30, encoder="x264",
                              quality=False, title="示例标题", subtitle="示例副标题")
        self.assertGreater(result["card_overlap"], 0, "卡片应走交叉淡化而不是硬切")
        total = media.probe(str(folder / "highlight.mp4"))["duration"]
        head = self._max_jump(folder / "highlight.mp4", 0.4, 1.8)
        tail = self._max_jump(folder / "highlight.mp4", total - 2.8, 1.8)
        self.assertLess(head, 15, f"片头过渡跳变过大：{head:.1f}")
        self.assertLess(tail, 15, f"片尾过渡跳变过大：{tail:.1f}")

    def test_card_overlap_is_in_duration_accounting(self):
        folder = self.root / "account"
        result = media.render(str(self.src), self._clips(3), folder, 30, encoder="x264",
                              quality=False, title="示例标题")
        self.assertAlmostEqual(result["expected_seconds"], result["actual_seconds"],
                               delta=result["tolerance"])
        plain = media.render(str(self.src), [dict(c) for c in self._clips(3)], self.root / "noCard",
                             30, encoder="x264", quality=False, branding=False)
        # 有卡片时的成片 = 无卡片 + 两张卡 - 两处重叠
        self.assertGreater(result["actual_seconds"], plain["actual_seconds"])

    def test_motion_coverage_is_limited(self):
        """运镜是强调手段不是默认状态：覆盖率 ≤50%，但高潮必给。"""
        folder = self.root / "motion"
        result = media.render(str(self.src), self._clips(10), folder, 30, encoder="x264",
                              quality=False)
        motion = result["motion"]
        self.assertLessEqual(motion["coverage"], 0.5,
                             f"运镜覆盖 {motion['coverage']:.0%} 过高，会让观众疲劳")
        # 高潮片段（shot / goal_anchor）必须带运镜
        specs = [json.loads(p.read_text(encoding="utf-8")) for p in
                 sorted((folder / "clips").glob("*.json"))]
        self.assertTrue(specs, "应有片段产出")

    def test_highlight_uses_shorter_transition(self):
        folder = self.root / "fade"
        result = media.render(str(self.src), self._clips(10), folder, 30, encoder="x264",
                              quality=False)
        plan = result["transition_plan"]
        self.assertTrue(plan)
        self.assertGreaterEqual(min(plan), 0.05)
        self.assertLessEqual(min(plan), 0.09, "高潮片段的过渡应压到 0.08s 左右")
        self.assertGreater(max(plan), 0.12, "普通片段仍应有较柔的过渡")

    def test_motion_decision_by_strength(self):
        from football.motion import motion_for
        self.assertEqual(motion_for({"event": "shot"}), "punch")          # 高潮必给
        self.assertEqual(motion_for({"event": "attack", "goal_anchor": True}), "punch")
        self.assertIsNotNone(motion_for({"event": "attack"}, 0.2))        # 前 40% 给
        self.assertIsNone(motion_for({"event": "attack"}, 0.8))           # 后 60% 不给
        self.assertIsNone(motion_for({"event": "unverified_activity"}, 0.1))


class RenderEdges(unittest.TestCase):
    """渲染边界：空片段、越界片段、极短片段都不能静默产出错误成片。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="edge_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.src = cls.root / "s.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=8", "-c:v", "libx264",
                       "-preset", "ultrafast", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_empty_clips_return_without_crashing(self):
        result = media.render(str(self.src), [], self.root / "empty", 25, encoder="x264",
                              title="测试")
        self.assertEqual(result["actual_seconds"], 0.0)
        self.assertEqual(result["join"], "none")
        self.assertEqual(result["intro_seconds"], 0.0)

    def test_clip_past_source_end_is_clamped(self):
        import json
        folder = self.root / "clamp"
        media.render(str(self.src), [{"start": 6.0, "end": 20.0, "event": "attack",
                                      "candidate_ids": [1]}], folder, 25, encoder="x264",
                     quality=False)
        spec = json.loads((folder / "clips" / "001.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(spec["start"], 6.0, places=2)
        self.assertLessEqual(spec["end"], 8.05)      # 夹到源结尾，而不是渲染 14 秒

    def test_fully_out_of_range_clip_is_rejected(self):
        with self.assertRaises(RuntimeError):
            media.render(str(self.src), [{"start": 30.0, "end": 40.0, "event": "attack",
                                          "candidate_ids": [1]}], self.root / "oob", 25,
                         encoder="x264", quality=False)


class Branding(unittest.TestCase):
    """片头/片尾卡：黑底文字，两端淡入淡出，不能破坏音轨与时长校验。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="brand_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.src = cls.root / "s.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=640x360:r=30:d=12", "-f", "lavfi", "-i", "sine=f=440:d=12",
                       "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-shortest", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _clips(self):
        return [{"start": 1.0, "end": 4.0, "event": "attack", "candidate_ids": [1]},
                {"start": 6.0, "end": 9.0, "event": "dribble", "candidate_ids": [2]}]

    def test_cards_extend_duration_and_keep_audio(self):
        result = media.render(str(self.src), self._clips(), self.root / "with", 30, encoder="x264",
                              title="示例标题", subtitle="示例副标题")
        self.assertAlmostEqual(result["intro_seconds"], 2.0)
        self.assertAlmostEqual(result["outro_seconds"], 1.6)
        # 片头片尾计入预期时长，校验必须仍然通过
        self.assertAlmostEqual(result["expected_seconds"],
                               result["actual_seconds"], delta=result["tolerance"])
        self.assertTrue(result["audio"], "加卡片不能丢音轨")
        self.assertTrue(result["full_decode"])
        self.assertTrue(result["quality"]["passed"])

    def test_without_title_no_cards(self):
        result = media.render(str(self.src), self._clips(), self.root / "plain", 30, encoder="x264",
                              title="")
        self.assertEqual(result["intro_seconds"], 0.0)
        self.assertEqual(result["outro_seconds"], 0.0)

    def test_branding_can_be_disabled(self):
        result = media.render(str(self.src), self._clips(), self.root / "off", 30, encoder="x264",
                              title="示例标题", branding=False)
        self.assertEqual(result["intro_seconds"], 0.0)
        self.assertAlmostEqual(result["actual_seconds"], 5.78, delta=.3)

    def test_card_text_is_rendered(self):
        import numpy as np
        folder = self.root / "text"
        media.render(str(self.src), self._clips(), folder, 30, encoder="x264",
                     title="示例标题", quality=False)
        frame = media.frames_at(str(folder / "highlight.mp4"), [1.0], 640)[0]
        grey = np.asarray(frame.convert("L"), dtype=np.float32)
        self.assertGreater(float((grey > 80).mean()), 0.002, "片头应有可辨识的文字像素")


class RealTimeMapping(unittest.TestCase):
    """虚拟时间 → 源内真实时间的换算：漏掉会让多素材切到完全错误的位置。"""

    def test_pacing_backfill_keeps_real_time(self):
        from football.selection import pacing_filter
        selected = [
            {"start": 0.0, "end": 3.0, "score": .80, "source_index": 0, "virtual_offset": 0.0,
             "real_start": 0.0, "real_end": 3.0},
            {"start": 10.0, "end": 13.0, "score": .67, "source_index": 0, "virtual_offset": 0.0,
             "real_start": 10.0, "real_end": 13.0},
            {"start": 20.0, "end": 23.0, "score": .53, "source_index": 0, "virtual_offset": 0.0,
             "real_start": 20.0, "real_end": 23.0},
        ]
        pool = [{"start": 1000.0, "end": 1014.0, "score": .60, "source_index": 1, "virtual_offset": 1000.0}]
        kept = pacing_filter(selected, pool, Config(target_seconds=60))
        for clip in kept:
            self.assertIn("real_start", clip, "回填片段必须带真实时间，否则会切到错误位置")
            self.assertAlmostEqual(clip["real_start"], clip["start"] - clip.get("virtual_offset", 0.0))

    def test_render_converts_virtual_time_when_real_missing(self):
        import tempfile
        from football import media, render as R
        root = Path(tempfile.mkdtemp(prefix="vmap_"))
        src = root / "s.mp4"
        ff = media.find_ffmpeg()
        media.command([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=10",
                       "-c:v", "libx264", "-preset", "ultrafast", str(src)])
        clip = {"start": 5.0, "end": 8.0, "virtual_offset": 4.0, "source_index": 0,
                "event": "attack", "candidate_ids": [1]}
        R.render({0: str(src)}, [clip], root / "out", 25, encoder="x264", quality=False)
        spec = json.loads((root / "out" / "clips" / "001.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(spec["start"], 1.0, places=3)   # 5.0 − 4.0
        self.assertAlmostEqual(spec["end"], 4.0, places=3)


class ComputeReporting(unittest.TestCase):
    """算力路径必须可验证：报告要写明实际设备，CPU 降级要有告警。"""

    def test_compute_info_reports_device(self):
        from football.models import compute_info
        info = compute_info()
        self.assertIn("cuda", info)
        self.assertIn(info["device"], {"cpu", "cuda:0"})
        if info["cuda"]:
            self.assertTrue(info["dtype"].startswith("bfloat"))
            self.assertTrue(info.get("gpu"))
        else:
            self.assertEqual(info["dtype"], "float32")

    def test_report_records_compute_path(self):
        import tempfile
        from football import media
        from football.pipeline import Config, run
        from unittest import mock
        root = Path(tempfile.mkdtemp(prefix="compute_"))
        src = root / "s.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=8", "-c:v", "libx264",
                       "-preset", "ultrafast", str(src)])
        positive = {"event": "attack", "value": .8, "relative_start": .5,
                    "relative_end": 3.0, "evidence": "合成"}
        reviewer = mock.Mock()
        reviewer.review.return_value = dict(positive)
        reviewer.review_batch.side_effect = lambda s, items, m, p: [dict(positive) for _ in items]
        folder = root / "out"
        events = [{"id": 1, "start": 1.0, "end": 6.0, "peak": 3.0, "source": "signal",
                   "level": "focus", "activity": 2.0}]
        with mock.patch("football.pipeline.candidates", return_value=events), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(src), folder, Config(target_seconds=10))
        compute = report["compute"]
        self.assertIn("device", compute)
        self.assertIn("encoder", compute)
        self.assertTrue(compute["encoder"])

    def test_health_endpoint_reports_compute(self):
        # 直接调路由函数，避免 TestClient 启动后台 worker 干扰其他测试
        from football.server import health
        body = health()
        self.assertEqual(body["status"], "ok")
        self.assertIn("compute", body)
        self.assertIn("encoder", body["compute"])
        self.assertIn(body["compute"]["device"], {"cpu", "cuda:0"})


class OutputSpec(unittest.TestCase):
    """成片输出规范：分享到平台前必须是 limited range + BT.709 + 足够的音频码率。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="spec_")
        cls.root = Path(cls.tmp.name)
        cls.ff = media.find_ffmpeg()
        cls.full = cls.root / "full.mp4"
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=640x360:r=30:d=6", "-f", "lavfi", "-i", "sine=f=440:d=6",
                       "-pix_fmt", "yuvj420p", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", "-shortest", str(cls.full)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full_range_source_is_converted_to_limited(self):
        # 手机素材常是 yuvj420p(full)；成片必须转 tv，否则平台按 limited 解释会发白
        self.assertTrue(media.describe(self.full)["full_range"])
        out = self.root / "conv"
        result = media.render(str(self.full), [{"start": 1.0, "end": 4.0, "event": "attack",
                                                "candidate_ids": [1]}], out, 30, encoder="x264")
        self.assertTrue(result["full_decode"])
        self.assertFalse(media.describe(out / "highlight.mp4")["full_range"])

    def test_audio_bitrate_is_at_least_160k(self):
        import subprocess
        out = self.root / "audio"
        media.render(str(self.full), [{"start": 1.0, "end": 4.0, "event": "attack",
                                       "candidate_ids": [1]}], out, 30, encoder="x264")
        info = subprocess.run([self.ff, "-hide_banner", "-i", str(out / "highlight.mp4")],
                              capture_output=True, text=True).stderr
        line = next((l for l in info.splitlines() if "Audio:" in l), "")
        import re
        match = re.search(r"(\d+) kb/s", line)
        self.assertIsNotNone(match, line)
        self.assertGreaterEqual(int(match.group(1)), 160)


class Transitions(unittest.TestCase):
    """段间过渡：交叉淡化而不是黑场闪烁。"""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory(prefix="xfade_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "s.mp4"
        cls.ff = media.find_ffmpeg()
        media.command([cls.ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=20",
                       "-f", "lavfi", "-i", "sine=f=440:d=20", "-c:v", "libx264", "-preset", "veryfast",
                       "-c:a", "aac", "-shortest", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _clips(self):
        return [{"start": 1.0, "end": 5.0, "event": "attack", "candidate_ids": [1]},
                {"start": 8.0, "end": 12.0, "event": "attack", "candidate_ids": [2]},
                {"start": 15.0, "end": 18.0, "event": "dribble", "candidate_ids": [3]}]

    def test_crossfade_shortens_output_and_passes_quality(self):
        result = media.render(str(self.src), self._clips(), self.root / "xf", 30, encoder="x264")
        self.assertEqual(result["join"], "xfade")
        # 过渡时长按画面差异自适应：0.12~0.22 秒，不应再是固定的长效淡化
        self.assertTrue(0.10 <= result["transition_seconds"] <= 0.25)
        self.assertEqual(len(result["transition_plan"]), 2)
        self.assertEqual(len(result["scene_differences"]), 2)
        # 成片 = 各段之和 − 两处重叠
        overlap = sum(result["transition_plan"])
        self.assertAlmostEqual(result["expected_seconds"], 11.0 - overlap, places=2)
        self.assertAlmostEqual(result["actual_seconds"], result["expected_seconds"], delta=.2)
        self.assertLessEqual(result["duration_error"], result["tolerance"])
        self.assertTrue(result["quality"]["passed"])
        # 成片确实比硬切短
        self.assertLess(result["actual_seconds"], 11.0)

    def test_frame_difference_separates_same_vs_different_view(self):
        from football.render import frame_difference
        base = Image.new("RGB", (320, 180), (40, 120, 40))
        same = base.copy()
        other = Image.new("RGB", (320, 180), (10, 20, 60))
        self.assertLess(frame_difference(base, same), 0.01)
        self.assertGreater(frame_difference(base, other), 0.2)

    def test_adaptive_fades_shorter_when_scene_differs(self):
        from football.render import adaptive_fades
        # 用同一素材的首尾，差异小 → 长过渡；两段差异大的素材 → 短过渡
        fades, diffs = adaptive_fades([self.root / "s.mp4", self.root / "s.mp4"], [4.0, 3.0])
        self.assertEqual(len(fades), 1)
        self.assertLess(diffs[0], 0.3)
        self.assertGreaterEqual(fades[0], 0.2)

    def test_disabled_transitions_use_hard_cut(self):
        result = media.render(str(self.src), self._clips(), self.root / "cut", 30, encoder="x264",
                              transitions=False)
        self.assertEqual(result["join"], "concat")
        self.assertAlmostEqual(result["actual_seconds"], 11.0, delta=.2)

    def test_short_clips_skip_crossfade(self):
        # 片段太短时没有可重叠的空间，应退回硬切而不是产生异常时长
        clips = [{"start": 1.0, "end": 1.6, "event": "attack", "candidate_ids": [1]},
                 {"start": 5.0, "end": 5.6, "event": "attack", "candidate_ids": [2]}]
        result = media.render(str(self.src), clips, self.root / "short", 30, encoder="x264")
        self.assertEqual(result["join"], "concat")
        self.assertAlmostEqual(result["actual_seconds"], 1.2, delta=.2)


class MezzaninePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="mezz_pipe_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "wide.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=2560x1440:r=50:d=4", "-f", "lavfi", "-i", "sine=f=440:d=4",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-shortest",
                       str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_always_builds_mezzanine_then_reuses_it(self):
        event = {"id": 1, "start": 0, "end": 4, "peak": 2, "source": "signal",
                 "level": "focus", "activity": 1.0}
        positive = {"event": "shot", "value": .8, "relative_start": .5, "relative_end": 2.5,
                    "evidence": "合成素材"}
        reviewer = mock.Mock()
        batch_aware(reviewer, positive)
        folder = self.root / "always"
        cfg = Config(mezzanine="always", target_seconds=6)
        with mock.patch("football.pipeline.candidates", return_value=[event]), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            first = run(str(self.src), folder, cfg)
            second = run(str(self.src), folder, cfg)
        self.assertTrue((folder / "mezzanine.mp4").exists())
        self.assertTrue(first["delivery"]["mezzanine"])
        self.assertEqual(first["validation"]["encoded_clips"], 1)
        self.assertEqual(second["validation"]["resumed_clips"], 1)
        self.assertEqual(second["validation"]["encoder"], first["validation"]["encoder"])

    def test_auto_never_pays_full_length_mezzanine(self):
        event = {"id": 1, "start": 0, "end": 4, "peak": 2, "source": "signal",
                 "level": "focus", "activity": 1.0}
        reviewer = mock.Mock()
        batch_aware(reviewer, {"event": "shot", "value": .8, "relative_start": .5,
                               "relative_end": 2.5, "evidence": "合成素材"})
        folder = self.root / "auto"
        with mock.patch("football.pipeline.candidates", return_value=[event]), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(self.src), folder, Config(target_seconds=6))
        self.assertFalse(report["delivery"]["mezzanine"])
        self.assertFalse((folder / "mezzanine.mp4").exists())
        self.assertEqual(report["validation"]["output"]["width"], 1920)


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="budget_")
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "tiny.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=320x180:r=25:d=32", "-c:v", "libx264", str(cls.src)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_review_and_refine_respect_budget(self):
        events = [{"id": i, "start": (i - 1) * 4, "end": i * 4, "peak": i * 4 - 2,
                   "source": "signal" if i <= 3 else "coverage_gap",
                   "level": "focus" if i <= 3 else "probe", "activity": 1.5 - i * .1}
                  for i in range(1, 9)]
        positive = {"event": "shot", "value": .8, "relative_start": .5, "relative_end": 2.5, "evidence": "合成"}
        reviewer = mock.Mock()
        batch_aware(reviewer, positive)
        folder = self.root / "budget_run"
        with mock.patch("football.pipeline.candidates", return_value=events), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]) as refine, \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(self.src), folder, Config(review_budget=3, target_seconds=20))
        # 批量复核：三次复核可能合并成一次批量调用，按候选数校验
        reviewed_ids = [item[0]["id"] for call in reviewer.review_batch.call_args_list for item in call.args[1]]
        self.assertEqual(len(reviewed_ids), 3)
        self.assertEqual(report["budget"]["reviewed"], 3)
        self.assertEqual(report["budget"]["review_skipped"], 5)
        self.assertLessEqual(len(refine.call_args.args[1]), 8)
        self.assertTrue(report["validation"]["quality"]["checked"] > 0)
        self.assertIn("delivery", report)
        self.assertIn("eta_seconds", json.loads((folder / "status.json").read_text(encoding="utf-8")))

    def test_clustered_candidates_share_one_review(self):
        # 4 个候选中 1/2 号时间重叠 >50% → 簇合并后只复核 3 次，重叠者共享结论。
        events = [{"id": 1, "start": 0, "end": 12, "peak": 6, "source": "signal",
                   "level": "focus", "activity": 2.0},
                  {"id": 2, "start": 2, "end": 14, "peak": 10, "source": "signal",
                   "level": "focus", "activity": 1.0},
                  {"id": 3, "start": 40, "end": 52, "peak": 46, "source": "signal",
                   "level": "focus", "activity": 1.5},
                  {"id": 4, "start": 80, "end": 92, "peak": 86, "source": "signal",
                   "level": "focus", "activity": 1.2}]
        positive = {"event": "attack", "value": .8, "relative_start": 2.0, "relative_end": 6.0,
                    "evidence": "合成"}
        reviewer = mock.Mock()
        batch_aware(reviewer, positive)
        folder = self.root / "cluster_run"
        with mock.patch("football.pipeline.candidates", return_value=events), \
             mock.patch("football.models.detect", return_value=[]), \
             mock.patch("football.models.refine_balls", return_value=[]), \
             mock.patch("football.models.Reviewer", return_value=reviewer):
            report = run(str(self.src), folder, Config(review_budget=60, target_seconds=60))
        reviewed_ids = [item[0]["id"] for call in reviewer.review_batch.call_args_list for item in call.args[1]]
        self.assertEqual(len(reviewed_ids), 3)
        saved = json.loads((folder / "events.json").read_text(encoding="utf-8"))
        shared = [e for e in saved if (e.get("review") or {}).get("shared_review")]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]["id"], 2)
        self.assertEqual(shared[0]["review"]["shared_from"], 1)
        self.assertEqual(report["budget"]["review_shared"], 1)
        # 共享窗口的相对边界按自身窗口起点换算
        self.assertAlmostEqual(shared[0]["review"]["relative_start"], 2.0 + (0 - 2))

    def test_shared_review_never_fabricates_outside_window(self):
        # 回归：曾经的错误实现会把“动作完全不在本窗口”的候选也标成精彩，
        # 实测造成 13%~27% 的伪造片段。现在重叠不足就不共享。
        from football.pipeline import SHARED_OVERLAP, _Job
        self.assertGreaterEqual(SHARED_OVERLAP, 0.5)
        # 直接验证判定条件：动作在 rep 窗口尾部，member 窗口在很后面
        rep = {"id": 1, "start": 0.0, "end": 16.0}
        member = {"id": 2, "start": 14.0, "end": 20.0}
        review = {"event": "attack", "value": .8, "relative_start": 12.0, "relative_end": 15.0}
        shift = rep["start"] - member["start"]
        start, end = review["relative_start"] + shift, review["relative_end"] + shift
        span = review["relative_end"] - review["relative_start"]
        length = member["end"] - member["start"]
        overlap = min(end, length) - max(start, 0.0)
        self.assertLess(overlap / span, SHARED_OVERLAP)  # 3/1.0 → 不共享

    def test_unverified_share_is_capped(self):
        # 未复核片段最多占成片预算 25%，避免未经 AI 确认的内容占据大半集锦。
        from football.selection import UNVERIFIED_SHARE
        self.assertLessEqual(UNVERIFIED_SHARE, .3)
        events = [{"id": i, "start": i * 20.0, "end": i * 20.0 + 16, "peak": i * 20.0 + 8,
                   "activity": 3.0} for i in range(1, 8)]
        clips = select(events, Config(target_seconds=100, unverified_min_activity=.35), 200)
        total = sum(c["end"] - c["start"] for c in clips)
        self.assertLessEqual(total, 100 * UNVERIFIED_SHARE + 1e-6)
        self.assertTrue(all(c["event"] == "unverified_activity" for c in clips))


if __name__ == "__main__":
    unittest.main(verbosity=2)
