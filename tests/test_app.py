from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from football import media
from football.models import parse_event
from football.pipeline import Cancelled, Config, candidates, read_json, run, select


class Decisions(unittest.TestCase):
    def test_invalid_configuration(self):
        for changes in [{"target_seconds": float("nan")}, {"target_seconds": -1}, {"mode": "other"},
                        {"fps": True}, {"window_seconds": 4, "min_seconds": 5},
                        {"max_seconds": 2}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Config(**changes).validate()

    def test_model_response_validation(self):
        raw = {"event": "shot", "value": .8, "evidence": "可见起脚", "start": 1, "end": 5}
        self.assertEqual(parse_event('```json\n' + json.dumps(raw) + '\n```', 8)["event"], "shot")
        for changes in [{"value": float("nan")}, {"value": True}, {"start": -1}, {"end": 10},
                        {"event": "goal"}, {"evidence": ""}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_event(json.dumps(raw | changes), 8)

    def test_no_forced_highlight_from_silence(self):
        cfg = Config()
        events = candidates({"grid": [0, 1, 2, 3], "score": [0, 0, 0, 0]}, [], cfg, 4)
        self.assertTrue(events)  # 安静区域依然进入语义检查路径。
        self.assertEqual(select(events, cfg, 4), [])

    def test_rejected_model_result_not_promoted_by_noise(self):
        event = {"id": 1, "start": 0, "end": 10, "activity": 3,
                 "review": {"event": "none", "value": .9, "relative_start": 0, "relative_end": 10}}
        self.assertEqual(select([event], Config(), 10), [])

    def test_no_overlap_and_budget(self):
        def event(i, start, end, value):
            return {"id": i, "start": start, "end": end, "activity": 1,
                    "review": {"event": "shot", "value": value, "relative_start": 0, "relative_end": end - start}}
        events = [event(1, 0, 8, .8), event(2, 5, 12, .9), event(3, 20, 26, .7)]
        clips = select(events, Config(target_seconds=15), 30)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["candidate_ids"], [1, 2])
        self.assertLessEqual(sum(c["end"] - c["start"] for c in clips), 15)


class MediaIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="football_test_")
        cls.folder = Path(cls.temp.name)
        cls.source = cls.folder / "source.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=9",
                       "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=9",
                       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.source)])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_precise_cut_and_audio(self):
        out = self.folder / "render"
        out.mkdir()
        result = media.render(str(self.source), [{"start": 1.12, "end": 3.28}, {"start": 6.24, "end": 8.08}],
                              out, 25, transitions=False)
        self.assertTrue(result["full_decode"])
        self.assertTrue(result["audio"])
        self.assertLessEqual(result["duration_error"], result["tolerance"])
        # 核对首帧确实来自切点附近，而非仅检查视频时长。
        import numpy as np
        expected = np.asarray(media.frames_at(str(self.source), [1.12], 320)[0], dtype=float)
        actual = np.asarray(media.frames_at(str(out / "clips/001.mp4"), [0], 320)[0], dtype=float)
        self.assertLess(np.abs(expected - actual).mean(), 12)

    def test_transitions_fade_clip_boundaries(self):
        # 淡入淡出开启时首帧从黑场淡入，应比源帧明显偏暗；中间帧不受影响。
        out = self.folder / "render_fade"
        out.mkdir()
        media.render(str(self.source), [{"start": 1.12, "end": 3.28}], out, 25, transitions=True)
        import numpy as np
        source_mid = np.asarray(media.frames_at(str(self.source), [1.12], 320)[0], dtype=float)
        first = np.asarray(media.frames_at(str(out / "clips/001.mp4"), [0], 320)[0], dtype=float)
        middle = np.asarray(media.frames_at(str(out / "clips/001.mp4"), [1.0], 320)[0], dtype=float)
        source_at_mid = np.asarray(media.frames_at(str(self.source), [2.12], 320)[0], dtype=float)
        self.assertLess(first.mean(), source_mid.mean() * 0.5)
        self.assertLess(np.abs(middle - source_at_mid).mean(), 12)

    def test_silent_render(self):
        silent = self.folder / "silent.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-i", str(self.source), "-an", "-c:v", "copy", str(silent)])
        out = self.folder / "silent_output"
        out.mkdir()
        self.assertFalse(media.render(str(silent), [{"start": .5, "end": 2.5}], out)["audio"])

    @mock.patch("football.models.refine_balls", side_effect=RuntimeError("测试不加载精查模型"))
    @mock.patch("football.models.Reviewer", side_effect=RuntimeError("测试不加载视频模型"))
    @mock.patch("football.models.detect", side_effect=RuntimeError("测试不加载检测模型"))
    def test_rule_pipeline_resume_and_changed_config(self, _detect, _reviewer, _refine):
        out = self.folder / "pipeline"
        cfg = Config(mode="pov", target_seconds=30, window_seconds=8, scan_stride=8)
        report = run(str(self.source), out, cfg)
        self.assertEqual(read_json(out / "status.json")["progress"], 100)
        self.assertEqual(report["reviewed"], 0)
        work = out / "src_001"   # 每个源一个工作子目录
        cached = (work / "signals.json").stat().st_mtime_ns
        second = run(str(self.source), out, cfg)
        self.assertEqual((work / "signals.json").stat().st_mtime_ns, cached)
        self.assertEqual(second["selected"], report["selected"])
        # 只改选段参数：分析阶段缓存保留（events.json 不重写），从选段阶段续跑。
        events_cached = (work / "events.json").stat().st_mtime_ns
        third = run(str(self.source), out, dataclasses.replace(cfg, target_seconds=20))
        self.assertEqual((work / "events.json").stat().st_mtime_ns, events_cached)
        self.assertLessEqual(third["selected_seconds"], 20)
        # 改分析参数：分析阶段作废重跑（signals.json 重新生成），不需要新建任务。
        rerun = run(str(self.source), out, dataclasses.replace(cfg, mode="sideline"))
        self.assertGreater((work / "signals.json").stat().st_mtime_ns, cached)
        self.assertEqual(rerun["mode"], "sideline")
        # 源文件变化仍要求新建任务目录。
        other = self.folder / "other.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-i", str(self.source),
                       "-t", "4", "-c", "copy", str(other)])
        with self.assertRaisesRegex(ValueError, "变化"):
            run(str(other), out, cfg)

    @mock.patch("football.models.refine_balls", side_effect=RuntimeError("测试不加载精查模型"))
    @mock.patch("football.models.Reviewer", side_effect=RuntimeError("测试不加载视频模型"))
    @mock.patch("football.models.detect", side_effect=RuntimeError("测试不加载检测模型"))
    def test_cancel_and_resume_at_stage_boundary(self, _detect, _reviewer, _refine):
        out = self.folder / "cancel"
        out.mkdir()
        flag = out / "cancel.request"
        flag.touch()
        cfg = Config(mode="sideline", target_seconds=30)
        with self.assertRaises(Cancelled):
            run(str(self.source), out, cfg)
        flag.unlink()
        run(str(self.source), out, cfg)
        self.assertIn(read_json(out / "status.json")["state"], {"completed", "empty"})

    def test_variable_frame_timestamps(self):
        source = self.folder / "vfr.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-i", str(self.source),
                       "-vf", "select='if(lt(t,4),not(mod(n,2)),not(mod(n,3)))'", "-fps_mode", "vfr",
                       "-an", "-c:v", "libx264", str(source)])
        sampled = [t for t, frame in media.samples(str(source), fps=25)]
        differences = [round(b - a, 3) for a, b in zip(sampled, sampled[1:])]
        self.assertIn(.08, differences)
        self.assertIn(.12, differences)
        out = self.folder / "vfr_output"
        out.mkdir()
        self.assertTrue(media.render(str(source), [{"start": 2.12, "end": 6.24}], out)["full_decode"])

    def test_http_upload_and_task(self):
        os.environ["FOOTBALL_DATA_DIR"] = str(self.folder / "api")
        from fastapi.testclient import TestClient
        from football.server import app
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.post("/api/jobs").status_code, 403)
            self.assertEqual(client.get("/api/jobs/not-exist/files/run.log").status_code, 404)
            headers = {"X-Football-Client": "local"}
            bad = client.post("/api/jobs", headers=headers, data={"config": '{"target_seconds":-1}'},
                              files={"files": ("x.mp4", b"x")})
            self.assertEqual(bad.status_code, 400)
            cross = client.post("/api/jobs", headers=headers | {"origin": "https://other.example"})
            self.assertEqual(cross.status_code, 403)
            with self.source.open("rb") as handle:
                response = client.post("/api/jobs", headers=headers,
                                       data={"config": '{"mode":"pov","target_seconds":30,"delivery":"1080p",'
                                                       '"review_budget":40,"max_seconds":24,"transitions":false,'
                                                       '"motion_effects":false}'},
                                       files={"files": ("测试.mp4", handle, "video/mp4")})
            self.assertEqual(response.status_code, 200, response.text)
            job_id = response.json()["id"]
            # 新增剪辑选项原样透传到任务配置
            saved = json.loads((self.folder / "api" / job_id / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["delivery"], "1080p")
            self.assertEqual(saved["review_budget"], 40)
            self.assertEqual(saved["max_seconds"], 24)
            self.assertFalse(saved["transitions"])
            self.assertFalse(saved["motion_effects"])
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                job = next(j for j in client.get("/api/jobs").json() if j["id"] == job_id)
                if job["state"] not in {"queued", "running"}:
                    break
                time.sleep(.5)
            self.assertIn(job["state"], {"completed", "empty"}, str(job))
            self.assertEqual(client.get(f"/api/jobs/{job_id}/report").status_code, 200)
            self.assertEqual(client.get(f"/api/jobs/{job_id}/files/request.json").status_code, 404)
            self.assertEqual(client.post(f"/api/jobs/{job_id}/resume", headers=headers).status_code, 409)
            if job["state"] == "completed":
                self.assertEqual(client.get(f"/api/jobs/{job_id}/files/highlight.mp4", headers={"Range": "bytes=0-100"}).status_code, 206)
            # 损坏输入要明确失败，恢复入口可用，不能误报完成。
            broken = client.post("/api/jobs", headers=headers, data={"config": '{}'}, files={"files": ("broken.mp4", b"invalid")}).json()["id"]
            def await_state(expected):
                for _ in range(80):
                    row = next(j for j in client.get("/api/jobs").json() if j["id"] == broken)
                    if row["state"] == expected:
                        return row
                    time.sleep(.1)
                self.fail(str(row))
            await_state("failed")
            self.assertEqual(client.post(f"/api/jobs/{broken}/resume", headers=headers).status_code, 200)
            await_state("failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
