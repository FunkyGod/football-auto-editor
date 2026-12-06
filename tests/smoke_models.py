"""实际加载本机模型，验证接口和结构化输出，不测足球准确率。"""
from __future__ import annotations
import json
from pathlib import Path
from football import media
from football.models import Reviewer, detect, refine_balls
from football.pipeline import write_json

folder = Path("tmp/model-smoke")
folder.mkdir(parents=True, exist_ok=True)
src = folder / "synthetic.mp4"
media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=5",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)])
rows = detect(str(src), "sideline", 1)
assert len(rows) >= 4, "检测帧数不足"
refined = refine_balls(str(src), [{"id": 1, "start": 0, "end": 4.8, "peak": 2.4}], rows)
assert len(refined) == 3
reviewer = Reviewer()
try:
    event = reviewer.review(str(src), {"start": 0, "end": 4.8}, "sideline", "mixed")
    dense = reviewer.review(str(src), {"start": 0, "end": 4.8}, "pov", "personal", frame_count=16)
    assert len(dense["sample_times"]) == 16
    cache_hits = reviewer.reader.hits
finally:
    reviewer.close()
result = {"detection_samples": len(rows), "original_ball_samples": len(refined), "review": event,
          "dense_review": dense, "cache_hits": cache_hits,
          "meaning": "模型加载、推理、JSON校验通过；不代表足球识别准确率"}
write_json(folder / "result.json", result)
print(json.dumps(result, ensure_ascii=False, indent=2))
