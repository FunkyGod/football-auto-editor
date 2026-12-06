from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from .pipeline import Cancelled, Config, read_json, run, write_json


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="本地足球集锦")
    parser.add_argument("--input", required=True, nargs="+",
                        help="一个或多个视频；多个时按给定顺序合并成一个集锦")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=["auto", "sideline", "pov"], default="auto")
    parser.add_argument("--target", type=float, default=120)
    parser.add_argument("--delivery", choices=["auto", "source", "1080p", "4k"], default="auto")
    parser.add_argument("--encoder", choices=["auto", "x264", "nvenc"], default="auto")
    parser.add_argument("--mezzanine", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--review-budget", type=int, default=60)
    parser.add_argument("--no-quality", action="store_true")
    parser.add_argument("--no-transitions", action="store_true")
    parser.add_argument("--no-motion", action="store_true")
    parser.add_argument("--bgm", help="背景音乐文件；会循环到成片长度并压低音量")
    parser.add_argument("--title", help="片头标题；留空则不加片头尾卡")
    args = parser.parse_args()
    folder = Path(args.out).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if args.config:
            raw = read_json(Path(args.config))
            allowed = set(Config.__dataclass_fields__)
            cfg = Config(**{k: v for k, v in raw.items() if k in allowed})
        else:
            cfg = Config(mode=args.mode, target_seconds=args.target, delivery=args.delivery,
                         encoder=args.encoder, mezzanine=args.mezzanine, review_budget=args.review_budget,
                         quality_check=not args.no_quality, transitions=not args.no_transitions,
                         motion_effects=not args.no_motion,
                         bgm=args.bgm or "", title=args.title or "")
        sources = args.input if isinstance(args.input, list) else [args.input]
        report = run(sources, folder, cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except BaseException as exc:
        state = "cancelled" if isinstance(exc, (Cancelled, KeyboardInterrupt)) else "failed"
        write_json(folder / "status.json", {"state": state, "stage": "stopped", "progress": 0,
                                           "message": str(exc), "updated": time.time()})
        traceback.print_exc()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
