"""Edit the recorded demo: speed up slow waits, burn in captions, export MP4.

Usage:  python demo/edit_demo.py [--target-wait-seconds 8]
Input:  demo/output/raw.webm + demo/output/timeline.json   (from record_demo.py)
Output: demo/output/aegis_ai_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg

OUT = Path(os.getenv("AEGIS_DEMO_OUT", Path(__file__).parent / "output"))
FONT = "C\\:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C\\:/Windows/Fonts/segoeuib.ttf"


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m} min {s:02d} s" if m else f"{s} s"


def build_segments(tl: dict, target: float) -> list[dict]:
    """Alternate normal (1x) and wait (sped-up) segments over the original timeline."""
    segs, cursor = [], 0.0
    for w in sorted(tl["waits"], key=lambda w: w["start"]):
        if w["start"] > cursor:
            segs.append({"start": cursor, "end": w["start"], "speed": 1.0})
        dur = w["end"] - w["start"]
        speed = max(1.0, round(dur / target, 1)) if dur > target * 1.5 else 1.0
        segs.append({"start": w["start"], "end": w["end"], "speed": speed, "label": w["label"], "real": dur})
        cursor = w["end"]
    segs.append({"start": cursor, "end": tl["end"], "speed": 1.0})
    return [s for s in segs if s["end"] - s["start"] > 0.05]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-wait-seconds", type=float, default=8.0,
                    help="how long each slow wait should last in the final video")
    args = ap.parse_args()

    tl = json.loads((OUT / "timeline.json").read_text())
    segs = build_segments(tl, args.target_wait_seconds)

    # Caption text files (avoids filter escaping problems)
    caps = tl["captions"]
    lines = []
    chain = "[0:v]fps=30,setpts=PTS-STARTPTS"
    for i, c in enumerate(caps):
        end = caps[i + 1]["t"] if i + 1 < len(caps) else tl["end"]
        (OUT / f"cap{i}.txt").write_text(c["text"], encoding="utf-8")
        chain += (f",drawtext=fontfile='{FONT}':textfile='cap{i}.txt':expansion=none:fontsize=26:fontcolor=white:"
                  f"box=1:boxcolor=0x111827@0.78:boxborderw=14:x=(w-text_w)/2:y=h-text_h-36:"
                  f"enable='between(t,{c['t']},{end})'")
    lines.append(chain + f",split={len(segs)}" + "".join(f"[s{i}]" for i in range(len(segs))) + ";")

    for i, s in enumerate(segs):
        f = f"[s{i}]trim=start={s['start']}:end={s['end']},setpts=(PTS-STARTPTS)/{s['speed']}"
        if s["speed"] > 1:
            (OUT / f"ff{i}.txt").write_text(f">> {s['speed']:g}x   {s['label']}  (real time {fmt_duration(s['real'])})",
                                           encoding="utf-8")
            f += (f",drawtext=fontfile='{FONT_BOLD}':textfile='ff{i}.txt':expansion=none:fontsize=30:fontcolor=0x111827:"
                  f"box=1:boxcolor=0xfbbf24@0.95:boxborderw=16:x=(w-text_w)/2:y=40")
        lines.append(f + f"[v{i}];")
    lines.append("".join(f"[v{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0,fps=30[out]")
    (OUT / "filter.txt").write_text("\n".join(lines), encoding="utf-8")

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", "raw.webm",
           "-/filter_complex", "filter.txt", "-map", "[out]",
           "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "aegis_ai_demo.mp4"]
    subprocess.run(cmd, cwd=OUT, check=True)

    final = sum((s["end"] - s["start"]) / s["speed"] for s in segs)
    print(f"Original: {fmt_duration(tl['end'])}  ->  Final: {fmt_duration(final)}")
    for s in segs:
        if s["speed"] > 1:
            print(f"  sped up {s['speed']:g}x: {s['label']} ({fmt_duration(s['real'])} -> {fmt_duration(s['real'] / s['speed'])})")
    print(f"Saved {OUT / 'aegis_ai_demo.mp4'}")


if __name__ == "__main__":
    main()
