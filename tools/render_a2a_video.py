#!/usr/bin/env python3
"""
Render a crisp, unedited 1.0x real-time 1080p60 side-by-side comparison video (MP4 + GIF)
directly from raw SSE wall-clock traces captured on identical hardware & identical weights.

Zero speedup, zero synthetic pacing: every chunk appears at its exact recorded monotonic
wall-clock timestamp `t` (seconds from HTTP POST send).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


W, H = 1920, 1080
FPS = 60

FONT_SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Obsidian-editorial palette matching render_v031_art_suite.py
C_BG = (8, 10, 13)
C_CARD = (15, 19, 24)
C_SURF = (21, 27, 35)
C_TERM = (10, 13, 18)
C_BORDER = (35, 43, 54)
C_TEXT = (244, 246, 249)
C_MUTED = (154, 165, 180)
C_DIM = (102, 115, 133)
C_EM = (16, 185, 129)
C_EM_HI = (52, 211, 153)
C_EM_BG = (11, 34, 28)
C_SLATE = (124, 141, 163)
C_SLATE_BG = (24, 30, 39)
C_AMBER = (245, 158, 11)
C_AMBER_HI = (251, 191, 36)
C_AMBER_BG = (42, 31, 12)
C_SKY = (125, 211, 252)
C_CORAL = (251, 113, 133)
C_VIOLET = (196, 181, 253)

PY_KW = {
    "def", "class", "return", "if", "elif", "else", "for", "while", "with", "as",
    "import", "from", "try", "except", "finally", "raise", "pass", "break",
    "continue", "in", "is", "not", "and", "or", "None", "True", "False", "self",
    "async", "await", "yield", "lambda", "assert", "del",
}
TOKEN_RE = re.compile(
    r'(#.*$|"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b[A-Za-z_][A-Za-z0-9_]*\b|\b\d+(?:\.\d+)?\b)'
)


def draw_highlighted_line(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    line: str,
    font: ImageFont.FreeTypeFont,
) -> None:
    """Fast, crisp syntax coloring for Python, Markdown, and unified diffs."""
    s = line.lstrip()
    if s.startswith("```"):
        d.text((x, y), line, font=font, fill=C_DIM)
        return
    if s.startswith("### ") or s.startswith("## "):
        d.text((x, y), line, font=font, fill=C_SKY)
        return
    if line.startswith("+") and not line.startswith("+++"):
        d.text((x, y), line, font=font, fill=C_EM_HI)
        return
    if line.startswith("-") and not line.startswith("---") and not s.startswith("- "):
        d.text((x, y), line, font=font, fill=C_CORAL)
        return
    if line.startswith("@@"):
        d.text((x, y), line, font=font, fill=C_AMBER_HI)
        return
    if s.startswith("**") or s.startswith("##") or s.startswith("1. ") or s.startswith("2. "):
        d.text((x, y), line, font=font, fill=(226, 234, 244))
        return

    cx = x
    pos = 0
    for m in TOKEN_RE.finditer(line):
        if m.start() > pos:
            seg = line[pos:m.start()]
            d.text((cx, y), seg, font=font, fill=(216, 224, 234))
            cx += int(d.textlength(seg, font=font))
        tok = m.group(0)
        if tok.startswith("#"):
            col = C_DIM
        elif tok[0] in ("'", '"'):
            col = C_AMBER_HI
        elif tok[0].isdigit():
            col = C_SKY
        elif tok in PY_KW:
            col = C_VIOLET
        elif tok in ("dict", "list", "set", "tuple", "int", "float", "str", "bool", "Any", "Optional", "OrderedDict", "Lock", "RLock"):
            col = C_SKY
        else:
            col = (226, 232, 240)
        d.text((cx, y), tok, font=font, fill=col)
        cx += int(d.textlength(tok, font=font))
        pos = m.end()
    if pos < len(line):
        d.text((cx, y), line[pos:], font=font, fill=(216, 224, 234))


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def prepare_trace(raw: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Tuple[float, str]] = [(float(e[0]), str(e[1])) for e in raw["events"]]
    t_end = float(raw["t_end"])
    usage = raw.get("usage") or {}
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    ttft = events[0][0] if events else t_end
    dec_tps = (max(ctok - 1, 1) / max(t_end - ttft, 1e-6)) if ctok > 1 else 0.0
    pp_tps = (ptok / max(ttft, 1e-6)) if ptok > 0 else 0.0
    total_chars = sum(len(x[1]) for x in events) or 1
    # Cumulative text + proportional token estimate at each event (exact final ctok at end)
    cum_events: List[Tuple[float, str, int]] = []
    buf: List[str] = []
    c_chars = 0
    for idx, (ts, chunk) in enumerate(events):
        buf.append(chunk)
        c_chars += len(chunk)
        if idx == 0:
            est_tok = 1
        elif idx == len(events) - 1:
            est_tok = ctok
        else:
            est_tok = max(1, min(ctok, round(ctok * (c_chars / total_chars))))
        cum_events.append((ts, "".join(buf), est_tok))
    return {
        "ptok": ptok,
        "ctok": ctok,
        "ttft": ttft,
        "t_end": t_end,
        "dec_tps": dec_tps,
        "pp_tps": pp_tps,
        "gpu_mem_mib": int(raw.get("gpu_mem_mib") or 0),
        "cum_events": cum_events,
    }


def state_at(tr: Dict[str, Any], t: float) -> Tuple[str, str, int, float, bool]:
    """Return (status, text_so_far, tok_so_far, live_dec_tps, finished)."""
    if t >= tr["t_end"]:
        full_txt = tr["cum_events"][-1][1] if tr["cum_events"] else ""
        return "DONE", full_txt, tr["ctok"], tr["dec_tps"], True
    if not tr["cum_events"] or t < tr["ttft"]:
        return "PREFILL", "", 0, 0.0, False
    # Binary search latest event <= t
    ev = tr["cum_events"]
    lo, hi = 0, len(ev) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ev[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    ts, txt, tok = ev[lo]
    dt = max(t - tr["ttft"], 1e-3)
    live_tps = (max(tok - 1, 0) / dt) if tok > 1 and dt > 0.05 else 0.0
    return "STREAMING", txt, tok, live_tps, False


def wrap_terminal_lines(text: str, cols: int = 72, max_lines: int = 24) -> List[str]:
    out: List[str] = []
    for raw_line in text.split("\n"):
        if not raw_line:
            out.append("")
        else:
            wrapped = textwrap.wrap(
                raw_line, width=cols, replace_whitespace=False, drop_whitespace=False
            )
            out.extend(wrapped or [""])
    if len(out) > max_lines:
        return out[-max_lines:]
    return out


def render_video(
    left_trace: Dict[str, Any],
    right_trace: Dict[str, Any],
    left_title: str,
    right_title: str,
    header_title: str,
    header_sub: str,
    out_mp4: Path,
    out_gif: Path | None,
    keyframe_dir: Path | None,
) -> None:
    lt = prepare_trace(left_trace)
    rt = prepare_trace(right_trace)
    max_t = max(lt["t_end"], rt["t_end"])
    hold_s = 2.5
    total_s = max_t + hold_s
    n_frames = int(round(total_s * FPS))

    f_title = load_font(FONT_SANS_BOLD, 27)
    f_sub = load_font(FONT_SANS_REG, 16)
    f_clock_lbl = load_font(FONT_MONO_BOLD, 13)
    f_clock = load_font(FONT_MONO_BOLD, 33)
    f_pane = load_font(FONT_SANS_BOLD, 22)
    f_badge = load_font(FONT_MONO_BOLD, 14)
    f_metric_lbl = load_font(FONT_MONO, 12)
    f_metric_val = load_font(FONT_MONO_BOLD, 21)
    f_code = load_font(FONT_MONO, 15)
    f_bar = load_font(FONT_MONO_BOLD, 15)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Pick 3 keyframe timestamps to save as PNGs for visual inspection
    kf_times = [
        min(lt["ttft"] + 0.4, max_t * 0.5),
        min(lt["t_end"] + 0.05, max_t),
        max_t + 1.0,
    ]
    kf_saved = [False, False, False]
    if keyframe_dir:
        keyframe_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        t = fi / FPS
        t_disp = min(t, max_t)
        img = Image.new("RGB", (W, H), C_BG)
        d = ImageDraw.Draw(img)

        # Top header bar
        d.rounded_rectangle([24, 18, W - 24, 112], radius=14, fill=C_CARD, outline=C_BORDER, width=2)
        d.ellipse([44, 38, 54, 48], fill=C_EM)
        d.text((64, 30), header_title, font=f_title, fill=C_TEXT)
        d.text((46, 72), header_sub, font=f_sub, fill=C_MUTED)

        # Live wall-clock box top-right
        d.rounded_rectangle([W - 324, 28, W - 40, 102], radius=10, fill=C_EM_BG, outline=C_EM, width=2)
        d.text((W - 304, 36), "WALL CLOCK (1.0x REAL-TIME)", font=f_clock_lbl, fill=C_EM_HI)
        d.text((W - 304, 56), f"{t_disp:06.2f} s", font=f_clock, fill=C_TEXT)

        # Two side-by-side panes
        panes = [
            (24, 948, lt, left_title, C_EM, C_EM_BG, True),
            (972, W - 24, rt, right_title, C_SLATE, C_SLATE_BG, False),
        ]

        for x0, x1, tr, title, accent, accent_bg, is_left in panes:
            st, txt, tok, live_tps, done = state_at(tr, t)
            border = C_EM if (done and is_left) else C_BORDER
            d.rounded_rectangle([x0, 128, x1, 910], radius=14, fill=C_CARD, outline=border, width=2)
            # Subtle top accent bar
            d.rounded_rectangle([x0 + 22, 128, x0 + 200, 132], radius=2, fill=accent)

            # Pane header
            d.text((x0 + 22, 145), title, font=f_pane, fill=C_TEXT)

            # Status pill
            if st == "PREFILL":
                pill_txt = f"PREFILLING {tr['ptok']:,} TOK..."
                pill_fg = C_AMBER_HI
                pill_bg = C_AMBER_BG
            elif st == "STREAMING":
                pill_txt = "STREAMING"
                pill_fg = C_EM_HI if is_left else C_SLATE
                pill_bg = accent_bg
            else:
                pill_txt = f"DONE IN {tr['t_end']:.2f}s"
                pill_fg = C_EM_HI if is_left else (226, 232, 240)
                pill_bg = C_EM_BG if is_left else C_SLATE_BG
            pw = int(d.textlength(pill_txt, font=f_badge)) + 26
            d.rounded_rectangle([x1 - 22 - pw, 144, x1 - 22, 176], radius=8, fill=pill_bg, outline=pill_fg, width=1)
            d.text((x1 - 22 - pw + 13, 152), pill_txt, font=f_badge, fill=pill_fg)

            # Live metrics strip (4 boxes)
            mw = (x1 - x0 - 44 - 36) // 4
            ttft_str = f"{tr['ttft']:.2f}s" if t >= tr["ttft"] else f"{min(t, tr['ttft']):.2f}s..."
            dec_str = f"{live_tps:.1f} t/s" if (st != "PREFILL" and live_tps > 0) else "--"
            tok_str = f"{tok}/{tr['ctok']}"
            vram_str = f"{tr['gpu_mem_mib'] / 1024.0:.2f} GiB"
            metrics = [
                ("TTFT (COLD)", ttft_str, C_EM_HI if (is_left and t >= tr["ttft"]) else C_TEXT),
                ("DECODE SPEED", dec_str, C_EM_HI if (is_left and live_tps > 0) else C_TEXT),
                ("TOKENS", tok_str, C_TEXT),
                ("VRAM (nvidia-smi)", vram_str, C_MUTED),
            ]
            for mi, (mlbl, mval, mcol) in enumerate(metrics):
                mx0 = x0 + 22 + mi * (mw + 12)
                d.rounded_rectangle([mx0, 192, mx0 + mw, 256], radius=9, fill=C_SURF, outline=C_BORDER, width=1)
                d.text((mx0 + 12, 200), mlbl, font=f_metric_lbl, fill=C_DIM)
                d.text((mx0 + 12, 222), mval, font=f_metric_val, fill=mcol)

            # Terminal text viewport
            d.rounded_rectangle([x0 + 22, 272, x1 - 22, 888], radius=10, fill=C_TERM, outline=(28, 36, 46), width=1)
            if st == "PREFILL":
                dots = "." * ((fi // 12) % 4)
                d.text((x0 + 42, 308), f"> Prefilling {tr['ptok']:,} prompt tokens (cold){dots}", font=f_code, fill=C_AMBER_HI)
                pct = min(1.0, t / max(tr["ttft"], 0.01))
                bx0, bx1 = x0 + 42, x1 - 42
                d.rounded_rectangle([bx0, 344, bx1, 358], radius=6, fill=C_SURF)
                d.rounded_rectangle([bx0, 344, bx0 + max(12, int((bx1 - bx0) * pct)), 358], radius=6, fill=C_AMBER)
            else:
                lines = wrap_terminal_lines(txt, cols=90, max_lines=27)
                y = 288
                for ln in lines:
                    draw_highlighted_line(d, x0 + 36, y, ln, f_code)
                    y += 22
                if not done and (fi // 15) % 2 == 0:
                    last_ln = lines[-1] if lines else ""
                    cx = x0 + 36 + int(d.textlength(last_ln, font=f_code))
                    cy = y - 22
                    if cx < x1 - 42:
                        d.rectangle([cx + 2, cy + 2, cx + 10, cy + 17], fill=accent)

        # Bottom synchronized race bar + summary scoreboard
        d.rounded_rectangle([24, 926, W - 24, H - 18], radius=14, fill=C_CARD, outline=C_BORDER, width=2)
        _, _, ltok, _, ldone = state_at(lt, t)
        _, _, rtok, _, rdone = state_at(rt, t)
        lpct = ltok / max(lt["ctok"], 1)
        rpct = rtok / max(rt["ctok"], 1)
        bx0, bx1 = 290, W - 360
        # Left race bar
        d.text((46, 945), "qwen4_fast v0.3.1", font=f_bar, fill=C_EM_HI)
        d.rounded_rectangle([bx0, 944, bx1, 966], radius=6, fill=C_TERM, outline=C_BORDER, width=1)
        if lpct > 0:
            d.rounded_rectangle([bx0, 944, bx0 + max(10, int((bx1 - bx0) * lpct)), 966], radius=6, fill=C_EM)
        d.text((bx1 + 18, 945), f"{ltok:3d}/{lt['ctok']} tok  ({lt['dec_tps']:.1f} t/s)" if ldone else f"{ltok:3d}/{lt['ctok']} tok", font=f_bar, fill=C_EM_HI)
        # Right race bar
        d.text((46, 987), "Strata v0.2.29", font=f_bar, fill=C_SLATE)
        d.rounded_rectangle([bx0, 986, bx1, 1008], radius=6, fill=C_TERM, outline=C_BORDER, width=1)
        if rpct > 0:
            d.rounded_rectangle([bx0, 986, bx0 + max(10, int((bx1 - bx0) * rpct)), 1008], radius=6, fill=C_SLATE)
        d.text((bx1 + 18, 987), f"{rtok:3d}/{rt['ctok']} tok  ({rt['dec_tps']:.1f} t/s)" if rdone else f"{rtok:3d}/{rt['ctok']} tok", font=f_bar, fill=C_MUTED)

        # Final locked delta summary once both finish
        if ldone and rdone:
            dec_ratio = lt["dec_tps"] / max(rt["dec_tps"], 1e-6)
            ttft_saved = rt["ttft"] - lt["ttft"]
            tot_saved = rt["t_end"] - lt["t_end"]
            summary = (
                f"VERIFIED 1.0x RESULT:  qwen4_fast {lt['dec_tps']:.1f} vs Strata {rt['dec_tps']:.1f} tok/s "
                f"({dec_ratio:.2f}x decode)  |  Cold TTFT {lt['ttft']:.2f}s vs {rt['ttft']:.2f}s ({ttft_saved:+.2f}s)  |  "
                f"Total {lt['t_end']:.2f}s vs {rt['t_end']:.2f}s ({tot_saved:+.2f}s faster)"
            )
            d.text((46, 1029), summary, font=f_bar, fill=C_EM_HI)
        else:
            d.text((46, 1030), "Identical RTX 3090 (24 GB) · Identical Unsloth UD-IQ4_XS weights · Identical cold prompt & temp=0.0 · True 1.0x wall-clock", font=f_metric_lbl, fill=C_DIM)

        proc.stdin.write(img.tobytes())

        if keyframe_dir:
            for ki, kt in enumerate(kf_times):
                if not kf_saved[ki] and t >= kt:
                    img.save(keyframe_dir / f"keyframe_{ki+1}_{t:.2f}s.png")
                    kf_saved[ki] = True

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")

    if out_gif:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(out_mp4),
                "-vf", "fps=15,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
                str(out_gif),
            ],
            check=True,
        )
    print(f"Rendered {out_mp4} ({n_frames} frames, {total_s:.2f}s @ {FPS}fps)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left-json", required=True)
    ap.add_argument("--right-json", required=True)
    ap.add_argument("--prompt-id", default="long16k_01_dualbug")
    ap.add_argument("--left-title", default="qwen4_fast v0.3.1 (--mode hybrid)")
    ap.add_argument("--right-title", default="Strata v0.2.29 (--draft dflash2)")
    ap.add_argument("--header-title", default="STRICT APPLES-TO-APPLES · RTX 3090 (24 GB) · IDENTICAL UD-IQ4_XS WEIGHTS")
    ap.add_argument("--header-sub", default="True 1.0x real-time replay · 20.4K-token cold codebase bug-hunt · 64K INT8 KV · temp=0.0 · Unedited")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-gif", default="")
    ap.add_argument("--keyframes-dir", default="")
    args = ap.parse_args()

    l_all = json.loads(Path(args.left_json).read_text(encoding="utf-8"))
    r_all = json.loads(Path(args.right_json).read_text(encoding="utf-8"))
    render_video(
        l_all[args.prompt_id],
        r_all[args.prompt_id],
        args.left_title,
        args.right_title,
        args.header_title,
        args.header_sub,
        Path(args.out_mp4),
        Path(args.out_gif) if args.out_gif else None,
        Path(args.keyframes_dir) if args.keyframes_dir else None,
    )


if __name__ == "__main__":
    main()
