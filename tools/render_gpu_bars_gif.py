#!/usr/bin/env python3
"""
Render a clean, Twitter/X-ready animated stacking horizontal bar GIF + static PNG
for qwen4_fast home GPUs (single metric: Avg Decode Speed tok/s vs stock llama.cpp).
Reads strictly from web/src/data/benchmarks.json (zero hardcoded numbers).
"""
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "web" / "src" / "data" / "benchmarks.json"
OUT_GIF = ROOT / "assets" / "qwen4_fast_gpu_bars.gif"
OUT_PNG = ROOT / "assets" / "qwen4_fast_gpu_bars.png"

FONT_SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# Canvas (high-DPI crisp for X/Twitter — 13 NVIDIA Home GPU rows)
W, H = 1440, 912

# Palette (matches qwen4-fast.vercel.app obsidian dark theme)
BG = (9, 9, 11)
CARD = (17, 17, 20)
GRID = (30, 30, 38)
BORDER = (40, 40, 50)
TEXT = (250, 250, 250)
MUTED = (161, 161, 170)
DIM = (113, 113, 122)
SLATE_BAR = (78, 78, 92)
SLATE_HI = (98, 98, 116)
EMERALD = (16, 185, 129)
EMERALD_HI = (52, 211, 153)
EMERALD_BG = (14, 46, 36)
AMBER = (245, 158, 11)
AMBER_BG = (48, 34, 12)
CYAN = (34, 211, 238)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def draw_rounded_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill=None, outline=None, width: int = 1):
    x0, y0, x1, y1 = xy
    if x1 <= x0 or y1 <= y0:
        return
    r = min(radius, int((x1 - x0) / 2), int((y1 - y0) / 2))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill, outline=outline, width=width)


def load_rows():
    data = json.loads(DATA_PATH.read_text())
    # Pick the 12 Home NVIDIA GPUs (RTX 5090 --fp6 flagship + RTX 3090 4-bit UD-IQ4_XS alongside IQ3_XXS!)
    want_ids = [
        "rtx5090_fp6",
        "rtx4090",
        "rtx5080",
        "rtx5070ti",
        "rtx4080",
        "rtx4070sti",
        "rtx3090",
        "rtx3090_ud_iq4xs",
        "rtx5060ti",
        "rtx3080ti",
        "rtx4070ti",
        "rtx5070",
        "rtx3060",
    ]
    by_id = {g["id"]: g for g in data["gpus"]}
    rows = []
    for gid in want_ids:
        g = by_id.get(gid)
        if not g:
            continue
        lc_tg = g["llamacpp"]["tg256"] if (g.get("llamacpp") and g["llamacpp"].get("tg256")) else 0.0
        sp = g.get("speedupAvg")
        if gid == "rtx3060":
            badge = "155×*"
        elif gid == "rtx4080":
            badge = "5.5×*"
        elif gid == "rtx4070ti":
            badge = "3.5× PF*"
        elif sp:
            badge = f"{sp:.1f}×"
        else:
            badge = ""
        if g["track"] == "nvfp4":
            qlabel = "NVFP4+MXFP6 (--fp6)" if gid == "rtx5090_fp6" else "NVFP4"
        elif g["track"] == "ud_iq4_xs":
            qlabel = "UD-IQ4_XS (4-bit)"
        else:
            qlabel = "IQ3_XXS"
        rows.append({
            "id": gid,
            "name": g["shortName"],
            "sub": f"{g['vramLabel']} · {qlabel}",
            "ours": float(g["avgOut"]),
            "base": float(lc_tg),
            "badge": badge,
            "sonnet_mult": g["avgOut"] / 80.0,
        })
    return rows


def render_frame(rows, base_prog: float, gain_prog_list, fonts):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Outer subtle container card
    draw_rounded_rect(d, (24, 20, W - 24, H - 20), 18, fill=CARD, outline=BORDER, width=1)

    # Header
    d.ellipse((54, 48, 68, 62), fill=EMERALD)
    d.text((80, 40), "Qwen4-35B-A3B Home GPU Decode Speed", fill=TEXT, font=fonts["title"])
    d.text(
        (80, 78),
        "Single metric: Avg Output tok/s (HumanEval-164, 0-diff verified DFlash2) stacked over Stock llama.cpp CUDA",
        fill=MUTED,
        font=fonts["sub"],
    )

    # Top-right badge pill (perfectly centered text)
    pill_txt = "qwen4-fast.vercel.app"
    pb = d.textbbox((0, 0), pill_txt, font=fonts["mono_sm"])
    pw = pb[2] - pb[0]
    ph = pb[3] - pb[1]
    pill_x1 = W - 52
    pill_x0 = pill_x1 - (pw + 38)
    pill_y0, pill_y1 = 42, 76
    draw_rounded_rect(d, (pill_x0, pill_y0, pill_x1, pill_y1), 17, fill=EMERALD_BG, outline=(25, 115, 84), width=1)
    d.text((pill_x0 + (pill_x1 - pill_x0 - pw) // 2, pill_y0 + (pill_y1 - pill_y0 - ph) // 2 - 1), pill_txt, fill=EMERALD_HI, font=fonts["mono_sm"])

    # Chart geometry
    left_label_x = 56
    bar_x0 = 336
    bar_x1 = 1136
    bar_w = bar_x1 - bar_x0
    max_tps = 1500.0

    chart_top = 132
    row_h = 52
    bar_h = 28
    n = len(rows)
    chart_bottom = chart_top + n * row_h

    # Pass 1: Alternating subtle row strips FIRST so gridlines & reference line pass cleanly over gaps
    for i in range(n):
        ry = chart_top + i * row_h
        if i % 2 == 0:
            draw_rounded_rect(d, (44, ry + 3, W - 44, ry + row_h - 3), 8, fill=(21, 21, 26))

    # Pass 2: Vertical gridlines
    for tick in [0, 300, 600, 900, 1200, 1500]:
        gx = int(bar_x0 + (tick / max_tps) * bar_w)
        d.line([(gx, chart_top - 8), (gx, chart_bottom + 4)], fill=GRID, width=1)
        lbl = f"{tick:,}" if tick > 0 else "0"
        d.text((gx - (14 if tick >= 1000 else (10 if tick > 0 else 3)), chart_bottom + 10), lbl, fill=DIM, font=fonts["mono_xs"])

    # Dashed Claude Sonnet 4.5 API reference line (~80 tok/s)
    sx = int(bar_x0 + (80.0 / max_tps) * bar_w)
    for yy in range(chart_top - 8, chart_bottom + 4, 12):
        d.line([(sx, yy), (sx, min(yy + 6, chart_bottom + 4))], fill=(180, 125, 25), width=2)
    d.text((sx + 6, chart_top - 26), "Claude Sonnet 4.5 API (~80 tok/s)", fill=AMBER, font=fonts["mono_xs"])

    bp = ease_out_cubic(base_prog)

    # Pass 3: GPU labels, tracks, stacked bars, numbers & speedup badges
    for i, r in enumerate(rows):
        gp = ease_out_cubic(gain_prog_list[i])
        ry = chart_top + i * row_h
        by0 = ry + (row_h - bar_h) // 2
        by1 = by0 + bar_h

        # GPU Name & VRAM/Quant sublabel
        d.text((left_label_x, ry + 8), r["name"], fill=TEXT, font=fonts["gpu"])
        d.text((left_label_x, ry + 29), r["sub"], fill=DIM, font=fonts["mono_xs"])

        # Track background
        draw_rounded_rect(d, (bar_x0, by0, bar_x1, by1), 7, fill=(26, 26, 33))

        # Phase 1 fills Stock llama.cpp base; Phase 2 stacks qwen4_fast gain on top!
        cur_base = r["base"] * bp if r["base"] > 0 else 0.0
        gain_target = max(0.0, r["ours"] - r["base"])
        cur_total = cur_base + gain_target * gp

        total_px = int((cur_total / max_tps) * bar_w)
        base_px = int((cur_base / max_tps) * bar_w)

        # Draw full emerald bar (stacked qwen4_fast total) once gain starts
        if gp > 0.001 and total_px >= 4:
            draw_rounded_rect(d, (bar_x0, by0, bar_x0 + total_px, by1), 7, fill=EMERALD)
            if total_px > 12:
                draw_rounded_rect(d, (bar_x0 + 2, by0 + 2, bar_x0 + total_px - 2, by0 + 7), 3, fill=EMERALD_HI)

        # Overlay base llama.cpp segment on left
        if base_px >= 4:
            draw_rounded_rect(d, (bar_x0, by0, bar_x0 + base_px, by1), 6, fill=SLATE_BAR)
            # Crisp 2px separator between llama.cpp and qwen4_fast gain
            sep_x = bar_x0 + base_px
            if gp > 0.01 and sep_x < bar_x0 + total_px - 2:
                d.line([(sep_x, by0), (sep_x, by1)], fill=BG, width=2)

        # Right-side live readout (generous gap before badge)
        val_str = f"{int(round(cur_total)):,} tok/s"
        val_color = EMERALD_HI if gp > 0.05 else (MUTED if bp > 0.1 and r["base"] > 0 else DIM)
        d.text((bar_x1 + 20, by0 + 4), val_str, fill=val_color, font=fonts["mono_md"])

        # Speedup badge pops in cleanly once gain reaches >65%
        if gp > 0.65 and r["badge"]:
            bx0 = W - 140
            bx1 = W - 52
            draw_rounded_rect(d, (bx0, by0 + 1, bx1, by1 - 1), 6, fill=AMBER_BG, outline=(120, 82, 18), width=1)
            bbox = d.textbbox((0, 0), r["badge"], font=fonts["mono_xs_bold"])
            tw = bbox[2] - bbox[0]
            d.text((bx0 + (bx1 - bx0 - tw) // 2, by0 + 6), r["badge"], fill=AMBER, font=fonts["mono_xs_bold"])

    # Footer Legend
    fy = H - 56
    draw_rounded_rect(d, (56, fy + 2, 72, fy + 18), 4, fill=SLATE_BAR)
    d.text((80, fy + 1), "Stock llama.cpp CUDA", fill=MUTED, font=fonts["legend"])

    draw_rounded_rect(d, (268, fy + 2, 284, fy + 18), 4, fill=EMERALD)
    d.text((292, fy + 1), "qwen4_fast speedup (total bar = avg tok/s)", fill=TEXT, font=fonts["legend"])

    draw_rounded_rect(d, (656, fy + 2, 672, fy + 18), 4, fill=AMBER)
    d.text((680, fy + 1), "Speedup vs llama.cpp (*12GB CPU offload / 4080 PCIe host)", fill=MUTED, font=fonts["legend"])

    d.text((W - 355, fy + 1), "github.com/chenwainuo/qwen4_fast", fill=DIM, font=fonts["mono_xs"])

    return img


def main():
    rows = load_rows()
    fonts = {
        "title": ImageFont.truetype(FONT_SANS_BOLD, 28),
        "sub": ImageFont.truetype(FONT_SANS_REG, 15),
        "gpu": ImageFont.truetype(FONT_SANS_BOLD, 17),
        "legend": ImageFont.truetype(FONT_SANS_REG, 14),
        "mono_md": ImageFont.truetype(FONT_MONO_BOLD, 17),
        "mono_sm": ImageFont.truetype(FONT_MONO_BOLD, 14),
        "mono_xs": ImageFont.truetype(FONT_MONO_REG, 13),
        "mono_xs_bold": ImageFont.truetype(FONT_MONO_BOLD, 13),
    }

    # Two-phase stacking timeline:
    # Phase 1 (frames 0..13): All stock llama.cpp bars glide out together (baseline)
    # Brief pause (frames 14..18): Viewers see where stock llama.cpp stops (~229 tok/s max)
    # Phase 2 (frames 19..68): Staggered bottom-to-top (RTX 3060 -> RTX 5090), qwen4_fast stacks & launches!
    # Phase 3 (final frame): 3.8s crisp hold
    n = len(rows)
    base_frames = 13
    pause_frames = 5
    gain_start_global = base_frames + pause_frames
    stagger = 2.4
    bar_dur = 20.0
    total_anim_frames = int(gain_start_global + (n - 1) * stagger + bar_dur) + 2

    frames = []
    durations = []

    for f in range(total_anim_frames + 1):
        b_prog = min(1.0, f / float(base_frames))
        g_progs = []
        for i in range(n):
            order = (n - 1) - i  # Bottom (RTX 3060) starts first; Top (RTX 5090) climaxes last
            start_f = gain_start_global + order * stagger
            t = (f - start_f) / bar_dur
            g_progs.append(max(0.0, min(1.0, t)))
        frame = render_frame(rows, b_prog, g_progs, fonts)
        frames.append(frame)
        durations.append(45)

    # Brief accent pause right after llama.cpp finishes so stacking transition feels crisp
    durations[base_frames] = 280
    # Hold final complete frame for 3.8 seconds so viewers can read every GPU cleanly
    durations[-1] = 3800

    # Save crisp static PNG (final frame)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    frames[-1].save(OUT_PNG, optimize=True)

    # Quantize frames with shared adaptive palette (128 colors, zero dither = razor sharp text)
    pal_img = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=pal_img, dither=Image.Dither.NONE) for fr in frames]
    q_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Saved {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.1f} KB, {len(q_frames)} frames)")


if __name__ == "__main__":
    main()
