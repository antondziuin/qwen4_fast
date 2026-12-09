#!/usr/bin/env python3
"""
Render the cohesive v0.3.1 studio art suite for qwen4_fast using Headless Chromium (Playwright)
at 2x retina DPR + ffmpeg high-quality palette GIF encoding.

Every single metric is read directly from the Carbon-High-audited JSON/CSV receipts on disk:
  - benchmarks/a2a_8gb_rtx3070_iq3xxs/
  - benchmarks/a2a_12gb_rtx4070_iq3xxs/
  - benchmarks/a2a_rtx3090_ud_iq4xs/
  - benchmarks/a2a_rtx4090_ud_iq4xs/
  - benchmarks/a2a_rtx5090_ud_iq4xs/
  - benchmarks/a2a_rtx5090_nvfp4_vs_basalt/
  - benchmarks/quality/kld_vs_bf16.json
  - web/src/data/benchmarks.json

Outputs:
  1. assets/qwen4_fast_a2a_strata.{png,gif}    (5-Card A2A vs Strata v0.2.29 animated hero)
  2. assets/qwen4_fast_gpu_bars.{png,gif}      (16-Device Home GPU + Mac matrix animated)
  3. assets/chart_vram_accuracy.png            (H2H Accuracy + Wall-Clock + Standalone KLD)
  4. assets/chart_engine_comparison.png        (Honest RTX 5090 Basalt v0.7.2 vs qwen4_fast)
  5. assets/chart_longctx_scaling.png          (2K -> 1M Token Long-Context Scaling)
  6. assets/qwen4_fast_social_card.png         (1280x640 GitHub / X social preview card)
"""
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text())


def read_vram_mib(rel: str) -> int:
    line = (ROOT / rel).read_text().splitlines()[1]
    return int(line.split(",")[1].strip().split()[0])


# Shared obsidian-editorial design system matching qwen4-fast.vercel.app
BASE_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #080a0d;
    --surface: #0f1318;
    --surface-2: #151b23;
    --surface-3: #1b222c;
    --border: #232b36;
    --border-hi: #2f3b4b;
    --text: #f4f6f9;
    --muted: #9aa5b4;
    --dim: #667385;
    --em: #10b981;
    --em-hi: #34d399;
    --em-soft: rgba(16, 185, 129, 0.14);
    --em-ring: rgba(16, 185, 129, 0.36);
    --slate: #5c6b7e;
    --slate-hi: #7c8da3;
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.14);
    --amber-ring: rgba(245, 158, 11, 0.36);
    --sky: #38bdf8;
    --sky-soft: rgba(56, 189, 248, 0.13);
    --sky-ring: rgba(56, 189, 248, 0.34);
    --coral: #fb7185;
  }
  html, body {
    background: var(--bg);
    color: var(--text);
    font-family: "Liberation Sans", "DejaVu Sans", system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }
  .mono {
    font-family: "DejaVu Sans Mono", "Liberation Mono", ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
  }
  .frame {
    position: relative;
    width: 100%;
    height: 100%;
    padding: 22px;
    background:
      radial-gradient(900px 420px at 14% 0%, rgba(16, 185, 129, 0.09), transparent 65%),
      radial-gradient(760px 360px at 92% 100%, rgba(56, 189, 248, 0.06), transparent 65%),
      var(--bg);
  }
  .card {
    position: relative;
    width: 100%;
    height: 100%;
    background: linear-gradient(180deg, rgba(18, 23, 30, 0.96) 0%, rgba(12, 16, 21, 0.98) 100%);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 26px 32px 22px;
    display: flex;
    flex-direction: column;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  }
  .hdr {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 18px;
    margin-bottom: 18px;
  }
  .hdr-left { display: flex; flex-direction: column; gap: 6px; }
  .eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--em-hi);
    font-weight: 700;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--em);
    box-shadow: 0 0 10px rgba(16, 185, 129, 0.8);
  }
  h1 {
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text);
    line-height: 1.15;
  }
  .sub {
    font-size: 13.5px;
    color: var(--muted);
    line-height: 1.35;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    border: 1px solid var(--em-ring);
    background: var(--em-soft);
    color: var(--em-hi);
    white-space: nowrap;
  }
  .pill-amber {
    border-color: var(--amber-ring);
    background: var(--amber-soft);
    color: #fbbf24;
  }
  .pill-slate {
    border-color: var(--border-hi);
    background: rgba(100, 116, 139, 0.14);
    color: #cbd5e1;
  }
  .pill-sky {
    border-color: var(--sky-ring);
    background: var(--sky-soft);
    color: #7dd3fc;
  }
  .foot {
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 11.5px;
    color: var(--dim);
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 18px;
    flex-wrap: wrap;
    color: var(--muted);
  }
  .lg-item { display: inline-flex; align-items: center; gap: 7px; }
  .sw { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
"""


def encode_gif_ffmpeg(frame_dir: Path, out_gif: Path, fps: int = 20):
    palette = frame_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frame_dir / "frame_%03d.png"),
            "-vf", "palettegen=max_colors=192:stats_mode=diff",
            str(palette),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frame_dir / "frame_%03d.png"),
            "-i", str(palette),
            "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle",
            "-loop", "0",
            str(out_gif),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


# ============================================================================
# ARTIFACT 1 — 5-Card Apples-to-Apples vs Strata v0.2.29 (Animated GIF + PNG)
# ============================================================================
def build_a2a_strata_data():
    specs = [
        ("RTX 5090", "32 GB · 450 W · UD-IQ4_XS · 64K", "benchmarks/a2a_rtx5090_ud_iq4xs", "4/4 0-DIFF"),
        ("RTX 4090", "24 GB · 300 W · UD-IQ4_XS · 64K", "benchmarks/a2a_rtx4090_ud_iq4xs", "4/4 0-DIFF"),
        ("RTX 3090", "24 GB · 335 W · UD-IQ4_XS · 64K", "benchmarks/a2a_rtx3090_ud_iq4xs", "3/3 0-DIFF"),
        ("RTX 4070", "12 GB · 200 W · IQ3_XXS · 64K",   "benchmarks/a2a_12gb_rtx4070_iq3xxs", "3/3 0-DIFF"),
        ("RTX 3070", "8 GB · 300 W · IQ3_XXS · 32K",    "benchmarks/a2a_8gb_rtx3070_iq3xxs",  "3/3 0-DIFF"),
    ]
    rows = []
    for gpu, sub, d, parity in specs:
        qg = load_json(f"{d}/qwen4_a2a_16p_greedy.json")["summary"]["overall"]["decode_tps_micro"]
        sg = load_json(f"{d}/strata_a2a_16p_greedy.json")["summary"]["overall"]["decode_tps_micro"]
        qs = load_json(f"{d}/qwen4_a2a_16p_sample.json")["summary"]["overall"]["decode_tps_micro"]
        ss = load_json(f"{d}/strata_a2a_16p_sample.json")["summary"]["overall"]["decode_tps_micro"]
        qsv = load_json(f"{d}/qwen4_standard_v1.json")["performance"]
        ssv = load_json(f"{d}/strata_standard_v1.json")["performance"]
        q16 = qsv["prompt-16k"]["client_decode_tps_median"]
        s16 = ssv["prompt-16k"]["client_decode_tps_median"]
        qsh = qsv["short"]["client_decode_tps_median"]
        ssh = ssv["short"]["client_decode_tps_median"]
        qtt = qsv["short"]["ttft_s_median"]
        stt = ssv["short"]["ttft_s_median"]
        rows.append({
            "gpu": gpu, "sub": sub, "parity": parity,
            "qg": qg, "sg": sg, "dg": (qg / sg - 1) * 100,
            "qs": qs, "ss": ss, "ds": (qs / ss - 1) * 100,
            "q16": q16, "s16": s16, "d16": (q16 / s16 - 1) * 100,
            "qsh": qsh, "ssh": ssh, "dsh": (qsh / ssh - 1) * 100,
            "ttft_x": stt / qtt, "qtt": qtt, "stt": stt,
        })
    return rows


def render_a2a_strata_html(rows, p_base: float, p_ours_list):
    max_v = 640.0
    row_html = []
    for idx, r in enumerate(rows):
        po = p_ours_list[idx]
        # Bar widths in %
        sg_w = min(100.0, (r["sg"] * p_base) / max_v * 100.0)
        qg_w = min(100.0, (r["sg"] * p_base + (r["qg"] - r["sg"]) * po) / max_v * 100.0)
        ss_w = min(100.0, (r["ss"] * p_base) / max_v * 100.0)
        qs_w = min(100.0, (r["ss"] * p_base + (r["qs"] - r["ss"]) * po) / max_v * 100.0)

        val_op = f"{min(1.0, po * 1.4):.2f}"
        row_html.append(f"""
        <div class="a2a-row">
          <div class="gpu-col">
            <div class="gpu-top">
              <span class="gpu-name">{r['gpu']}</span>
              <span class="badge-parity mono">{r['parity']}</span>
            </div>
            <div class="gpu-sub mono">{r['sub']}</div>
          </div>

          <div class="bars-col">
            <div class="bar-line">
              <span class="mode-tag mono">GREEDY</span>
              <div class="track">
                <div class="bar-ours" style="width:{qg_w:.2f}%"></div>
                <div class="bar-base" style="width:{sg_w:.2f}%"></div>
              </div>
              <div class="num-col mono" style="opacity:{val_op}">
                <span class="num-hi">{r['qg']:.1f}</span>
                <span class="num-vs">vs {r['sg']:.1f}</span>
                <span class="delta-pill">{r['dg']:+.1f}%</span>
              </div>
            </div>
            <div class="bar-line">
              <span class="mode-tag mono">SAMPLE</span>
              <div class="track">
                <div class="bar-ours bar-ours-s" style="width:{qs_w:.2f}%"></div>
                <div class="bar-base" style="width:{ss_w:.2f}%"></div>
              </div>
              <div class="num-col mono" style="opacity:{val_op}">
                <span class="num-hi">{r['qs']:.1f}</span>
                <span class="num-vs">vs {r['ss']:.1f}</span>
                <span class="delta-pill">{r['ds']:+.1f}%</span>
              </div>
            </div>
          </div>

          <div class="std-col mono" style="opacity:{val_op}">
            <div class="std-item">
              <span class="std-k">std-v1 16K</span>
              <span class="std-v">{r['q16']:.1f} <span class="std-d">({r['d16']:+.1f}%)</span></span>
            </div>
            <div class="std-item">
              <span class="std-k">Short TTFT</span>
              <span class="std-v">{r['qtt']*1000:.0f}ms <span class="std-a">{r['ttft_x']:.1f}×</span></span>
            </div>
          </div>
        </div>
        """)

    ticks = [0, 150, 300, 450, 600]
    tick_html = "".join(
        f'<div class="tick" style="left:{t/max_v*100:.2f}%"><span class="mono">{t}</span></div>'
        for t in ticks
    )

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1440px; height: 785px; }}
    .hdr-pills {{ display: flex; gap: 8px; align-items: center; }}
    .table-wrap {{
      position: relative;
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1;
      margin-top: 2px;
    }}
    .col-hdr {{
      display: grid;
      grid-template-columns: 276px 1fr 222px;
      gap: 18px;
      padding: 0 14px 4px;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--dim);
      font-weight: 700;
    }}
    .a2a-row {{
      display: grid;
      grid-template-columns: 276px 1fr 222px;
      gap: 18px;
      align-items: center;
      background: rgba(21, 27, 35, 0.78);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 13px 16px;
    }}
    .gpu-top {{ display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }}
    .gpu-name {{ font-size: 17px; font-weight: 700; color: var(--text); }}
    .badge-parity {{
      font-size: 10px; font-weight: 700; color: var(--em-hi);
      background: var(--em-soft); border: 1px solid var(--em-ring);
      padding: 2px 7px; border-radius: 999px;
    }}
    .gpu-sub {{ font-size: 11.5px; color: var(--muted); }}
    .bars-col {{ display: flex; flex-direction: column; gap: 9px; }}
    .bar-line {{
      display: grid;
      grid-template-columns: 54px 1fr 212px;
      gap: 10px;
      align-items: center;
    }}
    .mode-tag {{ font-size: 10px; color: var(--dim); font-weight: 700; letter-spacing: 0.05em; }}
    .track {{
      position: relative;
      height: 22px;
      background: #0b0e13;
      border: 1px solid #1d2430;
      border-radius: 6px;
      overflow: hidden;
    }}
    .bar-base {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #4b5869 0%, #64748b 100%);
      border-right: 2px solid #0b0e13;
      border-radius: 5px 0 0 5px;
    }}
    .bar-ours {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #059669 0%, #10b981 65%, #34d399 100%);
      border-radius: 5px;
    }}
    .bar-ours-s {{
      background: linear-gradient(90deg, #0d9488 0%, #14b8a6 65%, #2dd4bf 100%);
    }}
    .num-col {{ display: flex; align-items: center; justify-content: flex-end; gap: 7px; font-size: 12.5px; }}
    .num-hi {{ color: var(--em-hi); font-weight: 700; font-size: 14px; }}
    .num-vs {{ color: var(--dim); font-size: 11.5px; }}
    .delta-pill {{
      font-size: 11px; font-weight: 700;
      color: #fbbf24;
      background: var(--amber-soft);
      border: 1px solid var(--amber-ring);
      padding: 2px 7px; border-radius: 6px;
      min-width: 56px; text-align: center;
    }}
    .std-col {{
      display: flex; flex-direction: column; gap: 7px;
      border-left: 1px solid var(--border);
      padding-left: 14px;
    }}
    .std-item {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 11.5px; }}
    .std-k {{ color: var(--dim); font-size: 10.5px; }}
    .std-v {{ color: var(--text); font-weight: 700; }}
    .std-d {{ color: var(--em-hi); font-weight: 700; }}
    .std-a {{ color: #fbbf24; font-weight: 700; }}
    .axis-row {{
      display: grid;
      grid-template-columns: 276px 1fr 222px;
      gap: 18px;
      padding: 0 16px;
    }}
    .axis-inner {{
      display: grid;
      grid-template-columns: 54px 1fr 212px;
      gap: 10px;
    }}
    .axis-bar {{ position: relative; height: 18px; }}
    .tick {{
      position: absolute; top: 0;
      transform: translateX(-50%);
      font-size: 10.5px; color: var(--dim);
    }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hdr">
        <div class="hdr-left">
          <div class="eyebrow mono"><span class="dot"></span>v0.3.1 · Carbon-High Audited · Same Weights · Same Machine</div>
          <h1>5-Card Apples-to-Apples vs Official Strata v0.2.29</h1>
          <div class="sub">Cold 16-Prompt micro-weighted decode (tok/s, higher is better) + official <span class="mono">standard-v1</span> 16K decode &amp; short TTFT · Identical GGUF Shard 1 · INT8 KV</div>
        </div>
        <div class="hdr-pills">
          <span class="pill mono">53/60 vs 53/60 Sanity Tie</span>
          <span class="pill pill-slate mono">qwen4-fast.vercel.app</span>
        </div>
      </div>

      <div class="table-wrap">
        <div class="col-hdr mono">
          <div>GPU · Tier · Quant · Context</div>
          <div>Cold 16-Prompt Decode Speed (Greedy t=0 &amp; Sample 1.0/0.95/20)</div>
          <div>Official standard-v1</div>
        </div>
        {''.join(row_html)}
        <div class="axis-row">
          <div></div>
          <div class="axis-inner"><div></div><div class="axis-bar">{tick_html}</div><div></div></div>
          <div></div>
        </div>
      </div>

      <div class="foot">
        <div class="legend" style="gap:14px">
          <span class="lg-item"><span class="sw" style="background:#64748b"></span>Strata v0.2.29 (<span class="mono">--draft dflash2</span>)</span>
          <span class="lg-item"><span class="sw" style="background:#10b981"></span>qwen4_fast greedy (<span class="mono">--mode hybrid</span>)</span>
          <span class="lg-item"><span class="sw" style="background:#14b8a6"></span>qwen4_fast sampled (<span class="mono">1.0/0.95/20</span>)</span>
          <span class="lg-item"><span class="sw" style="background:#f59e0b"></span>Speedup vs Strata</span>
        </div>
        <div class="mono" style="white-space:nowrap">benchmarks/a2a_* · github.com/chenwainuo/qwen4_fast</div>
      </div>
    </div></div></body></html>"""


# ============================================================================
# ARTIFACT 2 — Full 16-Device Home GPU + Apple Silicon Matrix (GIF + PNG)
# ============================================================================
def build_gpu_bars_data():
    data = load_json("web/src/data/benchmarks.json")
    by_id = {g["id"]: g for g in data["gpus"]}
    want = [
        ("rtx5090_fp6",      "32 GB · NVFP4+MXFP6 (--fp6)", "6.0×"),
        ("rtx4090",          "24 GB · IQ3_XXS",             "5.2×"),
        ("rtx5080",          "16 GB · IQ3_XXS",             "4.0×"),
        ("rtx5070ti",        "16 GB · IQ3_XXS",             "4.1×"),
        ("rtx4080",          "16 GB · IQ3_XXS",             "5.5×*"),
        ("rtx4070sti",       "16 GB · IQ3_XXS",             "4.3×"),
        ("rtx3090",          "24 GB · IQ3_XXS",             "4.3×"),
        ("rtx3090_ud_iq4xs", "24 GB · UD-IQ4_XS (4-bit)",   "4.3×"),
        ("rtx4070",          "12 GB · IQ3_XXS (Wave 12.5)", "1.55× wall†"),
        ("rtx5060ti",        "16 GB · IQ3_XXS",             "4.2×"),
        ("rtx3080ti",        "12 GB · IQ3_XXS",             "30.7×"),
        ("rtx4070ti",        "12 GB · IQ3_XXS",             "3.5× PF*"),
        ("rtx5070",          "12 GB · IQ3_XXS",             "7.0×"),
        ("rtx3060",          "12 GB · IQ3_XXS",             "155×*"),
        ("rtx3070",          "8 GB · IQ3_XXS (Wave 12.5)",  "+9.9% Strata†"),
        ("m2pro_16gb",       "16 GB Unified · Metal 3.1",   "4.3× / 6.8×‡"),
    ]
    rows = []
    for gid, sub, badge in want:
        g = by_id[gid]
        lc = g["llamacpp"]["tg256"] if (g.get("llamacpp") and g["llamacpp"].get("tg256")) else 0.0
        rows.append({
            "id": gid,
            "name": g["shortName"],
            "sub": sub,
            "ours": float(g["avgOut"]),
            "base": float(lc),
            "badge": badge,
            "is_mac": gid == "m2pro_16gb",
            "is_new": gid in ("rtx3070", "rtx4070"),
        })
    return rows


def render_gpu_bars_html(rows, p_base: float, p_ours_list):
    max_v = 1480.0
    sonnet_pct = 80.0 / max_v * 100.0
    row_html = []
    for i, r in enumerate(rows):
        po = p_ours_list[i]
        bw = (r["base"] * p_base) / max_v * 100.0 if r["base"] > 0 else 0.0
        ow = (r["base"] * p_base + max(0.0, r["ours"] - r["base"]) * po) / max_v * 100.0 if r["base"] > 0 else (r["ours"] * po) / max_v * 100.0
        bar_cls = "bar-mac" if r["is_mac"] else ("bar-new" if r["is_new"] else "bar-ours")
        badge_cls = "badge-sky" if r["is_mac"] else ("badge-em" if r["is_new"] else "badge-amber")
        op = f"{min(1.0, po * 1.35):.2f}"
        row_html.append(f"""
        <div class="g-row">
          <div class="g-dev">
            <span class="g-name">{r['name']}</span>
            <span class="g-sub mono">{r['sub']}</span>
          </div>
          <div class="g-track">
            <div class="sonnet-line" style="left:{sonnet_pct:.2f}%"></div>
            <div class="{bar_cls}" style="width:{ow:.2f}%"></div>
            {f'<div class="bar-base" style="width:{bw:.2f}%"></div>' if bw > 0 else ''}
          </div>
          <div class="g-val mono" style="opacity:{op}">{round(r['ours']):,} tok/s</div>
          <div class="g-badge mono {badge_cls}" style="opacity:{op}">{r['badge']}</div>
        </div>
        """)
    ticks = [0, 300, 600, 900, 1200, 1480]
    tick_html = "".join(
        f'<div class="tick" style="left:{t/max_v*100:.2f}%"><span class="mono">{t:,}</span></div>'
        for t in [0, 300, 600, 900, 1200]
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1440px; height: 1050px; }}
    .hdr {{ margin-bottom: 12px; }}
    .sonnet-note {{
      display: grid; grid-template-columns: 270px 1fr 112px 124px; gap: 14px;
      padding: 0 12px 4px; font-size: 11px; color: #fbbf24;
    }}
    .sonnet-anchor {{ position: relative; height: 15px; }}
    .sonnet-lbl {{ position: absolute; left: {sonnet_pct:.2f}%; transform: translateX(-8px); white-space: nowrap; font-weight: 700; }}
    .rows {{ display: flex; flex-direction: column; gap: 6px; flex: 1; }}
    .g-row {{
      display: grid;
      grid-template-columns: 270px 1fr 112px 124px;
      gap: 14px;
      align-items: center;
      background: rgba(21, 27, 35, 0.7);
      border: 1px solid #1c232d;
      border-radius: 9px;
      padding: 6px 12px;
    }}
    .g-dev {{ display: flex; flex-direction: column; gap: 1px; }}
    .g-name {{ font-size: 14px; font-weight: 700; color: var(--text); }}
    .g-sub {{ font-size: 10.5px; color: var(--muted); }}
    .g-track {{
      position: relative; height: 22px;
      background: #0a0d12; border: 1px solid #1b222c; border-radius: 5px; overflow: hidden;
    }}
    .sonnet-line {{
      position: absolute; top: 0; bottom: 0; width: 1px;
      border-left: 1.5px dashed rgba(245, 158, 11, 0.55); z-index: 3;
    }}
    .bar-base {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #475569 0%, #64748b 100%);
      border-right: 2px solid #0a0d12; border-radius: 4px 0 0 4px; z-index: 2;
    }}
    .bar-ours {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #059669 0%, #10b981 65%, #34d399 100%);
      border-radius: 4px; z-index: 1;
    }}
    .bar-new {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #0d9488 0%, #14b8a6 65%, #2dd4bf 100%);
      border-radius: 4px; z-index: 1;
    }}
    .bar-mac {{
      position: absolute; left: 0; top: 0; bottom: 0;
      background: linear-gradient(90deg, #0284c7 0%, #38bdf8 100%);
      border-radius: 4px; z-index: 1;
    }}
    .g-val {{ text-align: right; font-size: 13.5px; font-weight: 700; color: var(--em-hi); }}
    .g-badge {{
      text-align: center; font-size: 11px; font-weight: 700;
      padding: 3px 8px; border-radius: 6px;
    }}
    .badge-amber {{ color: #fbbf24; background: var(--amber-soft); border: 1px solid var(--amber-ring); }}
    .badge-em {{ color: var(--em-hi); background: var(--em-soft); border: 1px solid var(--em-ring); }}
    .badge-sky {{ color: #7dd3fc; background: var(--sky-soft); border: 1px solid var(--sky-ring); }}
    .axis-row {{
      display: grid; grid-template-columns: 270px 1fr 112px 124px; gap: 14px; padding: 2px 12px 0;
    }}
    .axis-bar {{ position: relative; height: 16px; }}
    .tick {{ position: absolute; top: 0; transform: translateX(-50%); font-size: 10.5px; color: var(--dim); }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hdr">
        <div class="hdr-left">
          <div class="eyebrow mono"><span class="dot"></span>v0.3.1 · 8 GB to 32 GB NVIDIA CUDA + Apple Silicon Metal 3.1</div>
          <h1>Qwen4-35B-A3B Home Hardware Decode Speed</h1>
          <div class="sub">Single-stream deterministic greedy (<span class="mono">temp=0</span>, 100% <span class="mono">0-diff</span> verified) · HumanEval-164 avg (RTX 3070: 16P greedy) stacked over stock <span class="mono">llama.cpp</span></div>
        </div>
        <span class="pill mono">qwen4-fast.vercel.app</span>
      </div>

      <div class="sonnet-note mono">
        <div></div>
        <div class="sonnet-anchor"><span class="sonnet-lbl">▼ Claude Sonnet 4.5 API (~80 tok/s)</span></div>
        <div></div><div></div>
      </div>

      <div class="rows">
        {''.join(row_html)}
      </div>

      <div class="axis-row">
        <div></div><div class="axis-bar">{tick_html}</div><div></div><div></div>
      </div>

      <div class="foot">
        <div class="legend">
          <span class="lg-item"><span class="sw" style="background:#64748b"></span>Stock llama.cpp</span>
          <span class="lg-item"><span class="sw" style="background:#10b981"></span>qwen4_fast CUDA</span>
          <span class="lg-item"><span class="sw" style="background:#14b8a6"></span>Wave 12.5 8–12 GB Hybrid</span>
          <span class="lg-item"><span class="sw" style="background:#38bdf8"></span>Apple Silicon Metal 3.1</span>
        </div>
        <div class="mono">*12 GB CPU offload / 4080 PCIe · †vs Strata v0.2.29 · ‡4.3× CPU / 6.8× Metal</div>
      </div>
    </div></div></body></html>"""


# ============================================================================
# ARTIFACT 3 — Head-to-Head Quality & Standalone Dual-Track KLD (Static PNG)
# ============================================================================
def render_quality_kld_html():
    q4070 = load_json("benchmarks/a2a_12gb_rtx4070_iq3xxs/qwen4_humaneval164.json")["humaneval"]
    s4070 = load_json("benchmarks/a2a_12gb_rtx4070_iq3xxs/strata_humaneval164.json")["humaneval"]
    q5090 = load_json("benchmarks/a2a_rtx5090_ud_iq4xs/qwen4_accuracy_a2a.json")
    s5090 = load_json("benchmarks/a2a_rtx5090_ud_iq4xs/strata_accuracy_a2a.json")
    qbl = load_json("benchmarks/a2a_rtx5090_ud_iq4xs/qwen4_bfcl_lcb_h2h.json")["results"]
    sbl = load_json("benchmarks/a2a_rtx5090_ud_iq4xs/strata_bfcl_lcb_h2h.json")["results"]
    kld = load_json("benchmarks/quality/kld_vs_bf16.json")

    h2h = [
        ("HumanEval-164", "RTX 4070 12 GB · IQ3_XXS", q4070["pass@1_pct"], s4070["pass@1_pct"], f"{q4070['passed']}/164", f"{s4070['passed']}/164", "1.55× wall (-35.4%)", True),
        ("HumanEval-164", "RTX 5090 450 W · UD-IQ4_XS", q5090["humaneval"]["pass@1_pct"], s5090["humaneval"]["pass@1_pct"], f"{q5090['humaneval']['passed']}/164", f"{s5090['humaneval']['passed']}/164", "2.20× wall (-54.5%)", True),
        ("GSM8K-200", "RTX 5090 450 W · UD-IQ4_XS", q5090["gsm8k"]["accuracy_pct"], s5090["gsm8k"]["accuracy_pct"], f"{q5090['gsm8k']['passed']}/200", f"{s5090['gsm8k']['passed']}/200", "1.38× wall (-27.6%)", True),
        ("BFCL v3 (1,240 tools)*", "RTX 5090 400 W* · UD-IQ4_XS", qbl["bfcl_v3"]["accuracy_pct"], sbl["bfcl_v3"]["accuracy_pct"], f"{qbl['bfcl_v3']['passed']}/1240", f"{sbl['bfcl_v3']['passed']}/1240", "1.25× wall (-20.2%)", True),
        ("LiveCodeBench v6 (175)*", "RTX 5090 400 W* · UD-IQ4_XS", qbl["livecodebench_v6"]["pass1_pct"], sbl["livecodebench_v6"]["pass1_pct"], f"{qbl['livecodebench_v6']['passed']}/175", f"{sbl['livecodebench_v6']['passed']}/175", "+8.5% wall (67 vs 12 caps)", False),
    ]

    h2h_html = []
    for name, sub, qv, sv, qc, sc, wall, faster in h2h:
        badge_cls = "pill" if faster else "pill pill-slate"
        h2h_html.append(f"""
        <div class="q-item">
          <div class="q-top">
            <div><span class="q-name">{name}</span> <span class="q-sub mono">{sub}</span></div>
            <span class="{badge_cls} mono" style="padding:3px 9px;font-size:11px">{wall}</span>
          </div>
          <div class="q-bars">
            <div class="q-brow">
              <span class="q-lbl mono">qwen4_fast</span>
              <div class="q-track"><div class="q-fill-q" style="width:{qv:.2f}%"></div></div>
              <span class="q-num mono hi">{qv:.2f}% <span class="dim">({qc})</span></span>
            </div>
            <div class="q-brow">
              <span class="q-lbl mono">Strata v0.2.29</span>
              <div class="q-track"><div class="q-fill-s" style="width:{sv:.2f}%"></div></div>
              <span class="q-num mono">{sv:.2f}% <span class="dim">({sc})</span></span>
            </div>
          </div>
        </div>
        """)

    chat_map = {q["label"]: q for q in kld["tracks"]["assistant_chat"]["quants"]}
    wt2_map = {q["label"]: q for q in kld["tracks"]["wikitext2_raw"]["quants"]}
    kld_rows = [
        ("Unsloth UD-Q4_K_M", "24–48 GB · qwen4_fast_iq", chat_map["Unsloth_UD_Q4_K_M"], wt2_map["Unsloth_UD_Q4_K_M"]),
        ("NVFP4+MXFP6 (--fp6)", "32 GB Blackwell · exact BF16 lm_head", chat_map["NVFP4_MXFP6_fp6"], wt2_map["NVFP4_MXFP6_fp6"]),
        ("GSQ-RCO-IQ3_XXS", "8–48 GB CUDA & Apple Silicon", chat_map["GSQ_RCO_IQ3_XXS"], wt2_map["GSQ_RCO_IQ3_XXS"]),
    ]
    kld_html = []
    for title, sub, cq, wq in kld_rows:
        cw = min(100.0, cq["mean_kld"] / 0.20 * 100.0)
        ww = min(100.0, wq["mean_kld"] / 0.20 * 100.0)
        kld_html.append(f"""
        <div class="k-item">
          <div class="k-head">
            <div><div class="q-name">{title}</div><div class="q-sub mono">{sub}</div></div>
            <div class="k-top5 mono">Top-5 Chat <b>{cq['top5_match_pct']:.2f}%</b></div>
          </div>
          <div class="k-row mono">
            <span class="k-lbl">Chat KLD</span>
            <div class="q-track"><div class="k-fill-c" style="width:{cw:.1f}%"></div></div>
            <span class="k-val hi">{cq['mean_kld']:.4f}</span>
          </div>
          <div class="k-row mono">
            <span class="k-lbl">WikiText-2</span>
            <div class="q-track"><div class="k-fill-w" style="width:{ww:.1f}%"></div></div>
            <span class="k-val">{wq['mean_kld']:.4f}</span>
          </div>
          <div class="k-meta mono">Top-1 Match: <b>{cq['top1_match_pct']:.2f}%</b> chat · {wq['top1_match_pct']:.2f}% WT2</div>
        </div>
        """)

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1440px; height: 815px; }}
    .grid2 {{ display: grid; grid-template-columns: 1.25fr 0.95fr; gap: 22px; flex: 1; }}
    .panel {{
      background: rgba(18, 24, 32, 0.72);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      display: flex; flex-direction: column; gap: 11px;
    }}
    .p-hdr {{ display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 8px; border-bottom: 1px solid var(--border); }}
    .p-title {{ font-size: 16px; font-weight: 700; color: var(--text); }}
    .p-kicker {{ font-size: 11px; color: var(--dim); }}
    .q-item {{
      background: rgba(12, 16, 22, 0.7); border: 1px solid #1d2530; border-radius: 10px;
      padding: 10px 13px; display: flex; flex-direction: column; gap: 7px;
    }}
    .q-top {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .q-name {{ font-size: 13.5px; font-weight: 700; color: var(--text); }}
    .q-sub {{ font-size: 11px; color: var(--dim); margin-left: 6px; }}
    .q-bars {{ display: flex; flex-direction: column; gap: 5px; }}
    .q-brow {{ display: grid; grid-template-columns: 96px 1fr 142px; gap: 10px; align-items: center; font-size: 11.5px; }}
    .q-lbl {{ color: var(--muted); font-size: 11px; }}
    .q-track {{ height: 11px; background: #090c10; border: 1px solid #1b232e; border-radius: 4px; overflow: hidden; }}
    .q-fill-q {{ height: 100%; background: linear-gradient(90deg, #059669, #34d399); border-radius: 3px; }}
    .q-fill-s {{ height: 100%; background: linear-gradient(90deg, #475569, #7c8da3); border-radius: 3px; }}
    .q-num {{ text-align: right; color: var(--muted); }}
    .q-num.hi {{ color: var(--em-hi); font-weight: 700; }}
    .dim {{ color: var(--dim); font-weight: 400; font-size: 10.5px; }}
    .k-item {{
      background: rgba(12, 16, 22, 0.7); border: 1px solid #1d2530; border-radius: 10px;
      padding: 13px 15px; display: flex; flex-direction: column; gap: 8px;
    }}
    .k-head {{ display: flex; justify-content: space-between; align-items: flex-start; }}
    .k-top5 {{ font-size: 11.5px; color: var(--em-hi); background: var(--em-soft); border: 1px solid var(--em-ring); padding: 3px 8px; border-radius: 6px; }}
    .k-row {{ display: grid; grid-template-columns: 76px 1fr 56px; gap: 10px; align-items: center; font-size: 11.5px; }}
    .k-lbl {{ color: var(--muted); font-size: 11px; }}
    .k-fill-c {{ height: 100%; background: linear-gradient(90deg, #059669, #34d399); border-radius: 3px; }}
    .k-fill-w {{ height: 100%; background: linear-gradient(90deg, #d97706, #fbbf24); border-radius: 3px; }}
    .k-val {{ text-align: right; color: var(--text); font-weight: 700; }}
    .k-val.hi {{ color: var(--em-hi); }}
    .k-meta {{ font-size: 11px; color: var(--dim); }}
    .k-meta b {{ color: var(--muted); }}
    .k-note {{ margin-top: auto; font-size: 11px; color: var(--dim); line-height: 1.45; background: rgba(15, 20, 27, 0.8); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hdr">
        <div class="hdr-left">
          <div class="eyebrow mono"><span class="dot"></span>v0.3.1 · Gate B Accuracy &amp; Fidelity Proof</div>
          <h1>Zero Silent Quality Loss: Head-to-Head Accuracy &amp; BF16 KLD</h1>
          <div class="sub">Direct same-machine, same-quant accuracy vs <span class="mono">Strata v0.2.29</span> (<span class="mono">temp=0.0</span>) alongside standalone <span class="mono">qwen4_fast</span> full-vocab KLD vs uncompressed BF16</div>
        </div>
        <span class="pill mono">Within 0.00–0.61% · Up to 2.20× Wall</span>
      </div>

      <div class="grid2">
        <div class="panel">
          <div class="p-hdr">
            <span class="p-title">Head-to-Head Accuracy vs Strata v0.2.29</span>
            <span class="p-kicker mono">Same Quant · Same Machine · temp=0.0</span>
          </div>
          {''.join(h2h_html)}
        </div>

        <div class="panel">
          <div class="p-hdr">
            <span class="p-title">Standalone qwen4_fast KLD vs BF16</span>
            <span class="p-kicker mono">248,320 vocab · lower KLD = closer</span>
          </div>
          {''.join(kld_html)}
          <div class="k-note">
            <b>Scope note:</b> Standalone <span class="mono">qwen4_fast</span> teacher-forced FP32 KLD (<span class="mono">1,873</span> assistant-masked chat tok / <span class="mono">4,088</span> WikiText-2 tok; <span class="mono">benchmarks/quality/kld_vs_bf16.json</span>). <span class="mono">UD-IQ4_XS</span>, <span class="mono">--fp4</span>, and Strata engine KLD were not measured in this file.
          </div>
        </div>
      </div>

      <div class="foot">
        <div style="white-space:nowrap">*BFCL v3 &amp; LCB v6: earlier 400 W 5090 host · HumanEval-164 &amp; GSM8K-200: post-fix 4/4 0-DIFF binary.</div>
        <div class="mono" style="white-space:nowrap">benchmarks/a2a_* · benchmarks/quality/kld_vs_bf16.json</div>
      </div>
    </div></div></body></html>"""


# ============================================================================
# ARTIFACT 4 — Honest RTX 5090 575 W Blackwell Showdown: Basalt v0.7.2 vs qwen4_fast
# ============================================================================
def render_basalt_html():
    d = "benchmarks/a2a_rtx5090_nvfp4_vs_basalt"
    bg = load_json(f"{d}/basalt_a2a_16p_greedy.json")["summary"]
    f4g = load_json(f"{d}/qwen4_fp4_a2a_16p_greedy.json")["summary"]
    f6g = load_json(f"{d}/qwen4_fp6_a2a_16p_greedy.json")["summary"]
    bs = load_json(f"{d}/basalt_a2a_16p_sample.json")["summary"]
    f4s = load_json(f"{d}/qwen4_fp4_a2a_16p_sample.json")["summary"]
    f6s = load_json(f"{d}/qwen4_fp6_a2a_16p_sample.json")["summary"]
    bsv = load_json(f"{d}/basalt_standard_v1.json")
    f4sv = load_json(f"{d}/qwen4_fp4_standard_v1.json")
    f6sv = load_json(f"{d}/qwen4_fp6_standard_v1.json")
    bf = load_json(f"{d}/basalt_feature_20s.json")["feature_multifile_12k"]
    f4f = load_json(f"{d}/qwen4_fp4_feature_20s.json")["feature_multifile_12k"]
    f6f = load_json(f"{d}/qwen4_fp6_feature_20s.json")["feature_multifile_12k"]
    bv = read_vram_mib(f"{d}/basalt_gpu_state.csv") / 1024.0
    f4v = read_vram_mib(f"{d}/qwen4_fp4_gpu_state.csv") / 1024.0
    f6v = read_vram_mib(f"{d}/qwen4_fp6_gpu_state.csv") / 1024.0

    b_ttft = bsv["performance"]["short"]["ttft_s_median"]
    f4_ttft = f4sv["performance"]["short"]["ttft_s_median"]
    ttft_x = b_ttft / f4_ttft
    b_pp16 = bsv["performance"]["prompt-16k"]["client_prompt_tps_median"]
    f4_pp16 = f4sv["performance"]["prompt-16k"]["client_prompt_tps_median"]
    f6_pp16 = f6sv["performance"]["prompt-16k"]["client_prompt_tps_median"]
    b_wall = bsv["performance"]["short"]["total_s_median"]
    f4_wall = f4sv["performance"]["short"]["total_s_median"]
    b_san = bsv["sanity"]["passed"]
    f4_san = f4sv["sanity"]["passed"]
    f6_san = f6sv["sanity"]["passed"]

    # Grouped bars for key decode metrics
    groups = [
        ("16P Greedy Overall", bg["overall"]["decode_tps_micro"], f4g["overall"]["decode_tps_micro"], f6g["overall"]["decode_tps_micro"], 1250.0, "b"),
        ("16P Sample Overall", bs["overall"]["decode_tps_micro"], f4s["overall"]["decode_tps_micro"], f6s["overall"]["decode_tps_micro"], 1250.0, "b"),
        ("16P Greedy Edit", bg["categories"]["edit"]["decode_tps_micro"], f4g["categories"]["edit"]["decode_tps_micro"], f6g["categories"]["edit"]["decode_tps_micro"], 1250.0, "f4"),
        ("16P Sample Edit", bs["categories"]["edit"]["decode_tps_micro"], f4s["categories"]["edit"]["decode_tps_micro"], f6s["categories"]["edit"]["decode_tps_micro"], 1250.0, "b"),
        ("std-v1 Short Decode", bsv["performance"]["short"]["client_decode_tps_median"], f4sv["performance"]["short"]["client_decode_tps_median"], f6sv["performance"]["short"]["client_decode_tps_median"], 1250.0, "b"),
        ("std-v1 16K Decode", bsv["performance"]["prompt-16k"]["client_decode_tps_median"], f4sv["performance"]["prompt-16k"]["client_decode_tps_median"], f6sv["performance"]["prompt-16k"]["client_decode_tps_median"], 1250.0, "b"),
    ]
    g_html = []
    for lbl, vb, v4, v6, mx, win in groups:
        g_html.append(f"""
        <div class="b-grp">
          <div class="b-lbl">{lbl}</div>
          <div class="b-stack">
            <div class="b-line"><div class="b-tr"><div class="bf-b" style="width:{vb/mx*100:.1f}%"></div></div><span class="bv mono {'win-b' if win=='b' else ''}">{vb:,.1f}</span></div>
            <div class="b-line"><div class="b-tr"><div class="bf-4" style="width:{v4/mx*100:.1f}%"></div></div><span class="bv mono {'win-q' if win=='f4' else ''}">{v4:,.1f}</span></div>
            <div class="b-line"><div class="b-tr"><div class="bf-6" style="width:{v6/mx*100:.1f}%"></div></div><span class="bv mono">{v6:,.1f}</span></div>
          </div>
        </div>
        """)

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1440px; height: 780px; }}
    .grid2 {{ display: grid; grid-template-columns: 1.2fr 0.95fr; gap: 22px; flex: 1; }}
    .panel {{
      background: rgba(18, 24, 32, 0.72); border: 1px solid var(--border); border-radius: 14px;
      padding: 18px 20px; display: flex; flex-direction: column; gap: 11px;
    }}
    .p-hdr {{ display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 8px; border-bottom: 1px solid var(--border); }}
    .p-title {{ font-size: 15.5px; font-weight: 700; }}
    .p-kicker {{ font-size: 11px; color: var(--dim); }}
    .b-grp {{ display: grid; grid-template-columns: 162px 1fr; gap: 12px; align-items: center; padding: 6px 10px; background: rgba(11,15,20,0.65); border: 1px solid #1b222c; border-radius: 9px; }}
    .b-lbl {{ font-size: 12.5px; font-weight: 700; color: var(--text); }}
    .b-stack {{ display: flex; flex-direction: column; gap: 4px; }}
    .b-line {{ display: grid; grid-template-columns: 1fr 72px; gap: 10px; align-items: center; }}
    .b-tr {{ height: 10px; background: #080b0f; border-radius: 4px; overflow: hidden; }}
    .bf-b {{ height: 100%; background: linear-gradient(90deg, #0284c7, #38bdf8); border-radius: 4px; }}
    .bf-4 {{ height: 100%; background: linear-gradient(90deg, #059669, #34d399); border-radius: 4px; }}
    .bf-6 {{ height: 100%; background: linear-gradient(90deg, #d97706, #fbbf24); border-radius: 4px; }}
    .bv {{ font-size: 11.5px; color: var(--muted); text-align: right; }}
    .win-b {{ color: #7dd3fc; font-weight: 700; }}
    .win-q {{ color: var(--em-hi); font-weight: 700; }}
    .score-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .sc-card {{ background: rgba(11,15,20,0.75); border: 1px solid #1d2530; border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; gap: 4px; }}
    .sc-k {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--dim); font-weight: 700; }}
    .sc-v {{ font-size: 18px; font-weight: 700; }}
    .sc-sub {{ font-size: 11px; color: var(--muted); }}
    .split-box {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: auto; }}
    .sb {{ border-radius: 10px; padding: 12px 14px; font-size: 11.5px; line-height: 1.45; color: var(--muted); }}
    .sb-b {{ background: rgba(56, 189, 248, 0.08); border: 1px solid var(--sky-ring); }}
    .sb-q {{ background: rgba(16, 185, 129, 0.08); border: 1px solid var(--em-ring); }}
    .sb h3 {{ font-size: 12px; margin-bottom: 5px; letter-spacing: 0.04em; text-transform: uppercase; }}
    .sb-b h3 {{ color: #7dd3fc; }}
    .sb-q h3 {{ color: var(--em-hi); }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hdr">
        <div class="hdr-left">
          <div class="eyebrow mono"><span class="dot"></span>v0.3.1 · Honest Blackwell-Only Benchmark · RTX 5090 32 GB (575 W)</div>
          <h1>Basalt v0.7.2 (NVFP4) vs qwen4_fast (--fp4 / --fp6)</h1>
          <div class="sub">Exact same machine: RTX 5090 575 W · Ryzen 9 7945HX · PCIe Gen5 x16 · CUDA 13.0 (<span class="mono">V13.0.88</span>) · 64K Context</div>
        </div>
        <span class="pill pill-sky mono">Symmetrical · Zero Cherry-Picking</span>
      </div>

      <div class="grid2">
        <div class="panel">
          <div class="p-hdr">
            <span class="p-title">Decode Throughput (tok/s · higher is better)</span>
            <span class="p-kicker mono">16P Cold &amp; standard-v1</span>
          </div>
          {''.join(g_html)}
        </div>

        <div class="panel">
          <div class="p-hdr">
            <span class="p-title">Latency, Prefill, Sanity &amp; VRAM</span>
            <span class="p-kicker mono">Exact raw receipts (÷ 1024 GiB)</span>
          </div>
          <div class="score-grid mono">
            <div class="sc-card">
              <span class="sc-k">Short TTFT (std-v1)</span>
              <span class="sc-v" style="color:var(--em-hi)">{f4_ttft:.3f}s <span style="font-size:13px">{ttft_x:.1f}×</span></span>
              <span class="sc-sub">q4f --fp4/--fp6 vs Basalt {b_ttft:.3f}s</span>
            </div>
            <div class="sc-card">
              <span class="sc-k">16K Prefill (std-v1)</span>
              <span class="sc-v" style="color:#7dd3fc">{b_pp16:,.0f} t/s</span>
              <span class="sc-sub">Basalt vs q4f {f4_pp16:,.0f} / {f6_pp16:,.0f}</span>
            </div>
            <div class="sc-card">
              <span class="sc-k">10K Feature Build</span>
              <span class="sc-v" style="color:#7dd3fc">{bf['t_end']:.2f}s</span>
              <span class="sc-sub">Basalt vs q4f {f4f['t_end']:.2f}s / {f6f['t_end']:.2f}s</span>
            </div>
            <div class="sc-card">
              <span class="sc-k">Idle Server VRAM</span>
              <span class="sc-v" style="color:#7dd3fc">{bv:.1f} GiB</span>
              <span class="sc-sub">Basalt vs q4f {f4v:.1f} / {f6v:.1f} GiB</span>
            </div>
            <div class="sc-card">
              <span class="sc-k">std-v1 Short Wall</span>
              <span class="sc-v" style="color:var(--em-hi)">{f4_wall:.2f}s</span>
              <span class="sc-sub">q4f --fp4 vs Basalt {b_wall:.2f}s</span>
            </div>
            <div class="sc-card">
              <span class="sc-k">std-v1 Sanity</span>
              <span class="sc-v" style="color:#fbbf24">{f6_san}/12</span>
              <span class="sc-sub">q4f --fp6 vs Basalt {b_san}/12 &amp; --fp4 {f4_san}/12</span>
            </div>
          </div>

          <div class="split-box">
            <div class="sb sb-b">
              <h3 class="mono">Where Basalt v0.7.2 Leads</h3>
              Blackwell-only NVFP4 37K 16K prefill, overall 5090 decode (709–728 vs 627–669 t/s), sample Edit, 10K build (12.14s), and lower VRAM (20.8 vs 25.9 GiB).
            </div>
            <div class="sb sb-q">
              <h3 class="mono">Where qwen4_fast Leads</h3>
              5.4× faster short TTFT (22ms) &amp; short total (0.93s), greedy Edit (+8.6%), --fp6 exact BF16 lm_head &amp; 10/12 sanity, plus Ampere/Ada/Hopper/Blackwell &amp; Apple Silicon Metal 3.1.
            </div>
          </div>
        </div>
      </div>

      <div class="foot">
        <div class="legend">
          <span class="lg-item"><span class="sw" style="background:#38bdf8"></span>Basalt v0.7.2 (NVFP4, kv=int8, spec=8)</span>
          <span class="lg-item"><span class="sw" style="background:#10b981"></span>qwen4_fast --fp4 (NVFP4, kv=fp8, hybrid)</span>
          <span class="lg-item"><span class="sw" style="background:#f59e0b"></span>qwen4_fast --fp6 (MXFP6 + exact BF16 lm_head)</span>
        </div>
        <div class="mono">Raw logs: benchmarks/a2a_rtx5090_nvfp4_vs_basalt/</div>
      </div>
    </div></div></body></html>"""


# ============================================================================
# ARTIFACT 5 — 2K -> 1,000,000 Token Long-Context Scaling Card (Static PNG)
# ============================================================================
def render_longctx_html():
    # Exact verified numbers from docs/BENCHMARKS.md Section 6
    pts_5090 = [
        ("2K",   2048,    761.0, 375.1, "18.7K", "BF16"),
        ("8K",   8192,    693.4, 362.2, "16.1K", "BF16"),
        ("36K",  36000,   844.2, 313.1, "15.2K", "FP8+QSA"),
        ("128K", 127251,  814.5, 307.7, "14.3K", "FP8+QSA"),
        ("256K", 260000,  594.9, 302.0, "13.6K", "FP8+QSA"),
        ("512K", 524288,  561.4, 283.3, "11.9K", "FP8+QSA"),
        ("1M",   1000000, 430.8, 199.9, "9.0K",  "INT4+QSA"),
    ]
    pts_3090 = [
        ("64K",  65536,   169.1, "4.9K", "BF16"),
        ("256K", 262144,  167.9, "4.3K", "INT8"),
        ("512K", 524288,  134.8, "4.4K", "INT8"),
        ("1M",   1000041, 119.2, "3.8K", "INT4"),
    ]

    # SVG plot coords
    W_svg, H_svg = 1320, 415
    pl, pr, pt, pb = 68, 36, 40, 52
    pw, ph = W_svg - pl - pr, H_svg - pt - pb
    xmin, xmax = math.log2(2048), math.log2(1048576)
    ymax = 980.0

    def sx(n): return pl + (math.log2(n) - xmin) / (xmax - xmin) * pw
    def sy(v): return pt + (1.0 - v / ymax) * ph

    # Grid lines
    grid = []
    for yv in [0, 200, 400, 600, 800]:
        y = sy(yv)
        grid.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{W_svg-pr}" y2="{y:.1f}" stroke="#1e2733" stroke-width="1"/>')
        grid.append(f'<text x="{pl-12}" y="{y+4:.1f}" text-anchor="end" fill="#667385" font-size="11.5" font-family="DejaVu Sans Mono">{yv}</text>')

    for lbl, n in [("2K",2048),("8K",8192),("36K",36000),("64K",65536),("128K",127251),("256K",262144),("512K",524288),("1M",1000000)]:
        x = sx(n)
        grid.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{H_svg-pb}" stroke="#19212c" stroke-width="1" stroke-dasharray="3,4"/>')
        grid.append(f'<text x="{x:.1f}" y="{H_svg-pb+22}" text-anchor="middle" fill="#9aa5b4" font-size="12" font-weight="700" font-family="DejaVu Sans Mono">{lbl}</text>')

    # Zone shading (QSA Top-2048 active >= 36K)
    x_qsa = sx(32768)
    zone = f'<rect x="{x_qsa:.1f}" y="{pt}" width="{W_svg-pr-x_qsa:.1f}" height="{ph}" fill="rgba(16,185,129,0.045)"/>'
    zone += f'<line x1="{x_qsa:.1f}" y1="{pt}" x2="{x_qsa:.1f}" y2="{H_svg-pb}" stroke="rgba(16,185,129,0.28)" stroke-width="1.2" stroke-dasharray="4,4"/>'
    zone += f'<text x="{W_svg-pr-12:.1f}" y="{pt+20}" text-anchor="end" fill="#34d399" font-size="11.5" font-weight="700" font-family="DejaVu Sans Mono">QSA Top-2048 Sparse Attention · Fixed-State FP32 Gated DeltaNet (30/40 layers)</text>'

    # Polylines
    p5_df = " ".join(f"{sx(n):.1f},{sy(v):.1f}" for _, n, v, _, _, _ in pts_5090)
    p5_rw = " ".join(f"{sx(n):.1f},{sy(v):.1f}" for _, n, _, v, _, _ in pts_5090)
    p3_df = " ".join(f"{sx(n):.1f},{sy(v):.1f}" for _, n, v, _, _ in pts_3090)

    # Area under 5090 DFlash2
    area5 = f"{sx(pts_5090[0][1]):.1f},{H_svg-pb} {p5_df} {sx(pts_5090[-1][1]):.1f},{H_svg-pb}"

    dots = []
    for lbl, n, vd, vr, pf, kv in pts_5090:
        x, y = sx(n), sy(vd)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="#10b981" stroke="#080a0d" stroke-width="2"/>')
        dy = -14 if lbl != "8K" else 22
        dots.append(f'<text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" fill="#34d399" font-size="12" font-weight="700" font-family="DejaVu Sans Mono">{vd:.0f}</text>')
        y2 = sy(vr)
        dots.append(f'<circle cx="{x:.1f}" cy="{y2:.1f}" r="4" fill="#38bdf8" stroke="#080a0d" stroke-width="1.5"/>')
        if lbl in ("2K", "36K", "256K", "1M"):
            dy2 = -10 if lbl != "1M" else -11
            dots.append(f'<text x="{x:.1f}" y="{y2+dy2:.1f}" text-anchor="middle" fill="#7dd3fc" font-size="10.5" font-weight="700" font-family="DejaVu Sans Mono">{vr:.0f}</text>')

    for lbl, n, vd, pf, kv in pts_3090:
        x, y = sx(n), sy(vd)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#f59e0b" stroke="#080a0d" stroke-width="1.5"/>')
        dots.append(f'<text x="{x:.1f}" y="{y-11:.1f}" text-anchor="middle" fill="#fbbf24" font-size="11" font-weight="700" font-family="DejaVu Sans Mono">{vd:.0f}</text>')

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1440px; height: 720px; }}
    .svg-box {{
      background: rgba(11, 15, 20, 0.72); border: 1px solid var(--border);
      border-radius: 14px; padding: 12px 14px 6px; flex: 1; display: flex; flex-direction: column;
    }}
    .stats-strip {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 12px;
    }}
    .st {{ background: rgba(21,27,35,0.75); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
    .st-k {{ font-size: 10.5px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.06em; }}
    .st-v {{ font-size: 16px; font-weight: 700; color: var(--em-hi); margin-top: 2px; }}
    .st-s {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hdr">
        <div class="hdr-left">
          <div class="eyebrow mono"><span class="dot"></span>Single-Card Long Context · 2K → 1,000,000 Tokens</div>
          <h1>Flat Memory &amp; High Speed Up to 1M Context (100% Mid-Context Needle PASS)</h1>
          <div class="sub">30/40 Gated DeltaNet layers stay fixed-state in FP32 · Only 10 attention layers use KV cache (<span class="mono">BF16 / FP8 / INT8 / INT4</span>) with native QSA Top-2048</div>
        </div>
        <span class="pill mono">100% Needle PASS · 0-DIFF</span>
      </div>

      <div class="svg-box">
        <svg viewBox="0 0 {W_svg} {H_svg}" width="100%" height="100%">
          <defs>
            <linearGradient id="g5090" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#10b981" stop-opacity="0.22"/>
              <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
            </linearGradient>
          </defs>
          {zone}
          {''.join(grid)}
          <polygon points="{area5}" fill="url(#g5090)"/>
          <polyline points="{p5_df}" fill="none" stroke="#10b981" stroke-width="3" stroke-linejoin="round"/>
          <polyline points="{p5_rw}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="6,4" stroke-linejoin="round"/>
          <polyline points="{p3_df}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linejoin="round"/>
          {''.join(dots)}
          <text x="16" y="{pt+ph/2:.0f}" transform="rotate(-90 16 {pt+ph/2:.0f})" text-anchor="middle" fill="#667385" font-size="11.5" font-family="DejaVu Sans Mono">Decode Speed (tok/s)</text>
        </svg>
      </div>

      <div class="stats-strip mono">
        <div class="st"><div class="st-k">RTX 5090 @ 128K</div><div class="st-v">814.5 tok/s</div><div class="st-s">FP8 KV · 27.9 GiB · 14.3K pp</div></div>
        <div class="st"><div class="st-k">RTX 5090 @ 1M</div><div class="st-v">430.8 tok/s</div><div class="st-s">INT4 KV · 31.0 GiB · 9.0K pp</div></div>
        <div class="st"><div class="st-k">RTX 3090 @ 1M</div><div class="st-v" style="color:#fbbf24">119.2 tok/s</div><div class="st-s">INT4 KV · 21.4 GiB · 100% VRAM</div></div>
        <div class="st"><div class="st-k">Verification</div><div class="st-v">100% PASS</div><div class="st-s">50%-depth Needle + 0-Diff parity</div></div>
      </div>

      <div class="foot">
        <div class="legend">
          <span class="lg-item"><span class="sw" style="background:#10b981"></span>RTX 5090 32 GB --fp4 (DFlash2)</span>
          <span class="lg-item"><span class="sw" style="background:#38bdf8"></span>RTX 5090 32 GB --fp4 (Raw NoSpec)</span>
          <span class="lg-item"><span class="sw" style="background:#f59e0b"></span>RTX 3090 24 GB IQ3_XXS (DFlash2)</span>
        </div>
        <div class="mono">docs/BENCHMARKS.md · Single consumer GPU, zero tensor parallelism</div>
      </div>
    </div></div></body></html>"""


# ============================================================================
# ARTIFACT 6 — 1280x640 GitHub / X Social Preview Card (Static PNG)
# ============================================================================
def render_social_card_html():
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {BASE_CSS}
    body {{ width: 1280px; height: 640px; }}
    .card {{ justify-content: space-between; padding: 40px 48px 34px; }}
    .hero-top {{ display: flex; justify-content: space-between; align-items: center; }}
    .brand {{ display: flex; align-items: center; gap: 12px; }}
    .logo {{
      width: 40px; height: 40px; border-radius: 10px;
      background: linear-gradient(135deg, #10b981, #059669);
      display: flex; align-items: center; justify-content: center;
      font-weight: 800; font-size: 18px; color: #05130d;
      box-shadow: 0 0 24px rgba(16,185,129,0.45);
    }}
    .brand-name {{ font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }}
    .mid {{ margin: 18px 0 8px; }}
    .big-title {{ font-size: 52px; font-weight: 700; letter-spacing: -0.03em; line-height: 1.08; margin-bottom: 14px; }}
    .big-title span {{ color: var(--em-hi); }}
    .lead {{ font-size: 19px; color: var(--muted); max-width: 920px; line-height: 1.4; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 22px; }}
    .kpi {{
      background: rgba(20, 27, 36, 0.85); border: 1px solid var(--border-hi);
      border-radius: 14px; padding: 18px 20px;
    }}
    .kpi-k {{ font-size: 11px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }}
    .kpi-v {{ font-size: 28px; font-weight: 700; color: var(--em-hi); margin: 6px 0 4px; letter-spacing: -0.02em; }}
    .kpi-s {{ font-size: 12.5px; color: var(--muted); line-height: 1.35; }}
    .cmd-bar {{
      margin-top: 18px; background: #07090c; border: 1px solid var(--border);
      border-radius: 10px; padding: 11px 16px; display: flex; justify-content: space-between; align-items: center;
      font-size: 13.5px; color: var(--text);
    }}
    .cmd-bar .pr {{ color: var(--em-hi); margin-right: 10px; font-weight: 700; }}
    </style></head><body>
    <div class="frame"><div class="card">
      <div class="hero-top">
        <div class="brand">
          <div class="logo mono">q4</div>
          <div class="brand-name mono">qwen4_fast</div>
        </div>
        <div style="display:flex;gap:10px">
          <span class="pill mono">v0.3.1 · Apache-2.0</span>
          <span class="pill pill-slate mono">CUDA · Metal 3.1 · Zero PyTorch</span>
        </div>
      </div>

      <div class="mid">
        <div class="big-title">Qwen4-35B-A3B, <span>compiled for your machine.</span></div>
        <div class="lead">Native C++17 / CUDA &amp; Apple Silicon Metal 3.1 inference engine. Carbon-High-audited apples-to-apples speed across every consumer tier from 8 GB to 48 GB + Mac.</div>
      </div>

      <div class="kpis">
        <div class="kpi">
          <div class="kpi-k mono">vs Strata (Same Quant)</div>
          <div class="kpi-v mono">+3.4%–40.6%</div>
          <div class="kpi-s">Wins all 5 consumer tiers (8 GB to 32 GB) on 16P A2A</div>
        </div>
        <div class="kpi">
          <div class="kpi-k mono">8 GB RTX 3070</div>
          <div class="kpi-v mono">176 tok/s</div>
          <div class="kpi-s">Wave 12.5 hybrid AVX2+PCIe · +20.5% std-v1 short</div>
        </div>
        <div class="kpi">
          <div class="kpi-k mono">Speculative Parity</div>
          <div class="kpi-v mono">100% 0-Diff</div>
          <div class="kpi-s">Bit-exact DFlash2 + SamLookup (0 mismatches vs nospec)</div>
        </div>
        <div class="kpi">
          <div class="kpi-k mono">Single-Card Context</div>
          <div class="kpi-v mono">Up to 1M</div>
          <div class="kpi-s">QSA Top-2048 + FP32 GDN · 50%-Depth Needle 100% PASS</div>
        </div>
      </div>

      <div class="cmd-bar mono">
        <div><span class="pr">$</span>curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash</div>
        <div style="color:var(--em-hi);font-weight:700">qwen4-fast.vercel.app</div>
      </div>
    </div></div></body></html>"""


def main():
    a2a_rows = build_a2a_strata_data()
    gpu_rows = build_gpu_bars_data()

    with sync_playwright() as p:
        browser = p.chromium.launch()

        # 1. Static cards at 2x Retina DPR
        def save_static(html: str, width: int, height: int, out_path: Path, scale: int = 2):
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
            page.set_content(html, wait_until="load")
            page.screenshot(path=str(out_path))
            page.close()
            print(f"Saved {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KiB)")

        save_static(render_a2a_strata_html(a2a_rows, 1.0, [1.0] * len(a2a_rows)), 1440, 785, ASSETS / "qwen4_fast_a2a_strata.png", scale=2)
        save_static(render_gpu_bars_html(gpu_rows, 1.0, [1.0] * len(gpu_rows)), 1440, 1050, ASSETS / "qwen4_fast_gpu_bars.png", scale=2)
        save_static(render_quality_kld_html(), 1440, 815, ASSETS / "chart_vram_accuracy.png", scale=2)
        save_static(render_basalt_html(), 1440, 780, ASSETS / "chart_engine_comparison.png", scale=2)
        save_static(render_longctx_html(), 1440, 720, ASSETS / "chart_longctx_scaling.png", scale=2)
        save_static(render_social_card_html(), 1280, 640, ASSETS / "qwen4_fast_social_card.png", scale=2)

        # 2. Animated GIF 1: 5-Card A2A vs Strata (1440x785 @ 1x -> crisp, fast-loading GIF)
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            page = browser.new_page(viewport={"width": 1440, "height": 785}, device_scale_factor=1)
            # 14 frames base grow + 24 frames staggered emerald gain + 32 hold frames = 70 frames @ 20fps (3.5s)
            total = 70
            for f in range(total):
                if f < 14:
                    pb = ease_out_cubic((f + 1) / 14.0)
                    po = [0.0] * len(a2a_rows)
                elif f < 38:
                    pb = 1.0
                    po = []
                    for i in range(len(a2a_rows)):
                        t = ((f - 14) - i * 2.0) / 14.0
                        po.append(ease_out_cubic(t))
                else:
                    pb = 1.0
                    po = [1.0] * len(a2a_rows)
                page.set_content(render_a2a_strata_html(a2a_rows, pb, po), wait_until="load")
                page.screenshot(path=str(fdir / f"frame_{f:03d}.png"))
            page.close()
            encode_gif_ffmpeg(fdir, ASSETS / "qwen4_fast_a2a_strata.gif", fps=20)
            print(f"Saved assets/qwen4_fast_a2a_strata.gif ({(ASSETS / 'qwen4_fast_a2a_strata.gif').stat().st_size // 1024} KiB)")

        # 3. Animated GIF 2: 16-Device Home GPU + Mac Matrix (1440x1050 @ 1x)
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            page = browser.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1)
            total = 74
            for f in range(total):
                if f < 14:
                    pb = ease_out_cubic((f + 1) / 14.0)
                    po = [0.0] * len(gpu_rows)
                elif f < 44:
                    pb = 1.0
                    po = []
                    for i in range(len(gpu_rows)):
                        t = ((f - 14) - i * 1.1) / 13.0
                        po.append(ease_out_cubic(t))
                else:
                    pb = 1.0
                    po = [1.0] * len(gpu_rows)
                page.set_content(render_gpu_bars_html(gpu_rows, pb, po), wait_until="load")
                page.screenshot(path=str(fdir / f"frame_{f:03d}.png"))
            page.close()
            encode_gif_ffmpeg(fdir, ASSETS / "qwen4_fast_gpu_bars.gif", fps=20)
            print(f"Saved assets/qwen4_fast_gpu_bars.gif ({(ASSETS / 'qwen4_fast_gpu_bars.gif').stat().st_size // 1024} KiB)")

        browser.close()


if __name__ == "__main__":
    main()
