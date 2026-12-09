import { MouseEvent } from 'react';
import {
  ExtLink,
  KLD_RECEIPT,
  METAL_W12,
  METAL_W13,
  NA,
  TableWrap,
  VERIFY_ASOF,
  data,
  fmtMult,
  fmtQuantShort,
  fmtTps,
} from './shared';

type KldRow = {
  q: string;
  mean: string;
  median?: string;
  ppl: string;
  dppl?: string;
  top1: string;
  top5: string;
};

const KLD_WIKI: KldRow[] = [
  { q: 'Unsloth UD-Q4_K_M', mean: '0.0612', ppl: '9.1113', dppl: '+0.0186', top1: '88.8%', top5: '99.6%' },
  { q: 'NVFP4+MXFP6 (--fp6)', mean: '0.0957', ppl: '9.1217', dppl: '+0.0290', top1: '86.3%', top5: '99.2%' },
  { q: 'GSQ-RCO IQ3_XXS', mean: '0.1835', ppl: '9.3750', dppl: '+0.2823', top1: '82.8%', top5: '98.0%' },
];

const KLD_CHAT: KldRow[] = [
  { q: 'Unsloth UD-Q4_K_M', mean: '0.0214', median: '0.00020', ppl: '1.9747', top1: '97.5%', top5: '99.95%' },
  { q: 'NVFP4+MXFP6 (--fp6)', mean: '0.0319', median: '0.00034', ppl: '1.9651', top1: '96.3%', top5: '99.89%' },
  { q: 'GSQ-RCO IQ3_XXS', mean: '0.0543', median: '0.00050', ppl: '1.9698', top1: '94.8%', top5: '99.84%' },
];

const minWikiKld = Math.min(...KLD_WIKI.map((r) => Number(r.mean)).filter(Number.isFinite));
const minChatKld = Math.min(...KLD_CHAT.map((r) => Number(r.mean)).filter(Number.isFinite));

const rtx5090Fp6 = data.gpus.find((g) => g.id === 'rtx5090_fp6');
const canonicalFp6He = rtx5090Fp6?.hePass1?.match(/\(([^)]+)\)/)?.[1] ?? rtx5090Fp6?.hePass1 ?? '—';

const QUALITY_CARDS = [
  {
    label: 'GPQA Diamond',
    sub: '198 Qs · 32K sampled',
    val: '84.3%',
    meta: (
      <>
        <span className="mono">167/198</span> (<span className="mono">163/178 = 91.6%</span> non-truncated) @{' '}
        <span className="mono">411 tok/s</span> avg / <span className="mono">533</span> med · Qwen4 BF16 ref:{' '}
        <span className="mono">86.9%</span> (64K avg@4)
      </>
    ),
  },
  {
    label: 'LiveCodeBench v6',
    sub: '175 unseen 2025 problems',
    val: '48.0%',
    meta: (
      <>
        Easy <span className="mono">43/43 (100%)</span> · Medium <span className="mono">31/52 (59.6%)</span> · Hard{' '}
        <span className="mono">10/80</span> (8K cap) @ <span className="mono">598 tok/s</span>
      </>
    ),
  },
  {
    label: 'BFCL v3 Tool Calling',
    sub: '1,240 prompts',
    val: '85.4%',
    meta: (
      <>
        Simple <span className="mono">91.8%</span> · Multiple <span className="mono">90.5%</span> · Parallel{' '}
        <span className="mono">85.5%</span> · Multi-Par <span className="mono">81.5%</span> @{' '}
        <span className="mono">569 tok/s</span>
      </>
    ),
  },
];

export default function Benchmarks({
  uniqueGpuCount,
  jumpToMetal,
}: {
  uniqueGpuCount: number;
  jumpToMetal: (e: MouseEvent<HTMLAnchorElement>) => void;
}) {
  return (
    <div className="bench-page">
      <header className="page-head">
        <p className="eyebrow-text mono">Receipts</p>
        <h1>Quality &amp; speed benchmarks</h1>
        <p>
          Directly measured on real hardware (greedy <span className="mono">temp=0</span>, 100%{' '}
          <span className="mono">0</span>-diff speculative parity). Non-saturated reasoning, unseen competitive
          coding, and real tool-calling benchmarks alongside head-to-head hardware speed receipts.
        </p>
      </header>

      <div className="metric-cards">
        {QUALITY_CARDS.map((c) => (
          <div className="metric-card" key={c.label}>
            <div className="metric-card-top">
              <span className="metric-card-label">{c.label}</span>
              <span className="tag mono">--fp6</span>
            </div>
            <div className="metric-card-sub mono">{c.sub}</div>
            <div className="metric-card-val">{c.val}</div>
            <div className="metric-card-meta">{c.meta}</div>
          </div>
        ))}
      </div>

      <section className="block">
        <div className="block-head">
          <h2>Non-saturated quality matrix</h2>
          <span className="block-kicker mono">1× RTX 5090</span>
        </div>
        <p className="block-sub">
          Evaluated end-to-end through <span className="mono">tools/serve.py</span> with{' '}
          <span className="mono">tools/eval_quality_suite.py</span> (<span className="mono">reasoning=high</span> on
          GPQA/LCB, <span className="mono">low</span> on BFCL).{' '}
          <ExtLink href={`${data.repoUrl}/blob/main/benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`}>
            GPQA 32K receipt ↗
          </ExtLink>{' '}
          ·{' '}
          <ExtLink href={`${data.repoUrl}/blob/main/benchmarks/quality/rtx5090_fp6_quality.json`}>
            LCB/BFCL receipt ↗
          </ExtLink>
          <span
            className="chip mono"
            title="Verified on 1× RTX 5090 (--fp6) using Qwen4 official sampling (temp=1.0, top_p=0.95, top_k=20, 32K cap)."
          >
            32K Qwen4 sampled · verified · <time dateTime={VERIFY_ASOF}>{VERIFY_ASOF}</time>
          </span>
        </p>
        <TableWrap label="Non-Saturated Quality Matrix">
          <table className="table">
            <thead>
              <tr>
                <th>Quant / Engine</th>
                <th
                  className="num"
                  title="GPQA Diamond (198 questions, 32K Qwen4 sampled 1.0/0.95/20 on --fp6; 8K greedy on UD-Q4_K_M)"
                >
                  GPQA (198)
                </th>
                <th className="num" title="LiveCodeBench v6 (175 unseen 2025 problems, 8K cap)">
                  LCB v6 (175)
                </th>
                <th className="num" title="BFCL v3 Tool Calling (1,240 prompts)">
                  BFCL v3
                </th>
                <th className="num" title="HumanEval-164 pass@1">
                  HE-164
                </th>
                <th className="num" title="GSM8K-200">
                  GSM8K
                </th>
                <th className="num">1M Needle</th>
              </tr>
            </thead>
            <tbody>
              <tr className="ref-row">
                <td className="dev mono">
                  Qwen4-35B-A3B BF16 <span className="ref-tag">Official ref</span>
                </td>
                <td className="num mono">
                  <span className="v">86.9%</span>
                  <span className="u">64K avg@4</span>
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono" aria-describedby="fn-he">
                  <span className="v">
                    92.7%<sup className="dagger">†</sup>
                  </span>
                  <span className="u">Wave 21</span>
                </td>
                <td className="num mono">99.0%</td>
                <td className="num mono">PASS</td>
              </tr>
              <tr>
                <td className="dev mono">NVFP4+MXFP6 (--fp6 · 32 GB)</td>
                <td className="num mono hi">
                  <span className="v">84.3%*</span>
                  <span className="u">32K · 411 t/s</span>
                </td>
                <td className="num mono hi">
                  <span className="v">48.0%</span>
                  <span className="u">598 t/s</span>
                </td>
                <td className="num mono hi">
                  <span className="v">85.4%</span>
                  <span className="u">569 t/s</span>
                </td>
                <td className="num mono hi" aria-describedby="fn-he">
                  <span className="v">
                    {canonicalFp6He}
                    <sup className="dagger">†</sup>
                  </span>
                  <span className="u">94.5% W21</span>
                </td>
                <td className="num mono hi">98.5%</td>
                <td className="num mono hi" title="Verified 2K–1M tokens">
                  PASS
                </td>
              </tr>
              <tr>
                <td className="dev mono">Unsloth UD-Q4_K_M (qwen4_fast_iq)</td>
                <td className="num mono">
                  <span className="v">79.8%</span>
                  <span className="u">345 t/s (8K cap)</span>
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono hi">PASS</td>
              </tr>
              <tr>
                <td className="dev mono">GSQ-RCO-IQ3_XXS (12–48 GB / Mac)</td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono muted">
                  <NA />
                </td>
                <td className="num mono">89.0–92.7%</td>
                <td className="num mono">98.0%</td>
                <td className="num mono hi" title="Verified 2K–1M tokens">
                  PASS
                </td>
              </tr>
            </tbody>
          </table>
        </TableWrap>
        <p className="foot">
          *<span className="mono">--fp6</span> GPQA Diamond 84.34% (167/198) uses Qwen4 official sampling (
          <span className="mono">temp=1.0, top_p=0.95, top_k=20</span>, <span className="mono">32K</span> cap,{' '}
          <span className="mono">avg@1</span>) across 1.42M tokens at 411.1 tok/s weighted avg / 533.4 tok/s median /
          907.8 tok/s peak; accuracy on the 178 non-truncated answers is 163/178 (91.57%; 20/198 hit the 32K cap).
          Qwen&apos;s published BF16 ref (86.9%) uses a 64K <span className="mono">avg@4</span> budget. Under the
          stricter 8K greedy cap, <span className="mono">--fp6</span> scored 75.3% (142/152 = 93.4% non-truncated)
          and <span className="mono">UD-Q4_K_M</span> scored 79.8%. 1M Needle PASS spans 2K–1M context. — = not
          measured.
        </p>
        <p id="fn-he" className="foot">
          † HumanEval-164 pass@1 above is from the canonical Dec 8 multi-GPU harness (
          <span className="mono">benchmarks/multi_gpu/rtx5090</span>): <span className="mono">--fp6</span> 90.9%
          (149/164) @ 1,371 tok/s · <span className="mono">--fp4</span> 90.2% (148/164) @ 1,480 tok/s. On the
          matched Wave 21 BF16-head ablation harness (<span className="mono">benchmarks/r4_final_acc_humaneval164.txt</span>{' '}
          vs <span className="mono">benchmarks/rtx5090_ablation_humaneval164.txt</span>),{' '}
          <span className="mono">--fp6</span> scored 94.5% (155/164) vs 92.7% (152/164) BF16-head ref, and GSM8K
          98.5% (197/200) vs 98.5%–99.0% BF16-head ref. For strict apples-to-apples fidelity vs official uncompressed{' '}
          <span className="mono">Qwen/Qwen4-35B-A3B</span> BF16, see Dual-Track KL Divergence below.
        </p>
      </section>

      <section className="block">
        <div className="block-head">
          <h2>Dual-track KL divergence vs uncompressed BF16</h2>
          <span className="block-kicker mono">lower = closer</span>
        </div>
        <p className="block-sub">
          Reference: <span className="mono">Qwen/Qwen4-35B-A3B</span> BF16 logits. Lower KLD and higher Top-k
          agreement mean closer to BF16. <ExtLink href={`${data.repoUrl}/blob/main/${KLD_RECEIPT}`}>Raw JSON receipt ↗</ExtLink>
        </p>

        <div className="kld-grid">
          <div className="kld-col">
            <p className="track-label mono">
              <span className="track-dot" aria-hidden="true" />
              WikiText-2 raw · 4,088 tok · BF16 PPL 9.0927
            </p>
            <TableWrap label="WikiText-2 raw KL Divergence vs BF16">
              <table className="table table-compact">
                <thead>
                  <tr>
                    <th>Quant</th>
                    <th className="num">Mean KLD</th>
                    <th className="num">PPL</th>
                    <th className="num">ΔPPL</th>
                    <th className="num">Top-1</th>
                    <th className="num">Top-5</th>
                  </tr>
                </thead>
                <tbody>
                  {KLD_WIKI.map((row) => (
                    <tr key={row.q}>
                      <td className="mono">{row.q}</td>
                      <td className={`num mono${Number(row.mean) === minWikiKld ? ' hi strong' : ''}`}>{row.mean}</td>
                      <td className="num mono">{row.ppl}</td>
                      <td className="num mono">{row.dppl}</td>
                      <td className="num mono">{row.top1}</td>
                      <td className="num mono">{row.top5}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
          </div>

          <div className="kld-col">
            <p className="track-label mono">
              <span className="track-dot" aria-hidden="true" />
              Assistant chat / coding / tool-use (assistant-masked) · 1,873 tok · BF16 PPL 1.9962
            </p>
            <TableWrap label="Assistant chat KL Divergence vs BF16">
              <table className="table table-compact">
                <thead>
                  <tr>
                    <th>Quant</th>
                    <th className="num">Mean KLD</th>
                    <th className="num">Median KLD</th>
                    <th className="num">PPL</th>
                    <th className="num">Top-1</th>
                    <th className="num">Top-5</th>
                  </tr>
                </thead>
                <tbody>
                  {KLD_CHAT.map((row) => (
                    <tr key={row.q}>
                      <td className="mono">{row.q}</td>
                      <td className={`num mono${Number(row.mean) === minChatKld ? ' hi strong' : ''}`}>{row.mean}</td>
                      <td className="num mono">{row.median}</td>
                      <td className="num mono">{row.ppl}</td>
                      <td className="num mono">{row.top1}</td>
                      <td className="num mono">{row.top5}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
          </div>
        </div>
        <p className="foot">
          On the chat track all three quants score a PPL below the BF16 reference (1.9962). This isn&apos;t a quality
          gain over BF16; KLD and Top-k agreement are the fidelity metrics.
        </p>
      </section>

      <section className="block">
        <div className="block-head">
          <h2>Hardware decode &amp; prefill speeds</h2>
          <span className="block-kicker mono">{uniqueGpuCount} real devices vs llama.cpp</span>
        </div>
        <p className="block-sub">
          Every number measured directly on physical hardware (single-stream greedy <span className="mono">temp=0</span>,
          100% <span className="mono">0</span>-diff parity). Click any device&apos;s log link for raw receipts.
        </p>
        <TableWrap label="Hardware Decode and Prefill Speeds">
          <table className="table table-hw">
            <thead>
              <tr>
                <th>Device</th>
                <th>Quant</th>
                <th className="num">Raw T=1</th>
                <th className="num">Avg Out</th>
                <th className="num">Peak</th>
                <th className="num">Prefill</th>
                <th className="num">llama.cpp</th>
                <th className="num">Speedup</th>
                <th className="num">Logs</th>
              </tr>
            </thead>
            <tbody>
              {data.gpus.map((g) => (
                <tr key={g.id}>
                  <td className="dev">
                    <span className="dev-name">{g.shortName}</span> <span className="muted mono">{g.vramLabel}</span>
                    {g.category === 'apple_silicon' && (
                      <a className="dev-jump mono" href="#metal-w13" onClick={jumpToMetal}>
                        Wave 13 ↓
                      </a>
                    )}
                  </td>
                  <td className="mono">{fmtQuantShort(g.quant)}</td>
                  <td className="num mono">{fmtTps(g.rawT1)}</td>
                  <td className="num mono hi strong">{fmtTps(g.avgOut)}</td>
                  <td className="num mono">{fmtTps(g.peakOut)}</td>
                  <td className="num mono">{fmtTps(g.prefill)}</td>
                  <td className="num mono muted">{g.llamacpp?.tg256 ? fmtTps(g.llamacpp.tg256) : <NA />}</td>
                  <td className={`num mono${g.speedupAvg ? '' : ' muted'}`}>
                    {g.speedupAvg ? fmtMult(g.speedupAvg) : <NA />}
                  </td>
                  <td className="num">
                    <a
                      className="log-link"
                      href={`${data.repoUrl}/tree/main/${g.logPath}`}
                      target="_blank"
                      rel="noreferrer"
                      aria-label={`${g.name} raw logs`}
                      title="Raw logs"
                    >
                      ↗
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      </section>

      <section className="block" id="metal-w13" tabIndex={-1}>
        <div className="block-head">
          <h2>Apple Silicon Metal 3.1 · Wave 13</h2>
          <span className="block-kicker mono">16 GB M2 Pro</span>
        </div>
        <p className="block-sub">
          <span className="mono">qwen4_fast_metal</span>, single arm64 binary.
        </p>
        <div className="metal-grid">
          {METAL_W13.map((item) => (
            <div className="metal-card" key={item.label}>
              <div className="metal-card-label">{item.label}</div>
              <div className="metal-card-val mono">{item.val}</div>
              {item.meta && <div className="metal-card-meta mono">{item.meta}</div>}
            </div>
          ))}
        </div>
        <p className="foot">
          Wave 12 overnight baseline: <span className="mono">{METAL_W12}</span> ·{' '}
          <ExtLink href={data.macStatus.specUrl}>MAC_METAL_SPEC.md ↗</ExtLink> ·{' '}
          <ExtLink href={`${data.repoUrl}/tree/main/benchmarks/apple_silicon/m2pro_16gb`}>Raw logs ↗</ExtLink>
        </p>
      </section>
    </div>
  );
}
