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

const STRATA_STDV1_ROWS = [
  {
    gpu: 'RTX 3070',
    spec: '8 GB · 300 W · EPYC 7302P',
    quant: 'IQ3_XXS · 32K',
    shortQ: '154.4', shortS: '128.2', shortWin: 'q' as const, shortDelta: '+20.5%',
    ttftQ: '0.162s', ttftS: '0.410s',
    k4Q: '140.2', k4S: '136.1', k4Delta: '+3.0%',
    k16Q: '142.3', k16S: '132.0', k16Delta: '+7.8%',
    pp16Q: '2,875', pp16S: '3,210', pp16Win: 's' as const,
    wall16Q: '9.27s', wall16S: '8.96s', wall16Win: 's' as const,
    sanQ: '11/12', sanS: '11/12', sanWin: 'tie' as const,
    g16Q: '176.4', g16S: '160.6', g16Delta: '+9.9%',
    s16Q: '167.8', s16S: '149.6', s16Delta: '+12.2%',
    log: 'benchmarks/a2a_8gb_rtx3070_iq3xxs',
  },
  {
    gpu: 'RTX 4070',
    spec: '12 GB · 200 W · EPYC 7F52',
    quant: 'IQ3_XXS · 64K',
    shortQ: '231.7', shortS: '217.9', shortWin: 'q' as const, shortDelta: '+6.3%',
    ttftQ: '0.070s', ttftS: '0.209s',
    k4Q: '209.7', k4S: '209.5', k4Delta: '+0.1%',
    k16Q: '205.0', k16S: '192.4', k16Delta: '+6.5%',
    pp16Q: '4,152', pp16S: '4,433', pp16Win: 's' as const,
    wall16Q: '6.45s', wall16S: '6.33s', wall16Win: 's' as const,
    sanQ: '10/12', sanS: '9/12', sanWin: 'q' as const,
    g16Q: '271.1', g16S: '248.8', g16Delta: '+9.0%',
    s16Q: '260.1', s16S: '235.8', s16Delta: '+10.3%',
    log: 'benchmarks/a2a_12gb_rtx4070_iq3xxs',
  },
  {
    gpu: 'RTX 3090',
    spec: '24 GB · 335 W · EPYC 7532',
    quant: 'UD-IQ4_XS · 64K',
    shortQ: '380.6', shortS: '299.7', shortWin: 'q' as const, shortDelta: '+27.0%',
    ttftQ: '0.029s', ttftS: '0.172s',
    k4Q: '308.8', k4S: '246.7', k4Delta: '+25.2%',
    k16Q: '313.9', k16S: '234.0', k16Delta: '+34.2%',
    pp16Q: '5,675', pp16S: '4,931', pp16Win: 'q' as const,
    wall16Q: '4.54s', wall16S: '5.46s', wall16Win: 'q' as const,
    sanQ: '10/12', sanS: '11/12', sanWin: 's' as const,
    g16Q: '428.0', g16S: '313.5', g16Delta: '+36.5%',
    s16Q: '416.9', s16S: '296.5', s16Delta: '+40.6%',
    log: 'benchmarks/a2a_rtx3090_ud_iq4xs',
  },
  {
    gpu: 'RTX 4090',
    spec: '24 GB · 300 W · EPYC 9654',
    quant: 'UD-IQ4_XS · 64K',
    shortQ: '446.8', shortS: '399.2', shortWin: 'q' as const, shortDelta: '+11.9%',
    ttftQ: '0.019s', ttftS: '0.100s',
    k4Q: '362.9', k4S: '337.5', k4Delta: '+7.5%',
    k16Q: '368.9', k16S: '342.3', k16Delta: '+7.8%',
    pp16Q: '11,273', pp16S: '9,209', pp16Win: 'q' as const,
    wall16Q: '2.84s', wall16S: '3.28s', wall16Win: 'q' as const,
    sanQ: '11/12', sanS: '11/12', sanWin: 'tie' as const,
    g16Q: '524.7', g16S: '453.9', g16Delta: '+15.6%',
    s16Q: '497.1', s16S: '419.6', s16Delta: '+18.5%',
    log: 'benchmarks/a2a_rtx4090_ud_iq4xs',
  },
  {
    gpu: 'RTX 5090',
    spec: '32 GB · 450 W · EPYC 7C13',
    quant: 'UD-IQ4_XS · 64K',
    shortQ: '495.7', shortS: '496.1', shortWin: 's' as const, shortDelta: '-0.1%',
    ttftQ: '0.016s', ttftS: '0.183s',
    k4Q: '469.7', k4S: '443.6', k4Delta: '+5.9%',
    k16Q: '443.2', k16S: '424.6', k16Delta: '+4.4%',
    pp16Q: '14,808', pp16S: '11,539', pp16Win: 'q' as const,
    wall16Q: '2.26s', wall16S: '2.64s', wall16Win: 'q' as const,
    sanQ: '11/12', sanS: '11/12', sanWin: 'tie' as const,
    g16Q: '589.7', g16S: '570.2', g16Delta: '+3.4%',
    s16Q: '565.4', s16S: '525.4', s16Delta: '+7.6%',
    log: 'benchmarks/a2a_rtx5090_ud_iq4xs',
  },
] as const;

const H2H_ACC_ROWS = [
  {
    bench: 'HumanEval-164 (no-think)',
    hw: 'RTX 4070 12 GB · IQ3_XXS',
    qScore: '150/164 (91.46%)', qSpeed: '464.8 t/s · 80.2s',
    sScore: '150/164 (91.46%)', sSpeed: '368.5 t/s · 124.1s',
    accWin: 'tie' as const, speedWin: 'q' as const,
    note: 'Exact 0.00% tie · 1.55× faster (-35.4% wall)',
  },
  {
    bench: 'HumanEval-164 (no-think)',
    hw: 'RTX 5090 450 W · UD-IQ4_XS',
    qScore: '150/164 (91.46%)', qSpeed: '1,368.9 t/s · 26.0s',
    sScore: '151/164 (92.07%)', sSpeed: '855.3 t/s · 57.1s',
    accWin: 's' as const, speedWin: 'q' as const,
    note: '-0.61% (1 prob) · 2.20× faster (-54.5% wall)',
  },
  {
    bench: 'GSM8K-200 (no-think)',
    hw: 'RTX 5090 450 W · UD-IQ4_XS',
    qScore: '192/200 (96.00%)', qSpeed: '711.0 t/s · 66.5s',
    sScore: '193/200 (96.50%)', sSpeed: '680.6 t/s · 91.9s',
    accWin: 's' as const, speedWin: 'q' as const,
    note: '-0.50% (1 prob) · 1.38× faster (-27.6% wall)',
  },
  {
    bench: 'LiveCodeBench v6 (175, low)*',
    hw: 'RTX 5090 400 W* · UD-IQ4_XS',
    qScore: '85/175 (48.57%)', qSpeed: '525.4 t/s · 1,336.0s',
    sScore: '86/175 (49.14%)', sSpeed: '547.9 t/s · 1,231.0s',
    accWin: 's' as const, speedWin: 's' as const,
    note: '-0.57% (1 prob; Med 27/52 vs 25/52) · +8.5% wall (67 vs 12 8K caps)',
  },
  {
    bench: 'BFCL v3 (1,240 tools, low)*',
    hw: 'RTX 5090 400 W* · UD-IQ4_XS',
    qScore: '1,060/1,240 (85.48%)', qSpeed: '529.2 t/s · 423.0s',
    sScore: '1,064/1,240 (85.81%)', sSpeed: '487.8 t/s · 529.9s',
    accWin: 's' as const, speedWin: 'q' as const,
    note: '-0.33% (4 cases) · 1.25× faster (-20.2% wall)',
  },
  {
    bench: '10,240-tok Feature Build*',
    hw: 'RTX 5090 400 W* · UD-IQ4_XS',
    qScore: '17.15s (22.0 GiB)', qSpeed: '13,026 ptok',
    sScore: '17.19s (21.2 GiB)', sSpeed: '13,055 ptok',
    accWin: 'q' as const, speedWin: 'q' as const,
    note: 'Dead heat (-0.2% wall) · 13,026 vs 13,055 ptok template diff',
  },
] as const;

const BASALT_ROWS = [
  { metric: '16P Cold Greedy (micro / macro)', basalt: '727.5 / 789.1 t/s', fp4: '669.3 / 733.2 t/s', fp6: '634.3 / 681.2 t/s', win: 'b' as const },
  { metric: '16P Cold Sample (micro / macro)', basalt: '708.9 / 760.5 t/s', fp4: '626.7 / 687.0 t/s', fp6: '599.0 / 643.6 t/s', win: 'b' as const },
  { metric: '16P Greedy Edit / Sample Edit', basalt: '1,092.6 / 1,093.5', fp4: '1,186.1 (+8.6%) / 1,080.5', fp6: '971.5 / 947.4', win: 'split' as const },
  { metric: 'standard-v1 Short (dec / TTFT / total)', basalt: '574.4 / 0.119s / 1.01s', fp4: '562.7 / 0.022s (5.4×) / 0.93s', fp6: '559.9 / 0.022s / 0.94s', win: 'split' as const },
  { metric: 'standard-v1 4K (dec / pp / total)', basalt: '588.5 / 32,784 / 0.99s', fp4: '396.5 / 16,046 / 1.54s', fp6: '414.3 / 15,014 / 1.50s', win: 'b' as const },
  { metric: 'standard-v1 16K (dec / pp / total)', basalt: '526.0 / 37,088 / 1.42s', fp4: '403.0 / 15,004 / 2.36s', fp6: '439.2 / 14,136 / 2.32s', win: 'b' as const },
  { metric: 'standard-v1 Sanity', basalt: '9/12', fp4: '9/12', fp6: '10/12', win: 'fp6' as const },
  { metric: '10,240-tok Feature Build (13K prompt)', basalt: '12.14s (21.0 GiB)', fp4: '15.45s (25.9 GiB)', fp6: '16.59s (26.6 GiB)', win: 'b' as const },
  { metric: 'Idle Server VRAM', basalt: '20.8 GiB (21,256 MiB)', fp4: '25.9 GiB (26,550 MiB)', fp6: '26.6 GiB (27,200 MiB)', win: 'b' as const },
] as const;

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

      <section className="block" id="a2a-strata">
        <div className="block-head">
          <h2>5-Card Apples-to-Apples vs Official Strata v0.2.29</h2>
          <span className="block-kicker mono">Same Quant · Same Machine · 0-Diff Audited</span>
        </div>
        <p className="block-sub">
          Identical physical hardware, quantization tier (<span className="mono">IQ3_XXS</span> on 8/12 GB,{' '}
          <span className="mono">UD-IQ4_XS</span> on 24/32 GB), context window (<span className="mono">32K</span> /{' '}
          <span className="mono">64K</span>), and INT8 KV cache. <span className="mono">qwen4_fast_iq</span> ran{' '}
          <span className="mono">--mode hybrid</span> (DFlash2 <span className="mono">df_vocab=98304</span>,{' '}
          <span className="mono">df_conf=0.0</span> + SamLookup burst verify up to <span className="mono">T=128</span> /{' '}
          <span className="mono">T=8</span>); Strata v0.2.29 (engine 0.1.77) ran official{' '}
          <span className="mono">--draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.35</span> (
          <span className="mono">106,299</span> vocab) with all default per-arch speed switches ON.
        </p>

        <TableWrap label="5-Card Apples-to-Apples vs Strata v0.2.29">
          <table className="table">
            <thead>
              <tr>
                <th>GPU (Power · CPU)</th>
                <th>Quant &amp; Ctx</th>
                <th className="num">std-v1 Short</th>
                <th className="num">Short TTFT</th>
                <th className="num">std-v1 4K</th>
                <th className="num">std-v1 16K</th>
                <th className="num">16K Wall</th>
                <th className="num">16P Greedy</th>
                <th className="num">16P Sample</th>
                <th className="num">Sanity</th>
                <th className="num">Logs</th>
              </tr>
            </thead>
            <tbody>
              {STRATA_STDV1_ROWS.map((r) => (
                <tr key={r.gpu}>
                  <td className="dev">
                    <span className="dev-name">{r.gpu}</span> <span className="muted mono">{r.spec}</span>
                  </td>
                  <td className="mono">{r.quant}</td>
                  <td className="num mono">
                    <span className={r.shortWin === 'q' ? 'v hi strong' : 'v'}>{r.shortQ}</span>
                    <span className="u">
                      vs <span className={r.shortWin === 's' ? 'strong' : ''}>{r.shortS}</span> ({r.shortDelta})
                    </span>
                  </td>
                  <td className="num mono">
                    <span className="v hi strong">{r.ttftQ}</span>
                    <span className="u">vs {r.ttftS}</span>
                  </td>
                  <td className="num mono">
                    <span className="v hi strong">{r.k4Q}</span>
                    <span className="u">vs {r.k4S} ({r.k4Delta})</span>
                  </td>
                  <td className="num mono">
                    <span className="v hi strong">{r.k16Q}</span>
                    <span className="u">vs {r.k16S} ({r.k16Delta})</span>
                  </td>
                  <td className="num mono">
                    <span className={r.wall16Win === 'q' ? 'v hi strong' : 'v'}>{r.wall16Q}</span>
                    <span className="u">
                      vs <span className={r.wall16Win === 's' ? 'strong' : ''}>{r.wall16S}</span>
                    </span>
                  </td>
                  <td className="num mono">
                    <span className="v hi strong">{r.g16Q}</span>
                    <span className="u">vs {r.g16S} ({r.g16Delta})</span>
                  </td>
                  <td className="num mono">
                    <span className="v hi strong">{r.s16Q}</span>
                    <span className="u">vs {r.s16S} ({r.s16Delta})</span>
                  </td>
                  <td className="num mono">
                    <span className={r.sanWin === 'q' ? 'v hi strong' : 'v'}>{r.sanQ}</span>
                    <span className="u">
                      vs <span className={r.sanWin === 's' ? 'strong' : ''}>{r.sanS}</span>
                    </span>
                  </td>
                  <td className="num">
                    <a
                      className="log-link"
                      href={`${data.repoUrl}/tree/main/${r.log}`}
                      target="_blank"
                      rel="noreferrer"
                      aria-label={`${r.gpu} A2A receipts`}
                      title="Raw A2A receipts"
                    >
                      ↗
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>

        <TableWrap label="Head-to-Head Accuracy vs Strata v0.2.29">
          <table className="table table-compact" style={{ marginTop: '1rem' }}>
            <thead>
              <tr>
                <th>Head-to-Head Quality (temp=0.0)</th>
                <th>Hardware &amp; Quant</th>
                <th className="num">qwen4_fast_iq</th>
                <th className="num">Strata v0.2.29</th>
                <th>Accuracy Δ &amp; Wall-Clock</th>
              </tr>
            </thead>
            <tbody>
              {H2H_ACC_ROWS.map((r) => (
                <tr key={r.bench + r.hw}>
                  <td className="dev">{r.bench}</td>
                  <td className="mono muted">{r.hw}</td>
                  <td className="num mono">
                    <span className={r.accWin === 'q' ? 'v hi strong' : 'v'}>{r.qScore}</span>
                    <span className={r.speedWin === 'q' ? 'u hi' : 'u'}>{r.qSpeed}</span>
                  </td>
                  <td className="num mono">
                    <span className={r.accWin === 's' ? 'v strong' : 'v'}>{r.sScore}</span>
                    <span className={r.speedWin === 's' ? 'u strong' : 'u'}>{r.sSpeed}</span>
                  </td>
                  <td className="mono">{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>

        <p className="foot">
          Byte-identical Shard 1 SHA-256 verified on 3070/4070 (<span className="mono">6c9edd5ee7913f23</span>) and
          4090/5090 (<span className="mono">513d029c8c267ee0</span>); 3090 ran Unsloth{' '}
          <span className="mono">UD-IQ4_XS</span> (separate <span className="mono">qwen4_shard1_sha256.txt</span> not
          saved). All 5 cards passed <span className="mono">128/128 (0-DIFF)</span> Gate A parity (<span className="mono">4/4</span>{' '}
          post-fix on 4090/5090), tied <span className="mono">53/60</span> on <span className="mono">standard-v1</span>{' '}
          sanity (<span className="mono">20/20</span> tool calls on both), and tokenized{' '}
          <span className="mono">standard-v1</span> identically (<span className="mono">48 / 4,064 / 16,358</span>).
          Disclosures: Strata enabled non-bit-exact <span className="mono">ADAPT_FETCH</span> on ≤16 GB cards,{' '}
          <span className="mono">--kv-resident 16384</span> (4070) / <span className="mono">32768</span> (4090), and
          logged <span className="mono">RLIMIT_MEMLOCK=0</span> on container hosts (up to 6% PLE-lock delta). *LCB v6,
          BFCL v3, and 10K Feature Build ran on the earlier 400 W 5090 host. Full disclosures &amp;{' '}
          <span className="mono">cuobjdump</span> spill audit:{' '}
          <ExtLink href={`${data.repoUrl}/blob/main/docs/BENCHMARKS.md#2-5-card-apples-to-apples-vs-strata-v0229--blackwell-basalt-v072-v031`}>
            docs/BENCHMARKS.md ↗
          </ExtLink>
          .
        </p>
      </section>

      <section className="block" id="a2a-basalt">
        <div className="block-head">
          <h2>Blackwell-Only Comparison: Basalt v0.7.2 vs qwen4_fast</h2>
          <span className="block-kicker mono">RTX 5090 32 GB · 575 W · Honest Receipt</span>
        </div>
        <p className="block-sub">
          Measured on the exact same RTX 5090 (575 W, Ryzen 9 7945HX, PCIe Gen5 x16, CUDA 13.0 /{' '}
          <span className="mono">V13.0.88</span>). Basalt v0.7.2 ran <span className="mono">NVFP4</span> (
          <span className="mono">kv=int8</span>, <span className="mono">spec=8</span>, <span className="mono">10.7 GiB</span>{' '}
          PLE, <span className="mono">19.1 GiB</span> CUDA weights); <span className="mono">qwen4_fast</span> ran{' '}
          <span className="mono">sm_120a</span> <span className="mono">--mode hybrid --kv fp8</span> (
          <span className="mono">19.07 GiB</span> FP8 PLE, <span className="mono">22.44 GiB</span> trunk+DFlash2 GPU
          weights).{' '}
          <ExtLink href={`${data.repoUrl}/tree/main/benchmarks/a2a_rtx5090_nvfp4_vs_basalt`}>
            Raw receipts ↗
          </ExtLink>
        </p>
        <TableWrap label="RTX 5090 Basalt v0.7.2 vs qwen4_fast NVFP4/MXFP6">
          <table className="table table-compact">
            <thead>
              <tr>
                <th>Metric (RTX 5090 575 W)</th>
                <th className="num">Basalt v0.7.2 (NVFP4)</th>
                <th className="num">qwen4_fast --fp4</th>
                <th className="num">qwen4_fast --fp6 (BF16 lm_head)</th>
              </tr>
            </thead>
            <tbody>
              {BASALT_ROWS.map((r) => (
                <tr key={r.metric}>
                  <td className="dev">{r.metric}</td>
                  <td className={`num mono${r.win === 'b' ? ' strong' : ''}`}>{r.basalt}</td>
                  <td className={`num mono${r.win === 'split' ? ' hi' : ''}`}>{r.fp4}</td>
                  <td className={`num mono${r.win === 'fp6' ? ' hi strong' : ''}`}>{r.fp6}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
        <p className="foot">
          Honest summary: Basalt v0.7.2 wins Blackwell-only NVFP4 35K prefill, overall 5090 NVFP4 decode (
          <span className="mono">708.9–727.5</span> vs <span className="mono">626.7–669.3 tok/s</span>), sample Edit (
          <span className="mono">1,093.5</span> vs <span className="mono">1,080.5</span>), 10K generation (
          <span className="mono">12.14s</span> vs <span className="mono">15.45s</span>), and lower VRAM (
          <span className="mono">20.8</span> vs <span className="mono">25.9 GiB</span> idle).{' '}
          <span className="mono">qwen4_fast</span> leads on short-prompt TTFT (<span className="mono">0.022s</span> vs{' '}
          <span className="mono">0.119s</span>, <span className="mono">5.4×</span> faster) and short total latency (
          <span className="mono">0.93s</span> vs <span className="mono">1.01s</span>), greedy Edit (
          <span className="mono">+8.6%</span>), <span className="mono">--fp6</span> sanity (
          <span className="mono">10/12</span> vs <span className="mono">9/12</span>) &amp; exact BF16{' '}
          <span className="mono">lm_head</span>, and cross-generation Ampere/Ada/Hopper/Blackwell + Apple Silicon Metal
          3.1 support.
        </p>
      </section>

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
                <td className="dev mono">GSQ-RCO-IQ3_XXS (8–48 GB / Mac)</td>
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
          Standalone <span className="mono">qwen4_fast</span> fidelity vs{' '}
          <span className="mono">Qwen/Qwen4-35B-A3B</span> BF16 logits (<span className="mono">UD-IQ4_XS</span>,{' '}
          <span className="mono">--fp4</span>, and Strata engine KLD not measured in this file). Lower KLD and higher
          Top-k agreement mean closer to BF16.{' '}
          <ExtLink href={`${data.repoUrl}/blob/main/${KLD_RECEIPT}`}>Raw JSON receipt ↗</ExtLink>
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
