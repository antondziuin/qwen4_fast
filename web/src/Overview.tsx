import { Fragment, ReactNode, useMemo, useRef, useState } from 'react';
import { GpuBenchmark } from './types';
import {
  CategoryKey,
  CopyButton,
  ExtLink,
  LINUX_INSTALL,
  NA,
  RELEASES_URL,
  Segmented,
  WIN_INSTALL,
  data,
  fmtExperts,
  fmtMaxCtxDetail,
  fmtMaxCtxShort,
  fmtMult,
  fmtQuantShort,
  fmtSpeedRef,
  fmtTps,
  prefersReducedMotion,
} from './shared';

/* ------------------------------------------------------------------ */
/* Static content                                                      */
/* ------------------------------------------------------------------ */

type DemoKey = 'code' | 'long' | 'chat';
type ChatViewKey = 'artifacts' | 'workspace' | 'light';

const DEMO_TABS: { value: DemoKey; label: ReactNode }[] = [
  {
    value: 'code',
    label: (
      <>
        vs Strata · Code <span className="seg-meta">1.0×</span>
      </>
    ),
  },
  {
    value: 'long',
    label: (
      <>
        vs Strata · 20K Debug <span className="seg-meta">1.0×</span>
      </>
    ),
  },
  {
    value: 'chat',
    label: (
      <>
        Local Chat UI <span className="seg-meta">Preview</span>
      </>
    ),
  },
];

const SHOTS: Record<ChatViewKey, { src: string; alt: string; title: string }> = {
  artifacts: {
    src: '/demos/chat_ui_artifact_split.png',
    alt: 'qwen4_fast local chat UI in dark mode with web search citations and a live HTML artifact split pane',
    title: 'Build an animated status card',
  },
  workspace: {
    src: '/demos/chat_ui_workspace_dark.png',
    alt: 'qwen4_fast local chat UI workspace home with projects sidebar and starter prompts',
    title: 'New chat',
  },
  light: {
    src: '/demos/chat_ui_light.png',
    alt: 'qwen4_fast local chat UI in light mode with C++ syntax highlighting and message branching',
    title: 'CUDA kernels / Build an animated status card',
  },
};

const DEMO_CAPTIONS: Record<DemoKey, ReactNode> = {
  code: (
    <>
      Unedited 1.0× real-time side-by-side on 1× RTX 3090 using identical SHA-256 verified{' '}
      <span className="mono">UD-IQ4_XS</span> weights (64K INT8 KV, <span className="mono">temp=0</span>,{' '}
      <span className="mono">512</span> tokens, Python LRU+TTL cache): <span className="mono">qwen4_fast</span> finishes
      in <span className="mono">1.05 s</span> vs <span className="mono">Strata v0.2.29</span> in{' '}
      <span className="mono">1.81 s</span>.
    </>
  ),
  long: (
    <>
      Unedited 1.0× real-time side-by-side on 1× RTX 3090 using identical <span className="mono">UD-IQ4_XS</span>{' '}
      weights on a cold <span className="mono">20,467</span>-token multi-file codebase debugging prompt (+{' '}
      <span className="mono">512</span> tokens): <span className="mono">qwen4_fast</span> finishes in{' '}
      <span className="mono">4.95 s</span> vs <span className="mono">Strata v0.2.29</span> in{' '}
      <span className="mono">5.81 s</span>.
    </>
  ),
  chat: (
    <>
      Built-in single-file browser workspace served by <span className="mono">tools/serve.py</span> on{' '}
      <span className="mono">127.0.0.1:8080</span> with live HTML/SVG/Mermaid artifact split preview, message branching,
      and light/dark modes — or connect Strata Desktop, Unsloth Studio, Cherry Studio, or Open WebUI directly below.
    </>
  ),
};

/* Inline 16px stroke icons — no icon library dependency. */
const Icon = {
  artifact: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
      <path d="M10 3.5v13M5.5 7.5h2M5.5 10h2" />
    </svg>
  ),
  agent: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M3.5 5.5l4 4.5-4 4.5M10 14.5h6.5" />
    </svg>
  ),
  parity: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M3.5 7.5h13M3.5 12.5h13" />
      <circle cx="16.5" cy="7.5" r="0.4" />
    </svg>
  ),
  chip: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="5" y="5" width="10" height="10" rx="1.5" />
      <path d="M8 2.5v2.5M12 2.5v2.5M8 15v2.5M12 15v2.5M2.5 8H5M2.5 12H5M15 8h2.5M15 12h2.5" />
    </svg>
  ),
};

const CAPABILITIES: { icon: ReactNode; title: string; body: ReactNode }[] = [
  {
    icon: Icon.artifact,
    title: 'Live artifacts & branching',
    body: 'HTML / SVG / Mermaid split preview, plus message edit branches.',
  },
  {
    icon: Icon.agent,
    title: 'Agents & chat apps ready',
    body: (
      <>
        OpenCode, Claude Code, Codex via <span className="mono">qwen4 connect</span>, plus Cherry Studio &amp; Open WebUI via <span className="mono">/v1</span>.
      </>
    ),
  },
  {
    icon: Icon.parity,
    title: '0-diff speculative engine',
    body: 'DFlash2 + Hybrid verified bit-identical to nospec at temp=0.',
  },
  {
    icon: Icon.chip,
    title: 'Open weights, native speed',
    body: (
      <>
        <span className="mono">12.2 MiB</span> CUDA / <span className="mono">138 KiB</span> Metal · zero PyTorch ·
        Apache-2.0.
      </>
    ),
  },
];

/* 12–16 GB GeForce speed range, computed straight from benchmarks.json. */
const midTier = data.gpus.filter((g) => g.category === 'consumer' && g.vramGb >= 12 && g.vramGb <= 16);
const midMin = Math.min(...midTier.map((g) => g.avgOut));
const midMax = Math.max(...midTier.map((g) => g.avgOut));
const rtx5090Fp6 = data.gpus.find((g) => g.id === 'rtx5090_fp6');

type Tier = {
  key: string;
  range: string;
  title: string;
  devices: string;
  quants: string[];
  facts: ReactNode[];
  muted?: boolean;
  badge?: string;
};

const TIERS: Tier[] = [
  {
    key: '32',
    range: '32 GB+',
    title: 'Blackwell',
    devices: 'RTX 5090 · RTX PRO 4500',
    quants: ['NVFP4 + MXFP6 (--fp6)', 'UD-Q4_K_M'],
    badge: 'Max quality',
    facts: [
      <>
        Up to <b className="mono">{fmtTps(rtx5090Fp6?.avgOut)} tok/s</b> avg on <span className="mono">--fp6</span>{' '}
        (HE-164)
      </>,
      <>
        <b className="mono">84.3%</b> GPQA Diamond (32K sampled)
      </>,
      <>
        <b className="mono">0.0319</b> chat KLD (<span className="mono">0.0214</span> on UD-Q4_K_M)
      </>,
      <>Exact BF16 lm_head · up to 1M context</>,
    ],
  },
  {
    key: '24',
    range: '24–48 GB',
    title: 'NVIDIA & 24 GB+ Mac',
    devices: 'RTX 3090 · 4090 · L40S · A6000',
    quants: ['Unsloth UD-IQ4_XS', 'IQ3_XXS'],
    badge: '4-bit default',
    facts: [
      <>
        <b className="mono">95.1%</b> HE-164 (<span className="mono">156/164</span>) at{' '}
        <b className="mono">560 tok/s</b> avg on RTX 3090
      </>,
      <>
        <b className="mono">10,240 / 10,240</b> experts in 24 GB VRAM (<span className="mono">22.0 / 23.6 GiB</span>, 64K INT8 KV)
      </>,
      <>
        <b className="mono">164/164</b> 0-diff parity · <span className="mono">667 tok/s</span> Hybrid code edit
      </>,
      <>Unsloth&apos;s Apache-2.0 4-bit weights on native qwen4_fast_iq kernels — zero Unsloth runtime</>,
    ],
  },
  {
    key: '16',
    range: '12–16 GB',
    title: 'NVIDIA & 16 GB Mac',
    devices: 'RTX 4070 · 5070 · 4080 · 5080 · M2 Pro',
    quants: ['GSQ-RCO-IQ3_XXS'],
    badge: '3-bit fit',
    facts: [
      <>3-bit mixed precision with Q6_K lm_head, sized to fit 12–16 GB</>,
      <>
        <b className="mono">0.0543</b> chat KLD · <span className="mono">0.1835</span> WikiText-2
      </>,
      <>
        <b className="mono">89.0–92.7%</b> HE-164 · <b className="mono">98.0%</b> GSM8K
      </>,
      <>
        <b className="mono">
          {fmtTps(midMin)}–{fmtTps(midMax)} tok/s
        </b>{' '}
        avg across {midTier.length} GeForce cards
      </>,
    ],
  },
  {
    key: '8',
    range: '8 GB',
    title: 'Hybrid CPU+PCIe offload',
    devices: 'RTX 3070 · 4060',
    quants: ['GSQ-RCO-IQ3_XXS'],
    badge: 'Wave 12.5',
    facts: [
      <>
        <b className="mono">154.4 tok/s</b> <span className="mono">standard-v1</span> short (<b className="mono">+20.5%</b> vs Strata) ·{' '}
        <b className="mono">176.4</b> greedy / <b className="mono">167.8</b> sample 16P
      </>,
      <>
        <b className="mono">37.4%</b> hot experts in VRAM (<span className="mono">7.46 / 7.66 GiB</span>) + exact AVX2/PCIe co-exec
      </>,
      <>
        <b className="mono">3/3 128/128</b> 0-diff parity · <span className="mono">32K</span> INT8 KV
      </>,
      <>
        <span className="mono">22.96 GiB</span> host RAM buffers (<b className="mono">32–64 GB</b> RAM rec.; verified on 125 GiB host)
      </>,
    ],
  },
];

const CATEGORY_LABELS: Record<CategoryKey, string> = {
  consumer: 'Home',
  workstation: 'Workstation',
  apple_silicon: 'Apple Silicon',
};

const CATEGORY_ORDER: CategoryKey[] = ['consumer', 'workstation', 'apple_silicon'];

interface GpuGroup {
  shortName: string;
  category: CategoryKey;
  vramLabel: string;
  variants: GpuBenchmark[];
  best: GpuBenchmark;
}

/* ------------------------------------------------------------------ */
/* Hero                                                                */
/* ------------------------------------------------------------------ */

function Hero() {
  const [osTab, setOsTab] = useState<'linux' | 'windows'>(() =>
    typeof navigator !== 'undefined' && /Win/i.test(navigator.userAgent) ? 'windows' : 'linux',
  );
  const cmd = osTab === 'windows' ? WIN_INSTALL : LINUX_INSTALL;

  return (
    <section className="hero" id="install">
      <div className="hero-grid" aria-hidden="true" />
      <div className="hero-inner">
        <a className="eyebrow mono" href={RELEASES_URL} target="_blank" rel="noreferrer">
          <span className="eyebrow-dot" aria-hidden="true" />
          v0.3.1 <span className="eyebrow-sep">·</span> Apache-2.0 <span className="eyebrow-sep">·</span> CUDA &amp;
          Apple Silicon
          <span className="eyebrow-arrow" aria-hidden="true">
            →
          </span>
        </a>

        <h1 className="hero-title">
          <span className="nowrap">Qwen4-35B-A3B,</span> compiled for your machine.
        </h1>
        <p className="hero-lead">
          One line installs a native build for your NVIDIA GPU or Mac, tuned to balance speed with quality.
        </p>

        <div className="install">
          <Segmented
            label="Operating system"
            size="sm"
            className="install-os"
            value={osTab}
            onChange={setOsTab}
            options={[
              { value: 'linux', label: 'Linux / macOS' },
              { value: 'windows', label: 'Windows PowerShell' },
            ]}
          />
          <div className="install-bar">
            <span className="install-prompt mono" aria-hidden="true">
              {osTab === 'windows' ? 'PS>' : '$'}
            </span>
            <code className="install-cmd mono">
              {cmd.split('/').map((part, i, arr) => (
                <Fragment key={i}>
                  {part}
                  {i < arr.length - 1 && (
                    <>
                      /<wbr />
                    </>
                  )}
                </Fragment>
              ))}
            </code>
            <CopyButton text={cmd} />
          </div>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Product showcase                                                    */
/* ------------------------------------------------------------------ */

function WindowChrome({ title, light, url = true }: { title: string; light?: boolean; url?: boolean }) {
  return (
    <div className={`win-bar ${light ? 'light' : ''}`}>
      <span className="win-dots" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      {url && (
      <span className="win-url mono">
        <svg viewBox="0 0 16 16" width="11" height="11" aria-hidden="true">
          <rect x="3.5" y="7" width="9" height="6.5" rx="1.3" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <path d="M5.5 7V5.2a2.5 2.5 0 0 1 5 0V7" fill="none" stroke="currentColor" strokeWidth="1.3" />
        </svg>
        127.0.0.1:8080
      </span>
      )}
      <span className="win-title">{title}</span>
    </div>
  );
}

function Showcase() {
  const [demo, setDemo] = useState<DemoKey>('code');
  const [chatView, setChatView] = useState<ChatViewKey>('artifacts');
  const reduce = prefersReducedMotion();
  const s = SHOTS[chatView];

  return (
    <section className="showcase" aria-labelledby="showcase-heading">
      <h2 id="showcase-heading" className="sr-only">
        Product showcase
      </h2>
      <Segmented label="Showcase view" className="showcase-tabs" value={demo} onChange={setDemo} options={DEMO_TABS} />

      <div className={`stage stage-${demo}`}>
        <div className="stage-glow" aria-hidden="true" />
        {demo === 'code' && (
          <figure className="win">
            <WindowChrome title="qwen4_fast vs Strata v0.2.29 · RTX 3090 UD-IQ4_XS · Code 1.0×" url={false} />
            <video
              key="a2a-code"
              className="win-media"
              src="/demos/a2a_rtx3090_code_1x.mp4"
              autoPlay={!reduce}
              muted
              loop={!reduce}
              playsInline
              controls
              width={1280}
              height={720}
            />
          </figure>
        )}
        {demo === 'long' && (
          <figure className="win">
            <WindowChrome title="qwen4_fast vs Strata v0.2.29 · RTX 3090 UD-IQ4_XS · 20K Codebase Debug 1.0×" url={false} />
            <video
              key="a2a-long"
              className="win-media"
              src="/demos/a2a_rtx3090_long16k_1x.mp4"
              autoPlay={!reduce}
              muted
              loop={!reduce}
              playsInline
              controls
              width={1280}
              height={720}
            />
          </figure>
        )}
        {demo === 'chat' && (
          <figure className="win">
            <WindowChrome title={s.title} light={chatView === 'light'} />
            <img
              className="win-img"
              src={s.src}
              alt={s.alt}
              width={1440}
              height={900}
              decoding="async"
            />
          </figure>
        )}
      </div>

      <div className="stage-caption">
        {demo === 'chat' && (
          <Segmented
            label="Local Chat UI view"
            size="sm"
            className="shot-switch"
            value={chatView}
            onChange={setChatView}
            options={[
              { value: 'artifacts', label: 'Artifacts' },
              { value: 'workspace', label: 'Workspace' },
              { value: 'light', label: 'Light' },
            ]}
          />
        )}
        <p>{DEMO_CAPTIONS[demo]}</p>
      </div>

      <ul className="caps">
        {CAPABILITIES.map((c) => (
          <li className="cap" key={c.title}>
            <span className="cap-icon">{c.icon}</span>
            <span className="cap-text">
              <span className="cap-title">{c.title}</span>
              <span className="cap-body">{c.body}</span>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Hardware tiers                                                      */
/* ------------------------------------------------------------------ */

function Tiers() {
  return (
    <section className="section" aria-labelledby="tiers-heading">
      <div className="section-head">
        <p className="eyebrow-text mono">Hardware</p>
        <h2 id="tiers-heading">Which quant runs on my machine?</h2>
        <p className="section-lead">
          The installer reads your VRAM and picks the build for you. Here is exactly what each tier gets — including
          where 3-bit trades fidelity for fit, and where we don&apos;t recommend running at all.
        </p>
      </div>

      <div className="tiers">
        {TIERS.map((t) => (
          <article className={`tier ${t.muted ? 'tier-muted' : ''}`} key={t.key}>
            <header className="tier-head">
              <div className="tier-range">{t.range}</div>
              {t.badge && <span className="tier-badge mono">{t.badge}</span>}
            </header>
            <div className="tier-title">{t.title}</div>
            <div className="tier-devices mono">{t.devices}</div>
            {t.quants.length > 0 && (
              <div className="tier-quants">
                {t.quants.map((q, i) => (
                  <span className={`quant mono ${i === 0 ? 'primary' : ''}`} key={q}>
                    {q}
                  </span>
                ))}
              </div>
            )}
            <ul className="tier-facts">
              {t.facts.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </article>
        ))}
      </div>

      <p className="tiers-note">
        Our engine runs open Apache-2.0 weights (including Unsloth dynamic GGUFs packed losslessly into{' '}
        <span className="mono">.q4iq</span>) — zero third-party runtime dependencies, 100% native CUDA &amp; Metal
        kernels.
      </p>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* GPU explorer                                                        */
/* ------------------------------------------------------------------ */

function Explorer() {
  const spotlightRef = useRef<HTMLDivElement>(null);

  const { groupsByCategory, availableCategories, maxAvgOut } = useMemo(() => {
    const byCat: Record<CategoryKey, GpuGroup[]> = { consumer: [], workstation: [], apple_silicon: [] };
    for (const cat of CATEGORY_ORDER) {
      const map = new Map<string, GpuBenchmark[]>();
      for (const item of data.gpus.filter((g) => g.category === cat)) {
        const list = map.get(item.shortName) ?? [];
        list.push(item);
        map.set(item.shortName, list);
      }
      const groups: GpuGroup[] = Array.from(map.entries()).map(([shortName, variants]) => {
        const sorted = [...variants].sort((a, b) => b.avgOut - a.avgOut);
        return { shortName, category: cat, vramLabel: sorted[0].vramLabel, variants: sorted, best: sorted[0] };
      });
      groups.sort((a, b) => b.best.avgOut - a.best.avgOut);
      byCat[cat] = groups;
    }
    return {
      groupsByCategory: byCat,
      availableCategories: CATEGORY_ORDER.filter((cat) => byCat[cat].length > 0),
      maxAvgOut: Math.max(...data.gpus.map((g) => g.avgOut), 1),
    };
  }, []);

  const [category, setCategory] = useState<CategoryKey>(availableCategories[0] ?? 'consumer');
  const [selectedId, setSelectedId] = useState<string>(
    groupsByCategory[availableCategories[0] ?? 'consumer']?.[0]?.best.id ?? data.gpus[0]?.id ?? '',
  );

  const activeGroups = groupsByCategory[category] ?? [];
  const selectedGroup =
    activeGroups.find((grp) => grp.variants.some((v) => v.id === selectedId)) ?? activeGroups[0];
  const selected = selectedGroup
    ? selectedGroup.variants.find((v) => v.id === selectedId) ?? selectedGroup.best
    : data.gpus[0];

  const handleCategoryChange = (next: CategoryKey) => {
    setCategory(next);
    const first = groupsByCategory[next]?.[0]?.best;
    if (first) setSelectedId(first.id);
  };

  const handleSelectGroup = (group: GpuGroup) => {
    if (!group.variants.some((v) => v.id === selected?.id)) setSelectedId(group.best.id);
    const el = spotlightRef.current;
    if (el && el.getBoundingClientRect().top < 64) {
      el.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
    }
  };

  const h2hMax = selected ? Math.max(selected.avgOut, selected.llamacpp?.tg256 ?? 0, 1) : 1;

  return (
    <section className="section" aria-labelledby="gpu-heading">
      <div className="section-head section-head-row">
        <div>
          <p className="eyebrow-text mono">Measured speed</p>
          <h2 id="gpu-heading">Your GPU</h2>
        </div>
        {availableCategories.length > 1 && (
          <Segmented
            label="GPU category"
            value={category}
            onChange={handleCategoryChange}
            options={availableCategories.map((cat) => ({
              value: cat,
              label: (
                <>
                  {CATEGORY_LABELS[cat]} <span className="seg-count mono">{groupsByCategory[cat].length}</span>
                </>
              ),
            }))}
          />
        )}
      </div>

      <div className="explorer">
        {selected && selectedGroup && (
          <div ref={spotlightRef} className="spotlight" aria-label="Selected hardware details" role="region">
            <div className="spotlight-head">
              <div>
                <h3 className="spotlight-name">{selected.shortName}</h3>
                <div className="spotlight-meta mono">
                  {selected.vramLabel} · {selected.arch}
                  {selected.powerW ? ` · ${selected.powerW}W` : ''}
                </div>
              </div>
              {selectedGroup.variants.length > 1 && (
                <Segmented
                  label="Precision mode"
                  size="sm"
                  value={selected.id}
                  onChange={setSelectedId}
                  options={selectedGroup.variants.map((v) => ({
                    value: v.id,
                    label: <span className="mono">{fmtQuantShort(v.quant)}</span>,
                  }))}
                />
              )}
            </div>

            <div className="spotlight-metric">
              <span className="spotlight-tps mono">{fmtTps(selected.avgOut)}</span>
              <span className="spotlight-unit mono">tok/s</span>
            </div>
            <div className="spotlight-label mono">{selected.avgOutLabel}</div>

            <p className="spotlight-sub">
              {selected.speedupAvg !== null ? (
                <>
                  <strong>{fmtMult(selected.speedupAvg)} faster</strong> than llama.cpp{' · '}
                </>
              ) : selected.llamacpp && selected.speedupPrefill !== null ? (
                <>
                  <strong>{fmtMult(selected.speedupPrefill)} faster prefill</strong> than llama.cpp{' · '}
                </>
              ) : null}
              {fmtSpeedRef(selected.speedSimilarTo)}
            </p>

            <div className="h2h">
              <div className="h2h-row">
                <span className="h2h-label ours mono">qwen4_fast</span>
                <div className="h2h-track">
                  <div className="h2h-fill ours" style={{ width: `${(selected.avgOut / h2hMax) * 100}%` }} />
                </div>
                <span className="h2h-val ours mono">{fmtTps(selected.avgOut)}</span>
              </div>
              {selected.llamacpp ? (
                <div className="h2h-row">
                  <span className="h2h-label mono">
                    llama.cpp{selected.llamacpp.ngl < 99 ? ` -ngl ${selected.llamacpp.ngl}` : ''}
                  </span>
                  <div className="h2h-track">
                    {selected.llamacpp.tg256 !== null && (
                      <div
                        className="h2h-fill base"
                        style={{ width: `${(selected.llamacpp.tg256 / h2hMax) * 100}%` }}
                      />
                    )}
                  </div>
                  <span className={`h2h-val mono ${selected.llamacpp.tg256 === null ? 'muted' : ''}`}>
                    {selected.llamacpp.tg256 !== null ? fmtTps(selected.llamacpp.tg256) : '— (see note)'}
                  </span>
                </div>
              ) : (
                <p className="h2h-missing">No llama.cpp baseline recorded for this card.</p>
              )}
            </div>

            <div className="spotlight-tags">
              <span className="tag mono">{fmtQuantShort(selected.quant)}</span>
              <span className="tag mono">{fmtMaxCtxShort(selected)}</span>
              <span className="tag mono">{fmtExperts(selected.expertsResident)}</span>
              <span className="tag mono">{selected.benchSimilarTo}</span>
            </div>

            {selected.notes && <p className="spotlight-note">{selected.notes}</p>}

            <details className="specs">
              <summary>Technical specs</summary>
              <dl className="specs-grid">
                <div className="spec-row">
                  <dt>Raw decode (T=1)</dt>
                  <dd className="mono">{fmtTps(selected.rawT1)} tok/s</dd>
                </div>
                <div className="spec-row">
                  <dt>Peak output</dt>
                  <dd className="mono">{fmtTps(selected.peakOut)} tok/s</dd>
                </div>
                <div className="spec-row">
                  <dt>Prompt prefill</dt>
                  <dd className="mono">{fmtTps(selected.prefill)} tok/s</dd>
                </div>
                <div className="spec-row">
                  <dt>VRAM used</dt>
                  <dd className="mono">{selected.vramUsedGiB}</dd>
                </div>
                <div className="spec-row wide">
                  <dt>Max context</dt>
                  <dd className="mono">{fmtMaxCtxDetail(selected)}</dd>
                </div>
                <div className="spec-row">
                  <dt>Disk footprint</dt>
                  <dd className="mono">~{selected.diskGb} GB</dd>
                </div>
                <div className="spec-row">
                  <dt>Parity</dt>
                  <dd className="mono">
                    {selected.exactParity}
                    {selected.hePass1 ? ` · HE ${selected.hePass1}` : ''}
                  </dd>
                </div>
                <div className="spec-row wide">
                  <dt>Settings</dt>
                  <dd className="mono">{selected.settings}</dd>
                </div>
                {selected.llamacpp && (
                  <div className="spec-row wide">
                    <dt>llama.cpp (-ngl {selected.llamacpp.ngl})</dt>
                    <dd className="mono">
                      {selected.llamacpp.tg256 !== null ? `${fmtTps(selected.llamacpp.tg256)} tg` : 'tg N/A'}
                      {selected.llamacpp.pp2048 !== null ? ` · ${fmtTps(selected.llamacpp.pp2048)} pp2K` : ''}
                    </dd>
                  </div>
                )}
              </dl>
            </details>

            <ExtLink className="spotlight-logs mono" href={`${data.repoUrl}/tree/main/${selected.logPath}`}>
              Raw logs ↗
            </ExtLink>
          </div>
        )}

        <div className="board">
          <div className="board-head mono" aria-hidden="true">
            <span>GPU</span>
            <span />
            <span className="num">tok/s</span>
            <span className="num" title="Average output speedup vs llama.cpp">Speedup</span>
          </div>
          <div className="board-list">
            {activeGroups.map((group) => {
              const isSelected = group.shortName === selectedGroup?.shortName;
              const rowItem = isSelected && selected ? selected : group.best;
              const pct = Math.max(2, (rowItem.avgOut / maxAvgOut) * 100);
              return (
                <button
                  key={group.shortName}
                  type="button"
                  className={`board-row ${isSelected ? 'active' : ''}`}
                  aria-pressed={isSelected}
                  onClick={() => handleSelectGroup(group)}
                >
                  <span className="board-id">
                    <span className="board-name">{group.shortName}</span>
                    <span className="board-vram mono">{group.vramLabel}</span>
                  </span>
                  <span className="board-bar" aria-hidden="true">
                    <span className="board-fill" style={{ width: `${pct}%` }} />
                  </span>
                  <span className="board-tps mono">{fmtTps(rowItem.avgOut)}</span>
                  <span className="board-mult mono">
                    {rowItem.speedupAvg !== null ? fmtMult(rowItem.speedupAvg) : <NA />}
                  </span>
                </button>
              );
            })}
          </div>
          <p className="board-foot">
            Average output per card, single stream. Bars scale to the fastest measured card.
          </p>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Bring your own UI                                                   */
/* ------------------------------------------------------------------ */

const BASE_URL = 'http://127.0.0.1:8080/v1';
const MODEL_ID = 'qwen4-35b-a3b';
const API_KEY = 'local';
const UI_GUIDE_URL = `${data.repoUrl}/blob/main/docs/THIRD_PARTY_UIS.md`;

const ENDPOINT: { label: string; value: string; note: string }[] = [
  { label: 'Base URL', value: BASE_URL, note: 'OpenAI-compatible' },
  { label: 'Model', value: MODEL_ID, note: 'auto-listed via /v1/models' },
  { label: 'API key', value: API_KEY, note: 'or your --phone token' },
];

type UiKey = 'strata' | 'unsloth' | 'cherry' | 'openwebui' | 'chatbox' | 'more';

interface UiGuide {
  key: UiKey;
  tab: ReactNode;
  name: string;
  kind: string;
  href: string;
  hrefLabel: string;
  steps: ReactNode[];
  fields: [string, string][];
  why: ReactNode;
  tip: ReactNode;
}

const Path = ({ children }: { children: ReactNode }) => <span className="byo-path">{children}</span>;

const FREE_VRAM = "Unload or stop the app's own local model first so two engines aren't competing for VRAM.";

const UI_GUIDES: UiGuide[] = [
  {
    key: 'strata',
    tab: 'Strata Desktop',
    name: 'Strata Desktop',
    kind: 'Desktop app · OpenAI Chat',
    href: 'https://github.com/Niko1221/Strata',
    hrefLabel: 'Niko1221/Strata',
    steps: [
      <>Stop Strata&apos;s built-in local engine so your GPU VRAM is free.</>,
      <>
        Open <Path>Settings → Models → Add custom connection</Path> and fill in the fields below.
      </>,
      <>
        Fetch / save models, then pick <span className="mono">{MODEL_ID}</span> in the chat model picker.
      </>,
    ],
    fields: [
      ['Display name', 'qwen4_fast'],
      ['Base URL', BASE_URL],
      ['Protocol', 'OpenAI Chat (openai-chat)'],
      ['API key', 'local (or blank)'],
      ['Reasoning format', 'auto'],
    ],
    why: 'You get Strata’s desktop chat, files, and live preview, with qwen4_fast doing the inference.',
    tip: <>Stop Strata&apos;s built-in engine before chatting so two engines aren&apos;t competing for VRAM.</>,
  },
  {
    key: 'unsloth',
    tab: 'Unsloth Studio',
    name: 'Unsloth Studio',
    kind: 'Desktop app · Model server',
    href: 'https://github.com/unslothai/unsloth',
    hrefLabel: 'unslothai/unsloth',
    steps: [
      <>Unload any local model inside Unsloth Studio to free VRAM.</>,
      <>
        Open <Path>Settings → Connections → Model Servers</Path> and add a <b>llama.cpp</b> or <b>vLLM</b>{' '}
        server (recommended), or <b>Custom</b> OpenAI-compatible.
      </>,
      <>Enter the base URL, key, and model below, then select it in chat.</>,
    ],
    fields: [
      ['Server type', 'llama.cpp / vLLM / Custom'],
      ['Base URL', BASE_URL],
      ['API key', API_KEY],
      ['Model', MODEL_ID],
    ],
    why: (
      <>
        You get Studio&apos;s full desktop UI (artifacts, branching / rewind, RAG, web search, MCP, sandboxed tools),
        with qwen4_fast doing the inference. The llama.cpp / vLLM types keep{' '}
        <span className="mono">chat_template_kwargs</span> and <span className="mono">top_k</span> /{' '}
        <span className="mono">min_p</span>, and Studio&apos;s tool-call healing stays on.
      </>
    ),
    tip: FREE_VRAM,
  },
  {
    key: 'cherry',
    tab: 'Cherry Studio',
    name: 'Cherry Studio',
    kind: 'Desktop app · OpenAI-compatible',
    href: 'https://cherry-ai.com',
    hrefLabel: 'cherry-ai.com',
    steps: [
      <>
        Open <Path>Settings → Model Providers → Add</Path> with Provider Type <b>OpenAI</b>.
      </>,
      <>Set the API host and key below.</>,
      <>
        Add the model <span className="mono">{MODEL_ID}</span> and select it in a chat.
      </>,
    ],
    fields: [
      ['Provider type', 'OpenAI'],
      ['API host', BASE_URL],
      ['API key', API_KEY],
      ['Model', MODEL_ID],
    ],
    why: 'qwen4_fast shows up as one more provider in Cherry Studio’s desktop chat, next to the ones you already use.',
    tip: FREE_VRAM,
  },
  {
    key: 'openwebui',
    tab: 'Open WebUI',
    name: 'Open WebUI',
    kind: 'Self-hosted web app · OpenAI API',
    href: 'https://openwebui.com',
    hrefLabel: 'openwebui.com',
    steps: [
      <>
        Open <Path>Admin Panel → Settings → Connections → OpenAI API</Path>.
      </>,
      <>
        Add <span className="mono">{BASE_URL}</span> with key <span className="mono">{API_KEY}</span>. Models come
        from <span className="mono">GET /v1/models</span>.
      </>,
      <>
        Or set it at launch: <span className="mono">OPENAI_API_BASE_URL={BASE_URL}</span>{' '}
        <span className="mono">OPENAI_API_KEY={API_KEY}</span>.
      </>,
    ],
    fields: [
      ['Connection', 'OpenAI API'],
      ['URL', BASE_URL],
      ['Key', API_KEY],
      ['In Docker Desktop', 'http://host.docker.internal:8080/v1'],
    ],
    why: 'You get a self-hosted, multi-user web chat on your LAN, with qwen4_fast doing the inference.',
    tip: (
      <>
        Open WebUI also defaults to port <span className="mono">8080</span>, so run it on another port (for example{' '}
        <span className="mono">-p 3000:8080</span> or <span className="mono">--port 3000</span>). On Linux Docker,
        use <span className="mono">--network=host</span>, because qwen4_fast listens on loopback only.
      </>
    ),
  },
  {
    key: 'chatbox',
    tab: 'Chatbox',
    name: 'Chatbox',
    kind: 'Desktop / mobile app · OpenAI-compatible',
    href: 'https://chatboxai.app',
    hrefLabel: 'chatboxai.app',
    steps: [
      <>
        Open <Path>Settings → Model Provider → Add Custom Provider</Path>.
      </>,
      <>
        Choose API Mode <b>OpenAI API Compatible</b> and set the host and key below.
      </>,
      <>
        Set the model to <span className="mono">{MODEL_ID}</span> and start chatting.
      </>,
    ],
    fields: [
      ['API mode', 'OpenAI API Compatible'],
      ['API host', BASE_URL],
      ['API key', API_KEY],
      ['Model', MODEL_ID],
    ],
    why: 'A lightweight chat client for desktop and phone, with qwen4_fast doing the inference.',
    tip: (
      <>
        On a phone, run <span className="mono">qwen4 --phone</span> and use its Tailscale / LAN URL and Bearer token
        instead of <span className="mono">127.0.0.1</span> / <span className="mono">local</span>.
      </>
    ),
  },
  {
    key: 'more',
    tab: (
      <>
        More <span className="seg-meta">/v1</span>
      </>
    ),
    name: 'Any OpenAI / Anthropic client',
    kind: 'Jan · AnythingLLM · LobeChat · LibreChat · Msty · Enchanted · SillyTavern',
    href: UI_GUIDE_URL,
    hrefLabel: 'docs/THIRD_PARTY_UIS.md',
    steps: [
      <>
        Start the server: <span className="mono">qwen4 chat</span> (or <span className="mono">python3 tools/serve.py</span>
        ).
      </>,
      <>
        In the app&apos;s custom-endpoint setting, enter the OpenAI base URL, or the Anthropic one if the app speaks the
        Anthropic API.
      </>,
      <>
        Use key <span className="mono">{API_KEY}</span> and model <span className="mono">{MODEL_ID}</span>.
      </>,
    ],
    fields: [
      ['OpenAI base URL', BASE_URL],
      ['Anthropic base URL', 'http://127.0.0.1:8080'],
      ['API key', API_KEY],
      ['Model', MODEL_ID],
    ],
    why: (
      <>
        One server speaks <span className="mono">/v1/chat/completions</span>, <span className="mono">/v1/responses</span>,
        and <span className="mono">/v1/messages</span>, so any client that speaks one of them can connect.
      </>
    ),
    tip: FREE_VRAM,
  },
];

function ThirdPartyUIs() {
  const [active, setActive] = useState<UiKey>('strata');
  const g = UI_GUIDES.find((x) => x.key === active) ?? UI_GUIDES[0];

  return (
    <section className="section" id="byo-ui" aria-labelledby="byo-heading">
      <div className="section-head byo-head">
        <p className="eyebrow-text mono">Bring your own UI</p>
        <h2 id="byo-heading">Use with Strata, Unsloth Studio &amp; third-party UIs</h2>
        <p className="section-lead">
          Already have a chat app you like? Point it at the local server. qwen4_fast speaks OpenAI{' '}
          <span className="mono">/v1/chat/completions</span>, <span className="mono">/v1/responses</span>, and
          Anthropic <span className="mono">/v1/messages</span>, with the same 0-diff engine behind every app.
        </p>
      </div>

      <div className="byo-endpoint" role="group" aria-label="Local endpoint details">
        {ENDPOINT.map((f) => (
          <div className="byo-field" key={f.label}>
            <div className="byo-field-text">
              <span className="byo-field-label">
                {f.label} <span className="byo-field-note mono">{f.note}</span>
              </span>
              <code className="byo-field-val mono">{f.value}</code>
            </div>
            <CopyButton text={f.value} />
          </div>
        ))}
      </div>

      <Segmented
        label="Third-party UI"
        className="byo-tabs"
        value={active}
        onChange={setActive}
        options={UI_GUIDES.map((x) => ({ value: x.key, label: x.tab }))}
      />

      <div className="byo-panel" role="region" aria-label={`${g.name} setup`}>
        <div className="byo-main">
          <header className="byo-panel-head">
            <h3 className="byo-name">{g.name}</h3>
            <span className="byo-kind mono">{g.kind}</span>
          </header>

          <ol className="byo-steps">
            {g.steps.map((s, i) => (
              <li key={i}>
                <span className="byo-step-n mono" aria-hidden="true">
                  {String(i + 1).padStart(2, '0')}
                </span>
                <span className="byo-step-body">{s}</span>
              </li>
            ))}
          </ol>

          <dl className="byo-kv">
            {g.fields.map(([k, v]) => (
              <div className="byo-kv-row" key={k}>
                <dt>{k}</dt>
                <dd className="mono">{v}</dd>
              </div>
            ))}
          </dl>
        </div>

        <aside className="byo-side">
          <div className="byo-note">
            <span className="byo-note-h">Why it pairs well</span>
            <p>{g.why}</p>
          </div>
          <div className="byo-note byo-note-tip">
            <span className="byo-note-h">VRAM &amp; network tip</span>
            <p>{g.tip}</p>
          </div>
          <div className="byo-links mono">
            {g.href !== UI_GUIDE_URL && <ExtLink href={g.href}>{g.hrefLabel} ↗</ExtLink>}
            <ExtLink href={UI_GUIDE_URL}>Full guide: docs/THIRD_PARTY_UIS.md ↗</ExtLink>
          </div>
        </aside>
      </div>
    </section>
  );
}

export default function Overview() {
  return (
    <>
      <Hero />
      <Showcase />
      <Tiers />
      <Explorer />
      <ThirdPartyUIs />
    </>
  );
}
