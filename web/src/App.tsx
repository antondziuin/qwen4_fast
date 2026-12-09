import { MouseEvent, useMemo, useState } from 'react';
import Benchmarks from './Benchmarks';
import Overview from './Overview';
import { CopyButton, ExtLink, METAL_LINE, PageTab, RELEASES_URL, VERIFY_ASOF, data, prefersReducedMotion } from './shared';

const OPENCODE_SNIPPET = `{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4_fast/qwen4-35b-a3b",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (Local Qwen4-35B-A3B)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (qwen4_fast)",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 65536, "output": 32768 }
        }
      }
    }
  }
}`;

const CONNECT_CMDS = `qwen4 connect opencode --write
qwen4 connect claude
qwen4 connect codex --write --check`;

function GitHubMark() {
  return (
    <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true" fill="currentColor">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

export default function App() {
  const [pageTab, setPageTab] = useState<PageTab>(() =>
    typeof window !== 'undefined' && window.location.hash === '#benchmarks' ? 'benchmarks' : 'overview',
  );

  const uniqueGpuCount = useMemo(() => new Set(data.gpus.map((g) => g.shortName)).size, []);

  const switchPageTab = (next: PageTab) => {
    setPageTab(next);
    const targetHash = next === 'benchmarks' ? '#benchmarks' : '';
    window.history.replaceState(null, '', window.location.pathname + targetHash);
    window.scrollTo({ top: 0, behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  };

  const goInstall = () => {
    const scroll = () => {
      const el = document.getElementById('install');
      el?.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
    };
    if (pageTab !== 'overview') {
      setPageTab('overview');
      window.history.replaceState(null, '', window.location.pathname);
      requestAnimationFrame(() => requestAnimationFrame(scroll));
    } else {
      scroll();
    }
  };

  const jumpToMetal = (e: MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault();
    const go = () => {
      const el = document.getElementById('metal-w13');
      if (!el) return;
      el.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
      el.focus({ preventScroll: true });
    };
    if (pageTab !== 'benchmarks') {
      setPageTab('benchmarks');
      window.history.replaceState(null, '', `${window.location.pathname}#benchmarks`);
      requestAnimationFrame(() => requestAnimationFrame(go));
    } else {
      go();
    }
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="container topbar-inner">
          <a
            href="/"
            className="brand"
            onClick={(e) => {
              e.preventDefault();
              switchPageTab('overview');
            }}
          >
            <span className="brand-mark mono" aria-hidden="true">
              q4
            </span>
            <span className="brand-name mono">qwen4_fast</span>
          </a>

          <nav className="topnav" aria-label="Primary">
            <button
              type="button"
              className={`nav-tab ${pageTab === 'overview' ? 'active' : ''}`}
              aria-current={pageTab === 'overview' ? 'page' : undefined}
              onClick={() => switchPageTab('overview')}
            >
              Overview
            </button>
            <button
              type="button"
              className={`nav-tab ${pageTab === 'benchmarks' ? 'active' : ''}`}
              aria-current={pageTab === 'benchmarks' ? 'page' : undefined}
              onClick={() => switchPageTab('benchmarks')}
            >
              Benchmarks
            </button>
            <a className="nav-link nav-hide-sm" href={data.repoUrl} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a className="nav-link nav-hide-sm" href={data.hfUrl} target="_blank" rel="noreferrer">
              Weights
            </a>
          </nav>

          <div className="topbar-actions">
            <a
              className="btn btn-ghost btn-icon"
              href={data.repoUrl}
              target="_blank"
              rel="noreferrer"
              aria-label="qwen4_fast on GitHub"
            >
              <GitHubMark />
            </a>
            <button type="button" className="btn btn-primary" onClick={goInstall}>
              Install
            </button>
          </div>
        </div>
      </header>

      <main className="container main">
        {pageTab === 'benchmarks' ? (
          <Benchmarks uniqueGpuCount={uniqueGpuCount} jumpToMetal={jumpToMetal} />
        ) : (
          <Overview />
        )}
      </main>

      <footer className="footer">
        <div className="container">
          <div className="footer-cols">
            <section className="footer-faq" aria-labelledby="faq-heading">
              <h2 id="faq-heading" className="footer-h">
                Notes
              </h2>
              <div className="faq">
                <div className="faq-item">
                  <h3>Why NVFP4 / IQ3_XXS?</h3>
                  <p>
                    On 32 GB Blackwell, default <span className="mono">--fp6</span> keeps MXFP6 attention, MXFP8 shared
                    weights, and exact BF16 <span className="mono">lm_head</span> (GSM8K-200: 98.5% vs 99.0% BF16 ref;
                    Mean KLD vs BF16: 0.0957 on WikiText-2).
                  </p>
                </div>
                <div className="faq-item">
                  <h3>Why does HumanEval show 90.9% when an earlier run hit 94.5%?</h3>
                  <p>
                    The headline numbers come from the canonical Dec 8 tokenizer-compat multi-GPU harness: 149/164 on{' '}
                    <span className="mono">--fp6</span> and 148/164 on <span className="mono">--fp4</span>. The 94.5%
                    (155/164) came from a Wave 21 pre-<span className="mono">09e4962</span> ablation on a different
                    harness, where BF16 scored 152/164. Both logs are in <span className="mono">benchmarks/</span>.
                  </p>
                </div>
                <div className="faq-item">
                  <h3>What is GSQ-RCO-IQ3_XXS?</h3>
                  <p>
                    Mixed precision (<span className="mono">Q6_K</span> <span className="mono">lm_head</span>,
                    89.0–92.7% HE / 98.0% GSM8K, Mean KLD 0.1835) so all 10,240 experts fit in 16 GB VRAM and stay
                    apples-to-apples across 12–48 GB GPUs. <span className="mono">qwen4_fast_iq</span> also natively
                    supports <span className="mono">IQ4_XS</span>, <span className="mono">Q4_K</span>,{' '}
                    <span className="mono">Q6_K</span>, and <span className="mono">Q8_0</span> GGUFs via{' '}
                    <span className="mono">tools/pack_gguf_iq.py</span> on 24–48 GB GPUs; Unsloth UD-Q4_K_M has the
                    lowest measured KLD (0.0612).
                  </p>
                </div>
                <div className="faq-item">
                  <h3>Apple Silicon</h3>
                  <p>
                    {METAL_LINE}{' '}
                    <a className="inline-link mono" href="#metal-w13" onClick={jumpToMetal}>
                      Wave 13 ↓
                    </a>{' '}
                    · <ExtLink href={data.macStatus.specUrl}>MAC_METAL_SPEC.md ↗</ExtLink>
                  </p>
                </div>
              </div>
            </section>

            <section className="footer-connect" aria-labelledby="connect-heading">
              <h2 id="connect-heading" className="footer-h">
                Connect your agent
              </h2>
              <p className="footer-p">
                <span className="mono">qwen4 connect</span> backs up and merges configs for OpenCode, Claude Code,
                Codex, Pi and Hermes against the local server on <span className="mono">127.0.0.1:8080</span>.
                Without <span className="mono">--write</span> it only previews; <span className="mono">--check</span>{' '}
                runs a live smoke test.
              </p>
              <div className="code-block">
                <div className="code-head">
                  <span className="mono">terminal</span>
                  <CopyButton text={CONNECT_CMDS} />
                </div>
                <pre className="mono">{CONNECT_CMDS}</pre>
              </div>
              <details className="specs">
                <summary>Manual OpenCode config</summary>
                <p className="footer-p">
                  Run <span className="mono">bash deploy.sh --serve</span> (or{' '}
                  <span className="mono">python3 tools/serve.py</span>), then drop this into{' '}
                  <span className="mono">~/.config/opencode/opencode.json</span>:
                </p>
                <div className="code-block">
                  <div className="code-head">
                    <span className="mono">opencode.json</span>
                    <CopyButton text={OPENCODE_SNIPPET} />
                  </div>
                  <pre className="mono">{OPENCODE_SNIPPET}</pre>
                </div>
              </details>
            </section>
          </div>

          <p className="footer-method">
            <strong>Methodology.</strong> Every number is measured directly on real hardware (greedy temp=0, 0-diff
            parity) against upstream <span className="mono">llama.cpp</span> (
            <span className="mono">{data.llamacppBuild}</span>, <span className="mono">GSQ-RCO-IQ3_XXS</span>,{' '}
            <span className="mono">-ngl 99</span> on ≥16 GB / <span className="mono">-ngl 30</span> on 12 GB). Speed
            ratios reference Sonnet 4.5 API median (~80 tok/s); quality tier references Artificial Analysis v5
            (Qwen4-35B-A3B = 25 vs Haiku 4.5 = 7–11, below Haiku 5.5 = 36–37) plus each card&apos;s measured
            HumanEval-164 pass@1.
          </p>

          <div className="footer-bottom">
            <span className="brand brand-sm">
              <span className="brand-mark mono" aria-hidden="true">
                q4
              </span>
              <span className="brand-name mono">qwen4_fast</span>
            </span>
            <nav className="footer-links" aria-label="Footer">
              <a href={data.repoUrl} target="_blank" rel="noreferrer">
                GitHub
              </a>
              <a href={data.hfUrl} target="_blank" rel="noreferrer">
                Hugging Face
              </a>
              <a href={RELEASES_URL} target="_blank" rel="noreferrer">
                Releases
              </a>
              <a href={data.macStatus.specUrl} target="_blank" rel="noreferrer">
                Mac Spec
              </a>
              <span>Apache-2.0</span>
              <span className="mono">Updated {VERIFY_ASOF}</span>
            </nav>
          </div>
        </div>
      </footer>
    </div>
  );
}
