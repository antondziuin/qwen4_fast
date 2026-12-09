import { ReactNode, useEffect, useRef, useState } from 'react';
import rawData from './data/benchmarks.json';
import { BenchmarkDataset, GpuBenchmark } from './types';

export const data = rawData as BenchmarkDataset;

export type CategoryKey = GpuBenchmark['category'];
export type PageTab = 'overview' | 'benchmarks';

export const VERIFY_ASOF = data.generatedAt.slice(0, 10);
export const RELEASES_URL = `${data.repoUrl}/releases`;
export const KLD_RECEIPT = 'benchmarks/quality/kld_vs_bf16.json';

export const LINUX_INSTALL = `curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash`;
export const WIN_INSTALL = `irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex`;

/* ---------- Apple Silicon receipts (Wave 12 / 13) ---------- */

export const METAL_W13_DATA = {
  prefill: '214.4 tok/s',
  editAccept: '14.07×',
  editDelta: '+47% vs Wave 12',
  draft: '5.65 ms',
  draftNote: '1.50× faster via --df-vocab 98304',
  rawT1: '19.4 tok/s',
  ceiling: '9.76 GiB',
  ceilingNote: '16 GB Mac · wired MTLBuffer',
  parity: '10/10',
  parityNote: '0-DIFF',
} as const;

export const METAL_W13 = [
  { label: 'Prefill (pp8192)', val: METAL_W13_DATA.prefill, meta: '' },
  { label: 'SamLookup T=64 edit accept', val: METAL_W13_DATA.editAccept, meta: METAL_W13_DATA.editDelta },
  { label: 'DFlash2 draft', val: METAL_W13_DATA.draft, meta: METAL_W13_DATA.draftNote },
  { label: 'Raw decode (T=1)', val: METAL_W13_DATA.rawT1, meta: '' },
  { label: 'Safe desktop ceiling', val: METAL_W13_DATA.ceiling, meta: METAL_W13_DATA.ceilingNote },
  { label: 'Speculative parity', val: METAL_W13_DATA.parity, meta: METAL_W13_DATA.parityNote },
] as const;

export const METAL_W12_DATA = {
  avg: '56.6 tok/s',
  peak: '69.8',
  he: '91.5%',
  parity: '34/34 0-DIFF',
} as const;

export const METAL_W12 = `${METAL_W12_DATA.avg} HE-164 avg · ${METAL_W12_DATA.peak} peak · ${METAL_W12_DATA.he} HE · ${METAL_W12_DATA.parity}`;

export const METAL_LINE = [
  `Wave 13: ${METAL_W13_DATA.prefill} pp8192 prefill, ${METAL_W13_DATA.rawT1} raw T=1, ${METAL_W13_DATA.editAccept} SamLookup T=64 edit accept (${METAL_W13_DATA.editDelta}), ${METAL_W13_DATA.draft} DFlash2 draft, ${METAL_W13_DATA.parity} ${METAL_W13_DATA.parityNote}.`,
  `Wave 12 overnight HE-164: ${METAL_W12_DATA.avg} avg / ${METAL_W12_DATA.peak} peak, ${METAL_W12_DATA.he} HE, ${METAL_W12_DATA.parity}.`,
].join(' ');

/* ---------- Formatters ---------- */

export function fmtTps(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  if (n < 5) return n.toFixed(2);
  if (n < 10) return n.toFixed(1);
  return Math.round(n).toLocaleString('en-US');
}

export function fmtMult(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  return `${n.toFixed(1)}×`;
}

export function fmtExperts(raw: string): string {
  if (raw === '100% VRAM') return '100% experts in VRAM';
  if (raw.includes('VRAM') && !raw.toLowerCase().includes('expert')) {
    return raw.replace('VRAM', 'experts in VRAM');
  }
  return raw;
}

export function fmtSpeedRef(raw: string): string {
  return raw.includes('Claude') ? raw : raw.replace('Sonnet', 'Claude Sonnet');
}

export function fmtQuantShort(raw: string): string {
  return raw.split(' ')[0];
}

export function fmtMaxCtxShort(gpu: GpuBenchmark): string {
  if (gpu.category === 'apple_silicon') return gpu.vramGb >= 24 ? 'Up to 64K ctx' : '16K ctx (64K on 24 GB+)';
  if (gpu.vramGb <= 8) return '32K ctx (INT8 KV)';
  return gpu.vramGb >= 24 ? 'Up to 1M ctx' : 'Up to 256K ctx';
}

export function fmtMaxCtxDetail(gpu: GpuBenchmark): string {
  if (gpu.category === 'apple_silicon') return '16K–64K (INT8 KV)';
  if (gpu.vramGb <= 8) return '32K (INT8 KV · hybrid AVX2/PCIe)';
  if (gpu.track === 'nvfp4') return '1M (64K BF16 · 512K FP8 · 1M INT4)';
  if (gpu.vramGb >= 24) return '1M (64K BF16 · 1M INT4)';
  return 'Up to 256K';
}

export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/* ---------- Small components ---------- */

export function NA() {
  return (
    <span title="Not measured">
      <span aria-hidden="true">—</span>
      <span className="sr-only">Not measured</span>
    </span>
  );
}

export function ExtLink({ href, children, className }: { href: string; children: ReactNode; className?: string }) {
  return (
    <a className={className ?? 'inline-link'} href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  );
}

export function TableWrap({ label, children }: { label: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [fade, setFade] = useState<'none' | 'left' | 'right' | 'both'>('none');

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const max = el.scrollWidth - el.clientWidth;
      if (max <= 1) {
        setFade('none');
        return;
      }
      const l = el.scrollLeft > 1;
      const r = el.scrollLeft < max - 1;
      setFade(l && r ? 'both' : r ? 'right' : l ? 'left' : 'none');
    };
    update();
    el.addEventListener('scroll', update, { passive: true });
    const ro = new ResizeObserver(update);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    return () => {
      el.removeEventListener('scroll', update);
      ro.disconnect();
    };
  }, []);

  return (
    <div className="table-wrap" data-fade={fade}>
      <div
        className="table-scroll"
        ref={ref}
        role="region"
        aria-label={label}
        tabIndex={fade === 'none' ? undefined : 0}
      >
        {children}
      </div>
    </div>
  );
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');

  const handleCopy = async () => {
    let ok = false;
    try {
      if (window.isSecureContext && navigator.clipboard) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.className = 'sr-only';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch {
        ok = false;
      }
      ta.remove();
    }
    setStatus(ok ? 'copied' : 'failed');
    setTimeout(() => setStatus('idle'), 1600);
  };

  return (
    <button
      type="button"
      className={`copy-btn ${status === 'copied' ? 'copied' : ''}`}
      onClick={handleCopy}
      aria-live="polite"
    >
      {status === 'copied' ? (
        <>
          <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Copied
        </>
      ) : status === 'failed' ? (
        'Copy failed'
      ) : (
        <>
          <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <rect x="5" y="5" width="8.5" height="8.5" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
            <path d="M10.5 3.2V3a.9.9 0 0 0-.9-.9H3a.9.9 0 0 0-.9.9v6.6c0 .5.4.9.9.9h.2" fill="none" stroke="currentColor" strokeWidth="1.3" />
          </svg>
          {label}
        </>
      )}
    </button>
  );
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
  className,
  size = 'md',
}: {
  options: { value: T; label: ReactNode; title?: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  className?: string;
  size?: 'sm' | 'md';
}) {
  return (
    <div className={`seg seg-${size} ${className ?? ''}`} role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          className={`seg-btn ${value === o.value ? 'active' : ''}`}
          aria-pressed={value === o.value}
          title={o.title}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
