export interface LlamaBaseline {
  ngl: number;
  tg256: number | null;
  pp2048: number | null;
  pp8192: number | null;
  note?: string;
}

export interface GpuBenchmark {
  id: string;
  name: string;
  shortName: string;
  category: 'consumer' | 'workstation' | 'apple_silicon';
  vramGb: number;
  vramLabel: string;
  vramTier: '8gb' | '12gb' | '16gb' | '24gb' | '32gb+' | 'mac';
  arch: string;
  powerW: number | null;
  quant: string;
  track: 'nvfp4' | 'ud_iq4_xs' | 'iq3_xxs' | 'metal';
  diskGb: number;
  expertsResident: string;
  vramUsedGiB: string;
  rawT1: number;
  avgOut: number;
  avgOutLabel: string;
  peakOut: number;
  peakOutLabel: string;
  prefill: number;
  prefillLabel: string;
  hePass1: string | null;
  exactParity: string;
  speedSimilarTo: string;
  benchSimilarTo: string;
  speedupAvg: number | null;
  speedupPeak: number | null;
  speedupPrefill: number | null;
  llamacpp: LlamaBaseline | null;
  settings: string;
  deployCmd: string;
  logPath: string;
  notes?: string;
}

export interface BenchmarkDataset {
  generatedAt: string;
  repoUrl: string;
  hfUrl: string;
  llamacppBuild: string;
  gpus: GpuBenchmark[];
  macStatus: {
    ready: boolean;
    specUrl: string;
    targetChips: string[];
    summary: string;
  };
}
