// Picks how to run the models on this device: WebGPU (Metal on Apple Silicon, D3D12 or Vulkan elsewhere),
// WebNN (Core ML / DirectML / NPUs where the browser has it), or WebAssembly on the CPU. Probing is cheap;
// the final choice comes from a short benchmark in the worker and is remembered per device.

export type Backend = 'webgpu' | 'webnn' | 'wasm';
/** The swap model: InsightFace's inswapper (128 px) or FaceFusion's HyperSwap (256 px). */
export type SwapModel = 'inswapper' | 'hyperswap';
export type Capabilities = {
  webgpu: { available: boolean; vendor: string; architecture: string; f16: boolean };
  webnn: boolean;
  /** Multi-threaded WebAssembly needs a cross-origin isolated page (COOP + COEP headers). */
  wasmThreads: boolean;
  cores: number;
};

type GpuAdapterLike = { features: Set<string>; info?: { vendor?: string; architecture?: string } };

export async function probe(): Promise<Capabilities> {
  const nav = (typeof navigator !== 'undefined' ? navigator : {}) as Navigator & { gpu?: { requestAdapter(o?: object): Promise<GpuAdapterLike | null> }; ml?: unknown };
  let webgpu: Capabilities['webgpu'] = { available: false, vendor: '', architecture: '', f16: false };
  try {
    const adapter = await nav.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (adapter) webgpu = { available: true, vendor: adapter.info?.vendor ?? '', architecture: adapter.info?.architecture ?? '', f16: adapter.features.has('shader-f16') };
  } catch { /* no WebGPU */ }
  return {
    webgpu,
    webnn: !!nav.ml,
    wasmThreads: typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated,
    cores: nav.hardwareConcurrency ?? 4,
  };
}

/**
 * Backends worth trying on this device. All GPU ones are benchmarked and the fastest kept: on an M2 Max,
 * WebNN (Core ML on the GPU) ran the swap in 29 ms against 89 ms for WebGPU.
 */
export function candidates(c: Capabilities): Backend[] {
  const list: Backend[] = [];
  if (c.webgpu.available) list.push('webgpu');
  if (c.webnn) list.push('webnn');
  list.push('wasm');
  return list;
}

/**
 * Which swap model suits a backend: fp16 halves the download where the GPU computes in half precision. Not on
 * WebNN: on an M2 Max (Chrome 158) it ran fp32 in 32 ms and fp16 in 110 ms, slower than WebGPU's 88 ms.
 */
export function swapperPrecision(backend: Backend, c: Capabilities): 'fp16' | 'fp32' {
  if (backend === 'webgpu') return c.webgpu.f16 ? 'fp16' : 'fp32';
  return 'fp32';
}

/** ONNX Runtime session options for a backend. */
export function sessionOptions(backend: Backend, c: Capabilities) {
  // 'all' fuses Conv+activation into FusedConv, which WebGPU only has in fp32: GPUs get the safe 'basic' level.
  // No CPU memory arena: it keeps the largest buffers ever used reserved, which on a phone is memory the tab dies for.
  const base = { graphOptimizationLevel: backend === 'wasm' ? 'all' as const : 'basic' as const, enableCpuMemArena: false };
  // NHWC measured 2× faster than NCHW on Apple M-series. ponytail: graph capture gains ~18% more, needs GPU-buffer IO.
  if (backend === 'webgpu') return { ...base, executionProviders: [{ name: 'webgpu' as const, preferredLayout: 'NHWC' as const }] };
  if (backend === 'webnn') return { ...base, executionProviders: [{ name: 'webnn' as const, deviceType: 'gpu' as const, powerPreference: 'high-performance' as const }] };
  return { ...base, executionProviders: ['wasm'] as const, intraOpNumThreads: c.wasmThreads ? Math.max(1, Math.min(8, c.cores - 1)) : 1 };
}

// ponytail: pre-rename name kept so returning visitors keep their benchmark.
const KEY = 'heisenbert-faceswap:backend';
// What the benchmark ran on: a result only stands while this stays the same, so turning WebNN on, a new GPU or a
// browser update gets a fresh benchmark (a bare remembered name kept WebGPU after WebNN was switched on).
const deviceKey = (c: Capabilities) =>
  [c.webgpu.available, c.webgpu.vendor, c.webgpu.architecture, c.webgpu.f16, c.webnn, c.wasmThreads, typeof navigator !== 'undefined' ? navigator.userAgent : ''].join('|');
// One remembered choice per swap model: they don't run fastest on the same backend.
const keyOf = (model: SwapModel) => (model === 'inswapper' ? KEY : `${KEY}:${model}`);
export function rememberedBackend(c: Capabilities, model: SwapModel = 'inswapper'): Backend | null {
  try {
    const v = JSON.parse(localStorage.getItem(keyOf(model)) ?? 'null') as { backend?: string; device?: string } | null;
    return v?.device === deviceKey(c) && (v.backend === 'webgpu' || v.backend === 'webnn' || v.backend === 'wasm') ? v.backend : null;
  } catch { return null; }
}
export function forgetBackend(model: SwapModel = 'inswapper') {
  try { localStorage.removeItem(keyOf(model)); } catch { /* private mode */ }
}
export function rememberBackend(b: Backend, c: Capabilities, model: SwapModel = 'inswapper') {
  try { localStorage.setItem(keyOf(model), JSON.stringify({ backend: b, device: deviceKey(c) })); } catch { /* private mode */ }
}
