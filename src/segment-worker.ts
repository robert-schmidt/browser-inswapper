/// <reference lib="webworker" />
// Occlusion: finds what's in front of the face (hands, clothes, objects) in small copies of the frame, in its
// own worker so it never holds up the video. Masks go straight to the swap worker over a MessagePort; the swap
// worker uses the latest one while it's recent.

import { FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision';
import { IN_FRONT, maskBytes } from './occlusion.ts';
import type { FaceMask } from './protocol.ts';

type In =
  | { type: 'init'; model: ArrayBuffer; wasm: string; port?: MessagePort }
  // `reply`: send the mask back to the sender (video files need the mask of this exact frame).
  | { type: 'frame'; bitmap: ImageBitmap; ts: number; reply?: boolean };

let segmenter: ImageSegmenter | null = null;
let port: MessagePort | undefined;

self.onmessage = async (e: MessageEvent<In>) => {
  const m = e.data;
  if (m.type === 'init') {
    port = m.port;
    try {
      const vision = await FilesetResolver.forVisionTasks(m.wasm, true);
      const canvas = new OffscreenCanvas(1, 1);
      // A segmenter whose GPU context is lost goes on answering, with blank masks: say so and stop instead.
      // ponytail: occlusion then stays off until the page reloads; make a new segmenter here if this turns out common.
      let onGpu = true; // the CPU fallback doesn't use the canvas: its context going doesn't matter then
      canvas.addEventListener('webglcontextlost', () => { if (!onGpu) return; segmenter = null; self.postMessage({ type: 'error', message: 'the segmenter lost its GPU' }); });
      const opts = { runningMode: 'VIDEO' as const, outputConfidenceMasks: true, outputCategoryMask: false, canvas };
      segmenter = await ImageSegmenter.createFromOptions(vision, { ...opts, baseOptions: { modelAssetBuffer: new Uint8Array(m.model), delegate: 'GPU' } })
        .catch(() => (onGpu = false, ImageSegmenter.createFromOptions(vision, { ...opts, canvas: undefined, baseOptions: { modelAssetBuffer: new Uint8Array(m.model), delegate: 'CPU' } })));
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  try {
    if (!segmenter) return;
    const r = segmenter.segmentForVideo(m.bitmap, m.ts);
    try {
      const masks = IN_FRONT.map((c) => r.confidenceMasks?.[c]?.getAsFloat32Array());
      if (masks.every(Boolean)) {
        const mask: FaceMask = { data: maskBytes(masks as Float32Array[]), width: m.bitmap.width, height: m.bitmap.height, ts: m.ts };
        if (m.reply) { self.postMessage({ type: 'mask', mask }, [mask.data.buffer]); return; }
        port?.postMessage(mask, [mask.data.buffer]);
      }
      if (m.reply) self.postMessage({ type: 'mask', mask: null });
    } finally { r.close(); }
  } catch { /* skip this one; the next frame tries again */ } finally {
    m.bitmap.close();
    self.postMessage({ type: 'done' });
  }
};
