// The occlusion mask's rules, shared by the page, the occlusion worker and the swap worker. No browser APIs
// here, so node can test them.

import { similarity, type Affine, type Point } from './geometry.ts';

/** How long a lost face stays where it was (longer: a face that left lingers). Masks keep coming meanwhile. */
export const HOLD_MS = 200;

/**
 * A mask older than this isn't used and the swap is drawn unmasked: the segmenter has stopped or the face was
 * away, and whatever was in front has moved. ponytail: one fixed limit, far above the usual gap between masks
 * (about 130 ms at most); tie it to the measured gap if very slow devices turn out to need longer.
 */
export const MASK_MAX_AGE_MS = 1000;

// selfie_multiclass_256x256 classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other.
// The mask says where the swapped face may show: everywhere except what can be in front of a face (hands are
// body skin; mics and cups are "other"). Not "hair and face skin only": measured, that keeps no more of a hand
// in front (a hand is body skin either way) and cuts into the face's edge, most on a moving head, which has
// moved onto what a mask a few frames old still calls background.
export const IN_FRONT = [2, 4, 5];

/** The mask (255: the swap may show; 0: something is in front) from the probabilities of the IN_FRONT classes. */
export function maskBytes(inFront: ArrayLike<number>[]) {
  const [a, b, c] = inFront, out = new Uint8Array(a.length);
  for (let i = 0; i < out.length; i++) out[i] = Math.max(0, 1 - a[i] - b[i] - c[i]) * 255;
  return out;
}

/** Whether a mask made from the frame at `maskTs` may still be used on the frame at `ts` (ms, same clock). */
export const maskFresh = (maskTs: number, ts: number) => ts - maskTs <= MASK_MAX_AGE_MS;

/**
 * A mask is a few frames old and the head has moved since. This is that move, from this frame's pixels to where
 * they were when the mask was made: looked up there, the mask follows the head instead of staying where the
 * head was (rigidly: one shift, turn and scale for the whole face, measured as good as moving it with every mesh
 * point). `keys`: the face's five key points by frame time; no move when either time has none.
 * ponytail: something that stays put in front of a moving head (a mic on a stand) has its mask carried along,
 * by as far as the head moved since the mask was made; a hand, which moves by itself, is no worse off.
 */
export function maskRide(keys: Map<number, Point[]>, ts: number, maskTs: number): Affine {
  const now = keys.get(ts), then = keys.get(maskTs);
  return now && then ? similarity(now, then) : [1, 0, 0, 0, 1, 0];
}

/**
 * Whether to make a mask from the frame at `ts`, the last one having been made from the frame at `lastSeg`.
 * As often as the device keeps up: the segmenter busy at most half the time (`segMs`: how long one mask takes,
 * so every frame on a fast GPU), and never waiting more than 125 ms when it's slower. Asking more often was
 * measured (M2 Max, WebGPU, swap model running): masks went from 8.5 to 10 a second, no more, because the swap
 * model has the GPU most of the time; the mask was 11 ms fresher and the video lost 2 to 3 frames a second.
 */
export const segmentDue = (ts: number, lastSeg: number, segMs: number) => ts - lastSeg >= Math.min(125, 2 * segMs);
