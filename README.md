# browser-inswapper

Real-time face swap that runs entirely in the browser: no server, nothing uploaded. Give it a camera track
and a face, get back a swapped `MediaStreamTrack` you can show, record or stream. Switch faces while it runs
and it morphs smoothly from one to the next.

Built for [heisenbert.com](https://heisenbert.com), the AI co-host for streams and recordings.

**[Try the live demo](https://robert-schmidt.github.io/browser-inswapper/)**: it runs in your browser and nothing is uploaded.
Use your camera or the sample clip, swap faces, morph between them, and record a clip to download. Or add a
video file: choose up to 60 seconds of it, see the people in that part, choose who each person becomes, and
download the swapped video.

> **On a Mac?** [Turn on WebNN](#faster-on-macs-turn-on-webnn) in Chrome for about 3× faster swaps.

> **Free for non-commercial use** under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
> To use it in a commercial product or service, email **robert@chronic.ro** first.

## What it does

- **Runs on whatever the device has.** On first use it benchmarks this device once and remembers the fastest option:
  WebGPU (Metal on Apple Silicon, D3D12 or Vulkan on Windows and Linux GPUs), WebNN where the browser has it,
  or multi-threaded WebAssembly on the CPU.
- **Picks the right model precision.** It uses half-precision weights on GPUs that support `shader-f16`
  (half the download, faster) and full precision everywhere else, WebNN included (it runs fp32 three times faster).
- **Stays smooth when the model is slower than the camera.** The swap model runs as often as the device allows,
  for example about 10 times a second on an Apple M-series GPU. In between, the latest swapped face is drawn on a
  478-point face mesh that follows the current frame, so head turns, the mouth, eyes and brows move at the
  camera's full frame rate. Each new result crossfades in over 70 ms, and its colour correction is smoothed
  over time, so there's no shimmer.
- **A sharper model to choose.** `swapModel: 'hyperswap'` uses FaceFusion's HyperSwap, which draws the face at
  256 pixels instead of 128, so eyes and skin stay sharp close to the camera. On WebGPU it's faster too (M2 Max:
  45 ms per swap against 88). It needs WebGPU with half precision, and its licence allows research use only.
- **Keeps hands in front.** A segmentation model finds what's in front of the face (a hand, a microphone, a
  cup), so it stays in front instead of being painted over. It runs in its own worker and never holds up the video.
- **Checks photos.** `findFaces` finds every face in a photo, including small faces in group or full-body
  shots, and flags what would make the result less accurate: a small, turned, blurry, dark or overexposed face.
- **Swaps faces in video files.** `scanVideo` finds the people in a clip (or a part of it); `swapVideo` maps
  each person to a face of your choice (person 1 → one face, person 2 → another, others left alone), recognised
  on every frame by identity, and returns an MP4 of that part with the original audio. Every frame gets a fresh swap, decoded and encoded by the browser's own hardware codecs (WebCodecs,
  via [Mediabunny](https://mediabunny.dev)). Nothing is uploaded.
- **Morphs live.** Switching identity blends between the two faces over the time you choose, while recording or streaming.
- **Fades in and out** without losing the identity (`setStrength`).
- **Keeps the page responsive.** The engine runs in a Web Worker, and late frames are dropped instead of queued,
  so latency never builds up.
- **Works in any framework**, with optional React hooks.
- **Downloads models once.** They're kept in Cache Storage and checked against a SHA-256 before use.

## Install

```sh
npm install browser-inswapper
```

## Quick start

```ts
import { createFaceSwap, KNOWN_SHA256 } from 'browser-inswapper';

const base = 'https://your-cdn.example/models/';
const swap = await createFaceSwap({
  models: {
    swapperFp16: { url: base + 'inswapper_128_fp16.onnx', sha256: KNOWN_SHA256.swapperFp16 },
    swapperFp32: { url: base + 'inswapper_128.onnx', sha256: KNOWN_SHA256.swapperFp32 },
    arcface: { url: base + 'w600k_r50.onnx', sha256: KNOWN_SHA256.arcface },
    // landmarker: defaults to Google's hosted MediaPipe Face Landmarker
  },
  onProgress: ({ model, loaded, total }) => console.log(model, loaded, total),
  onStats: ({ fps, inferMs, backend }) => console.log(backend, fps, inferMs),
});

const camera = (await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } })).getVideoTracks()[0];
const swapped = swap.process(camera);                  // a MediaStreamTrack
video.srcObject = new MediaStream([swapped]);          // or MediaRecorder, or RTCPeerConnection.addTrack

const [face] = await swap.findFaces(photo);            // biggest first; face.issues says what's off, face.preview shows it
const embedding = await swap.setIdentity({ image: photo, face });
// Save `embedding` (512 numbers) and pass { embedding } next time: no identity model download needed.

// More accurate when the head turns: the same person facing the camera, turned a little left, turned a little right.
// Each frame uses the photo (or blend of two) closest to the face's own head turn.
const views = await Promise.all([front, left, right].map((image) => swap.identityView({ image })));
await swap.setIdentity({ views });                      // views also work in swapVideo's map, and can be stored

swap.setIdentity({ image: '/faces/other.png' }, { morphMs: 1500 });  // morph while running
swap.setStrength(0, 400);                                            // fade back to the real face
swap.dispose();
```

### Photos

`swapPhoto` swaps a still in one pass, without the smoothing and crossfade that live video uses, and can give
every face its own identity:

```ts
const faces = await swap.findFaces(poster);                       // the faces to replace, biggest first
const guest = await swap.identityOf({ image: photo });            // who goes in
const result = await swap.swapPhoto(poster, faces.map((face) => ({ face, identity: guest })));  // an ImageBitmap
```

### Video files

```ts
const { duration } = await swap.videoInfo(file);        // read from the file, no playback needed
const range = { start: 20, end: 50 };                   // any part; the demo allows up to 60 s
const scan = await swap.scanVideo(file, range);         // { people, … }: people[i].preview is a face crop
const mp4 = await swap.swapVideo(file, {
  ...range,
  people: scan.people,
  map: {                                                // person id → identity; null or left out = keep as is
    [scan.people[0].id]: await swap.identityOf({ image: '/faces/a.png' }),
    [scan.people[1].id]: await swap.identityOf({ image: '/faces/b.png' }),
  },
  onProgress: ({ progress, etaSeconds }) => console.log(progress, etaSeconds),
  signal: abortController.signal,
});
// Without `map`, every face gets the current identity (setIdentity).
```

### React (Next.js, Remix, Vite…)

```tsx
'use client';
import { useMemo, useState } from 'react';
import { useFaceSwap, useSwappedTrack, TrackVideo } from 'browser-inswapper/react';

export function Mirror({ camera }: { camera: MediaStreamTrack }) {
  const options = useMemo(() => ({ models }), []);
  const { status, progress, swap, stats } = useFaceSwap(options);
  const [identity, setIdentity] = useState<{ image: string } | null>({ image: '/faces/a.png' });
  const track = useSwappedTrack(swap, camera, identity, 1500);
  if (status !== 'ready') return <p>Loading {progress?.model}…</p>;
  return <TrackVideo track={track} />;
}
```

The library only runs in the browser. In server-rendered frameworks, use it in client components.

### Your own render loop

`swap.processFrame(source)` takes a video element, canvas, `ImageBitmap` or `VideoFrame` and resolves to the
swapped `ImageBitmap`.

## Performance

Each swap is about 349 billion operations (the model's 128×128 face generator). Output video always keeps
the camera's frame rate; the faster the GPU, the more often the face itself is freshly redrawn.

| Device | Runs on | Per swap | Fresh faces per second | |
| --- | --- | --- | --- | --- |
| MacBook Pro, M2 Max (38-core GPU) | WebNN (Core ML, GPU) | 30 ms | ~30 (every frame) | measured |
| MacBook Pro, M2 Max (38-core GPU) | WebGPU (Metal) | 95 ms | ~10 | measured |
| MacBook Pro, M2 Max (38-core GPU) | WebGPU (Metal), HyperSwap 256 px | 45–56 ms | ~18–22 | measured |
| M4 Pro (20-core GPU) | WebNN (Core ML, GPU) | 40–55 ms | 18–25 | estimate |
| M1 / M2 (8–10-core GPU) | WebGPU (Metal) | 400–550 ms | 2–3 | estimate |
| M4 Pro (20-core GPU) | WebGPU (Metal) | 110–150 ms | 7–9 | estimate |
| M3 Max / M4 Max (40-core GPU) | WebGPU (Metal) | 60–80 ms | 13–16 | estimate |
| RTX 3060 | WebGPU (D3D12 / Vulkan) | 90–140 ms | 7–11 | estimate |
| RTX 3090 | WebGPU (D3D12 / Vulkan) | 35–50 ms | 20–28 | estimate |
| RTX 4070 | WebGPU (D3D12 / Vulkan) | 40–60 ms | 17–25 | estimate |
| RTX 4090 | WebGPU (D3D12 / Vulkan) | 15–25 ms | 30 (every frame) | estimate |
| RTX 5090 | WebGPU (D3D12 / Vulkan) | 12–20 ms | 30 (every frame) | estimate |
| Intel / AMD integrated graphics | WebGPU | 600–1,000 ms | ~1 | estimate |
| Any computer without WebGPU | WebAssembly (CPU) | 5–15 s | not usable live | measured on M2 Max |

Estimates scale the M2 Max measurement by each GPU's FP32 throughput, assuming WebGPU reaches 20–35% of peak
on this model (the M2 Max reaches about 27%). Treat them as a range, and check your own device with the demo:
it shows fps, swaps per second, latency and how far behind the frame the occlusion mask is.

Video files take one swap per face per frame, plus decoding and encoding. On the M2 Max with WebGPU, a 6-second
720p clip (180 frames) took 26 s with one face and 41 s with two; mapping two people to two different faces
took 105 s for 10 seconds of video. WebNN cuts the swap part to about a third.

Other numbers from the M2 Max:
- **Latency:** 35–40 ms from a camera frame arriving to its swapped copy leaving (tracking and compositing;
  the face shown is at most one swap older).
- **Output:** 27–30 fps with occlusion on.
- **Startup:** the first swap downloads 450–750 MB of models, depending on the backend; later starts load from the browser cache in 1–2 s.

## Faster on Macs: turn on WebNN

Chrome and Edge can run the model through Apple's Core ML (WebNN), which on an M2 Max is about 3× faster than
WebGPU (30 ms per swap instead of 95 ms). It's still behind a flag:

1. Open `chrome://flags/#web-machine-learning-neural-network` (Edge: `edge://flags`, same name).
2. Set **Enables WebNN API** to **Enabled**, then click **Relaunch**.
3. Keep the backend on `'auto'` (in the demo: *Fastest for this device*). It benchmarks WebGPU and WebNN once
   and keeps the faster one. With WebNN on, the full-precision model is downloaded (555 MB instead of 278 MB):
   WebNN runs it in about 30 ms and the half-precision one in about 110 ms.

Core ML's Neural Engine on its own is slower for this model (320–535 ms): the speed-up comes from Core ML on the GPU.

## Browser support

| Browser | Inference | Video path |
| --- | --- | --- |
| Chrome, Edge (desktop) | WebGPU, WebNN (behind `chrome://flags/#web-machine-learning-neural-network`), WASM | `MediaStreamTrackProcessor` (zero-copy `VideoFrame`s) |
| Safari 18+ | WebGPU, WASM | canvas `captureStream` |
| Firefox | WebGPU where enabled, otherwise WASM | canvas `captureStream` |

For multi-threaded CPU inference, serve the page cross-origin isolated:
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (or `require-corp`).

## Models and their licences

No model weights ship with this package. You host them, and their licences are separate from this library's:

| Model | Used for | Licence |
| --- | --- | --- |
| `inswapper_128` (fp32 or fp16) | The swap itself | By InsightFace. Non-commercial research use; commercial licences from InsightFace |
| `w600k_r50` (ArcFace, from InsightFace `buffalo_l`) | Turning a photo into an identity | By InsightFace. Non-commercial research use; commercial licences from InsightFace |
| MediaPipe Face Landmarker | Finding and tracking the face (478 points) | Apache-2.0, by Google |
| MediaPipe multiclass selfie segmenter | Keeping hands and objects in front of the face (`occlusion`, on by default) | Apache-2.0, by Google |
| HyperSwap 1a, 1b or 1c (`hyperswap_1a_256` etc., 403 MB) | The swap, at 256 px, with `swapModel: 'hyperswap'` (optional) | By FaceFusion. ResearchRAIL: research use only |

The MediaPipe models default to Google's hosted copies. The hosted demo loads the InsightFace models and HyperSwap from
public Hugging Face mirrors whose files match these fingerprints. `KNOWN_SHA256` lists the fingerprints of the public builds this library was developed and tested with.
Identities can be stored as embeddings, so apps can offer preset faces without ever loading the ArcFace model.

## How it works

1. **Find the face.** MediaPipe Face Landmarker tracks 478 face points on each frame, on the GPU where available.
2. **Align.** Five key points (eye centres, nose tip, mouth corners) map the face onto the model's 128×128
   template with a least-squares similarity transform. Landmarks are lightly smoothed with a One-Euro filter,
   which steadies a still face without adding lag.
3. **Swap.** The model redraws the aligned face with the target identity: a 512-number identity vector
   (ArcFace, projected through the model's own embedding map). Morphing interpolates between two identity
   vectors on the sphere.
4. **Blend.** The new face is colour-matched to the scene lighting. It is then drawn with WebGL on the face
   mesh of the current frame, with a soft edge that follows the jaw and hairline, except where the segmenter
   sees a hand, clothing or an object in front.

## Run the demo

```sh
npm install
npm run demo        # starts a dev server and opens http://localhost:5180 in your browser
```

The server keeps running in that terminal and prints nothing more: that's normal, the demo is in the browser
(open http://localhost:5180 yourself if no tab opened). Stop it with Ctrl+C. Commands typed into that terminal
don't run while it's up, so use a second one.

In the page, click *Use the sample video* (or *Use my camera*), then a face: nothing downloads before that. The
first time, the models download with progress shown on the page, 450–750 MB depending on the device (more with
WebNN or on the CPU), and the browser keeps them. They come from `./models` when the files are there (see
[models/README.md](models/README.md)), and from the same public mirrors as the hosted demo otherwise.

The demo has a built-in sample video, so it works without a camera, and runs the swap on three fictional,
AI-generated faces. Pushes to `main` publish it to GitHub Pages (`.github/workflows/pages.yml`).

GitHub Pages can't send cross-origin isolation headers, so the hosted demo runs CPU inference on one thread.
That only matters on computers without WebGPU.

## Support the work

This project is open source because I believe in open/acc. If it's useful to you and you'd like to support
the work, donations are welcome:

| Network | Address |
| --- | --- |
| Solana | `E8tLUC1RhBpRoF1we4onS5MkmpDQVVRvrqbE6Pyhufon` |
| EVM (Ethereum, Base, …) | `0x8F06CE722d269567EbaEe6eA4fECE247534587A7` |
| Bitcoin | `bc1q0jcp0e4muy53xlaxhz6pszgp8a9jpj6cmd95qh` |
| Monero | `42dAQ4wvXHSJcT849sstmVMmp5vPWFbL7PdGvv1WGFiUfmnf78AXpVwbg3X4yZ2xc38QsxJrnniMSKMSJkd1STeLGrssaJs` |

## Use it responsibly

Swap only faces you have the right to use (your own, or characters made for you), and label altered video as
altered, especially in live streams. Don't use this library to impersonate real people, deceive viewers, or
make sexual or harassing content. Platform rules (for example YouTube's altered-content disclosure) apply to
what you publish.

## Licence

Video files are read and written with [Mediabunny](https://mediabunny.dev) (MPL-2.0).

Copyright Chronic Qual SRL. Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE.md);
see [NOTICE.md](NOTICE.md). For commercial licensing, email robert@chronic.ro.
