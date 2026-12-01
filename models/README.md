# Models (not included)

Optional: the demo uses the files here when they're present and downloads any missing one from a public mirror. They're git-ignored. Check each file against `KNOWN_SHA256` in
`src/models.ts`. They have their own licences (see "Models and their licences" in the main README).

| File | SHA-256 |
| --- | --- |
| `inswapper_128_fp16.onnx` | `c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420` |
| `inswapper_128.onnx` | `a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7` |
| `w600k_r50.onnx` (from InsightFace `buffalo_l`) | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| `face_landmarker.task` (MediaPipe, Apache-2.0) | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `hyperswap_1a_256.onnx` (FaceFusion, ResearchRAIL: research use only; only for the demo's HyperSwap choice) | `c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add` |
| `selfie_multiclass_256x256.tflite` (MediaPipe, Apache-2.0; keeps hands in front of the face) | `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` |
