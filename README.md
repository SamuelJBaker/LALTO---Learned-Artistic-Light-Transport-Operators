# LALTO capstone: source reading copy

Samuel James Baker IV

Paper: [Learned Artistic Light-Transport Operators Recovery of Rendering Parameters from a Single Image by Exact Inversion, and the Identifiability Structure That Bounds It](https://doi.org/10.18130/gjnh-yg75)

## What this is

LALTO treats a path tracer as a forward model with a small set of named
operators, and asks whether the operator settings can be read back from a
single 8-bit image. Two operators act inside light transport (a band
quantizer on the diffuse cosine and an analytic ambient fill) and seven act
on the accumulated image (two tonal, four chroma, and saturation). The
renderer produces a labeled corpus of one Cornell scene. A ResNet-18
predicts the operator vector from the image, and an optimizer then refines
that prediction against an exact differentiable port of the grade chain
until the port's output matches the image to within 8-bit quantization. The
recovered vector is checked by re-rendering it on a second scene, the
atrium, that the recovery never saw.

## How it works

1. **Trace job.** `harness/manifest_run.cpp` (`ExecuteTrace`) sets the
   scene, camera, seed and transport operators, and runs the compute-shader
   integrator in `renderer/PathTracerGL.cpp` for a fixed number of
   dispatches. The output is the accumulation buffer as a 32-bit float EXR,
   written by `harness/harness_io.cpp` with a sidecar that records the
   resolved configuration and a payload hash.
2. **Grade job.** `harness/manifest_run.cpp` (`ExecuteGrade`) loads an
   accumulation EXR back into the renderer and runs only the
   post-accumulation shader (`pt::RunGradeOnly` in
   `renderer/PathTracerGL.cpp`) under a vector of seven grade operators. The
   output is the 8-bit PNG that recovery sees.
3. **Predictor.** `recovery/train.py` defines and trains a ResNet-18 with
   heads for seven continuous operators, hue as (cos, sin), and the band
   class. Its inputs are built by `recovery/build_cache.py`. Its output is
   the starting vector, and its band class is held fixed afterwards.
4. **Port of the grade chain.** `recovery/postaccum_torch.py` (`grade`)
   repeats the post-accumulation shader in PyTorch with the same constants,
   order and clamps, so the grade is differentiable in the operator vector.
   `recovery/exr_reader.py` reads the accumulation it starts from. Ambient
   fill is handled as an affine blend of two traces (`Bases` in
   `recovery/v11_common.py`).
5. **Dead-zone loss.** `recovery/v11_common.py` (`dz_pix`, `dz_loss`)
   charges nothing for a residual inside half a quantization step, since
   the 8-bit target cannot distinguish such predictions.
6. **Continuation solver.** `recovery/s14.py` (`run_candidate("SC")`) runs
   L-BFGS in three phases with a shrinking join width, with every
   evaluation behind a clamp-in-forward guard. The L-BFGS block runner and
   the hold-at-truth criterion are in `recovery/s13.py`; the gate that
   applies the criterion is `recovery/s1_admission_14.py`.
7. **Restart stage.** `recovery/a7_restart.py` (`candidate("A")`) counts
   the pixel-channels still outside the join after the continuation. If the
   count exceeds a threshold fixed on a gate set, it evaluates a coarse
   grid over the two tonal operators, restarts the continuation from the
   three best separated cells, and keeps the lowest final loss.
8. **Re-render on the atrium.** `recovery/sceneb_common.py` builds trace
   and grade jobs for the second scene at four cameras
   (`make_trace_B`, `make_grade_B`). The atrium geometry is in
   `renderer/PathTracerGL.cpp`. The true vector and the recovered vector
   are each rendered there and the two images are compared.

The harness takes a manifest as its only argument, and the `type` of each
job selects trace or grade (`main` in `harness/main.cpp`, `harness_cmd` in
`recovery/v12_platform.py`):

```
HarnessApp examples/paper_j5_traces.json
HarnessApp examples/paper_j5_grades.json
```

The two manifests in `examples/` are stored as they were run. The grade
manifest names the accumulation files the trace manifest writes.

## Results

Corpus of 33,031 labeled renders of one Cornell scene.

Amortized ResNet-18 predictor: 2 of 8 thresholds on the test fold.

Inversion against the exact port: 5 of 8.

Continuation with gated restarts: 8 of 8, mean normalized error 0.0184.

Shadow strength is exactly invariant on 881 of 3,438 judged test exemplars and is recovered at 0.039 on the other 2,557.

On a second scene at four cameras, recovered vectors re-render at a median LPIPS of 5e-6 against a threshold of 0.0172.

## Figures

One validation exemplar. The top row is the Cornell scene: the 8-bit image
given to recovery, and a fresh render of the vector the continuation
solver recovered from it. The bottom
row is the atrium graded under the true vector and under the recovered one.

| Cornell, target image | Cornell, recovered vector |
|---|---|
| ![Cornell target](figures/cornell_target.png) | ![Cornell recovered](figures/cornell_recovered.png) |

| Atrium, true vector | Atrium, recovered vector |
|---|---|
| ![Atrium true](figures/atrium_true.png) | ![Atrium recovered](figures/atrium_recovered.png) |

The vectors behind these images:

| Operator | True | Predictor | Recovered |
|---|---|---|---|
| `shading_bands` | 3 | 3 | 3 (held) |
| `ambient_fill` | 0.5168 | 0.6196 | 0.5167 |
| `value_remap` | 1.5116 | 1.6834 | 1.5115 |
| `shadow_crush` | -0.1764 | -0.1715 | -0.1764 |
| `saturation_vs_luminance` | 1.9794 | 2.0000 | 1.9793 |
| `warmth` | 0.7909 | 0.8242 | 0.7909 |
| `split_hue_axis` | 0.3003 | 0.2809 | 0.3003 |
| `split_shadow_strength` | 0.0176 | 0.4951 | 0.0179 |
| `split_highlight_strength` | 0.5735 | 0.5552 | 0.5735 |

## Files

| Section | File | Role |
|---|---|---|
| 3 The Renderer as Forward Model | `renderer/PathTracerGL.cpp`, `PathTracerGL.h` | Integrator, accumulation, both scenes, and the entry points the harness calls |
| 3 | `harness/manifest_run.cpp` | Trace and grade jobs, sidecars |
| 3 | `harness/harness_io.cpp`, `harness_io.h` | EXR read and write, payload hash, environment record |
| 3 | `harness/main.cpp` | Entry point and pinned cameras |
| 3 | `renderer/Window.cpp`, `RenderDeviceGL.cpp`, `GraphicsGL.h`, `CMakeLists.txt` | GL context and the build file with its floating-point flags |
| 4 The Operator Set | `renderer/PathTracerGL.cpp` | Operator registry, the two transport operators in the trace shader, the grade chain in the tonemap shader |
| 5 Corpus and Success Bar | `harness/genmanifest.cpp` | Corpus manifest generator |
| 5 | `recovery/build_cache.py` | Labels, folds and masks, and the 256x256 image cache |
| 5 | `examples/bar_spec.json`, `recovery/common.py` | Ranges, thresholds and masks |
| 5 | `recovery/metrics.py` | Judged error per operator |
| 6 Recovery | `recovery/train.py` | Predictor |
| 6 | `recovery/postaccum_torch.py`, `recovery/exr_reader.py` | Port of the grade chain and its input reader |
| 6 | `recovery/v11_common.py` | Dead-zone loss, affine blend of two traces |
| 6 | `recovery/refine_joint.py` | Parameterization, clamps, error functions, and the Adam then L-BFGS inversion |
| 6 | `recovery/s13.py`, `recovery/s14.py` | L-BFGS blocks, hold-at-truth criterion, guard, continuation solver |
| 6 | `recovery/a7_restart.py`, `recovery/a7_run.py` | Restart stage and its drivers |
| 6 | `recovery/s1_admission_14.py` | Hold-at-truth gate |
| 6 | `recovery/v12_common.py`, `recovery/v12_platform.py` | Shared helpers and the harness launcher |
| 7 Results | `recovery/sceneb_common.py` | Atrium jobs |
| 7 | `recovery/make_fidelity_manifests.py` | Jobs that re-render recovered vectors on the Cornell scene |

## Dependencies

None of these are included.

| Dependency | Version used |
|---|---|
| OpenGL | 4.6 core, compute shaders (`#version 460`) |
| GLAD | generated loader for GL 4.6 core with `GL_ARB_timer_query` |
| SDL | 3.2.5 headers, linked against 3.4.22 |
| Dear ImGui | 1.92.8 |
| tinyexr | single header, with miniz 11.0.2 |
| stb_image_write | 1.16 |
| nlohmann/json | 3.11.3 |
| CMake, compiler | CMake 3.20 or later, C++20, GCC 16.2.1 |
| Python | 3.13 |
| PyTorch, torchvision | 2.6.0 (CUDA 12.4), 0.21.0 |
| NumPy, Pillow | 2.4.3, 12.1.1 |

## About this copy

This is a reading copy and is not arranged to build. It was taken from the
tree whose `PathTracerGL.cpp` hashes to `4fa813ee8dded33d`, the renderer of
the October renders. Comments were rewritten and code tokens are unchanged
apart from two path strings, in `recovery/v11_common.py` and
`recovery/refine_joint.py`, where a user-specific prefix was replaced with
`C:\path\to`.
