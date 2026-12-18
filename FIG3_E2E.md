# Fig. 3 end-to-end rendering and pose latency

Use this protocol for the continuous N3DV `flame_steak` cam00 sequence. The
operator-only scripts use different letters and a different JSON schema.
Keep all inputs and run outputs outside Git. The examples assume Bash,
PyTorch with CUDA, plyfile, NumPy, Ninja, the local toolchain and gsplat 1.5.3.

## Paths and scope

| Group | Deformation | Pixels | Scheduling |
| --- | --- | --- | --- |
| A | PyTorch FP32 | native gsplat | Same frame, serial |
| B | v8 | native gsplat | Same frame, serial |
| C | v8 | v8 | Same frame, serial |
| D | v8 | v8 | Overlap next prefix with current projection and sorting. Submit raster then next deformation on one stream. |
| E | v8 | v8 | Same preparation fork as D. Submit next deformation on its prefix stream and current pixels on the projection stream. |
| F | v8 | v8 | Join the prefixes and run a single static fused kernel. |
| G | v8 | v8 | Join both prefixes and use independent persistent tile queues in one fused kernel. |

The original waterfall follows A → B → C → D → F. E, F and G each compare
to D. The summary also reports E/G and F/G time ratios when available.
D measures the combined change in frame ordering and preparation overlap.
E allows concurrency. Use a CUDA timeline to measure actual overlap.

| Model | Steps | Gaussians | Time | Supported groups | Pose groups |
| --- | ---: | ---: | --- | --- | --- |
| 4dgs | 14000 | 111525 | i / 300 | ABCDEFG | CEFG |
| ed3dgs | 80000 | 158431 | i / 300 | ABCDEFG | CEFG |
| d3dgs | 40000 | 1663300 | i / 299 | ABCDEG | CEG |

The standalone renderer uses its own two-slot HexPlane CUDA Graph with live
timestamps. It implements the prefix overlap pattern of full_mlp_overlap_graph
without calling the sibling profile selector or the old v7 wrapper.
Only HexPlane is captured. Each slot replay still performs the full query.
The 4DGS leaf variants for B–F are `deform_v8_m32_fp32`, `raster_v8_r8_b64` and
`fused_v8_static_r8_b64_m32_fp32` with candidate-aware pairing. The
`fp32` suffix describes the backbone. The v8 heads have packed FP16
weights. All groups disable TF32. Compare B to A with the reported FP32
error, since this step also changes arithmetic precision.

E-D3DGS uses the trained time offset, coarse/fine interpolation and
`ed3dgs_fused_v8_dual_m64_fp16_d4_c6`. Deformable 3DGS uses
`d3dgs_fused_v8_m64_d8c` with a non-Blender, non-6DoF network. The 63
spatial and 21 temporal features are encoded per frame, with padding before
the skip vector. Both models use mixed arithmetic in B–E and the same v8
raster as 4DGS. Deformable 3DGS still rejects F.

## E-D3DGS static fusion

The merged v8 rasterizer includes the ellipse culling guard from `fd9d242`.
To reproduce the original E-D3DGS F runs with the raster math from
`4db8de6`, use commit `b6713de`.

Select `--model ed3dgs --groups F` in the end-to-end CLI. F works independently
of G. Both use the same device selection (`--g-profile auto|orin|thor`).
There is one F schedule. It uses `ed3dgs_coloc_v8_static_r4_b32_m64_fp16_c5`
on Orin and the `c6` specialization on Thor. The suffix is a launch bound.
Both use 4 raster warps and 4 deformation warps per block, batch 32,
64 Gaussians per deformation tile and the same dual-branch arithmetic as G.

Each 16×16 raster tile owns one CTA. With fewer deformation tiles, divide
the raster tiles into one contiguous interval per deformation tile. The
earliest raster tile with the highest candidate count in each interval
also processes that deformation tile. With between one and two deformation
tiles per raster tile, pair the first pass one-to-one and distribute the
extra tiles by the same rule. Equal counts and larger ratios use grid stride.
Coarse and fine share an FP32 workspace indexed by deformation tile. Its
high-water allocation per device is 16 KiB per tile. Serialize calls on the
render stream. No work queue, early stop or tail launch is needed.

The preset uses `blocks=0`, `mode=2`, both early-stop arguments zero and
profiling off. During untimed verification only, `verify_counts=True` returns
one counter per tile in `out[-1]`, raster first. Each counter must equal one.
The trace records the verified tile counts per pair. Timed calls disable
the counters. The first deformation and final raster use standalone kernels.

For D-NeRF, add `--dataset dnerf --scene <scene> --gaussians <count>` and
provide the model's test camera JSON and iteration 30000 checkpoint.
The `dnerf_` variants output three geometry heads. The base cloud supplies
opacity and SH. There are 20 test views, 19 pairs and 20 outputs. N3DV
uses five activated heads, 49 pairs and 50 outputs in throughput runs.
The G-only manifest runner and the operator-level group names are unchanged.

## G presets

The [integration guide, §3](.agents/docs/integration-and-usage-guide.md)
lists the following persistent kernels. The default `--g-profile auto`
selects Orin on SM 8.7 and Thor on SM 11.0. Use `--g-profile thor` or
`--g-profile orin` to hold a preset constant across devices. Explicit
selection is required for other architectures. The runner records the
selected preset, standalone and fused variants and launch arguments in
`meta.pipeline.dynamic`. A failed launch aborts the sequence.

| G configuration | Thor | Orin |
| --- | --- | --- |
| 4DGS FP32 backbone (default) | `fused_v8_pers_r8_b32_m64_fp32_c4` | `fused_v8_pers_r8_b32_m64_fp32_c4` |
| 4DGS `--g-4d-precision fp16` | `fused_v8_pers_r8_b64_m64_fp16_c4` | `fused_v8_pers_r8_b64_m64_fp16_c3` |
| E-D3DGS | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c6` | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c5` |
| Deformable 3DGS | `d3dgs_coloc_v8_r4_b32_m64_d8c_c3` | `d3dgs_coloc_v8_r4_b32_m64_d8c_c2` |

All use `mode=2`, automatic blocks and profiling off. Only the Orin
Deformable preset enables bidirectional early stop (`early_stop_mode=3`,
`min_stop_tiles=0`). Tail work stays on the render stream. The second
stream only prepares time-dependent inputs for G. The non-Blender model
keeps its real 84-dimensional encoding padded to 96. The guide's Blender
time network does not apply to this checkpoint.

For 4DGS, G uses `deform_v8_m64_fp32` or `deform_v8_m64_fp16` on the
first frame. The other two models use their B–E standalone deformation.
All three finish with `raster_v8_r8_b64`. These kernel choices can also
change tile and warp layouts. D/G and F/G measure the full configuration
change, including any explicitly selected precision change.

## Prepare and verify

Set `CKPT` to a directory containing `cfg_args` and
`point_cloud/iteration_<steps>/point_cloud.ply`. The deformation weights are
`deformation.pth` beside the PLY for 4DGS/E-D3DGS and
`deform/iteration_40000/deform.pth` for Deformable 3DGS. Set `CAMERA` to
the model-specific cam00 JSON. It includes model (4d/e/d), scene, camera,
width, height, R, T, FoVx, FoVy and the complete 300 timestamps. Use the
same trusted checkpoint and camera on both systems. Compare the run's
`meta.sha256` before combining results.

```bash
source env.sh
MODEL=4dgs
RUN=.cache/fig3-e2e/$MODEL
common=(--model "$MODEL" --checkpoint "$CKPT" --camera "$CAMERA")
# With an existing gsplat_cuda.so, put its directory on PYTHONPATH and add
# common+=(--prebuilt-gsplat)
python3 -B -m unittest -v test_fig3_e2e
python3 verify_fig3_e2e.py "${common[@]}" --frames 3 --out "$RUN/smoke.json"
python3 verify_fig3_e2e.py "${common[@]}" --out "$RUN/verify.json"
python3 bench_pose_latency.py "${common[@]}" --check-only --out "$RUN/pose-check.json"
```

These commands do no performance timing. Choose fresh output paths on each
run. Use `--groups DEFG` for 4DGS or E-D3DGS scheduling, `--groups DEG` across all
models, or `--groups G` alone. Pose checks accept `--groups CEG` for all
models. G is included by default. Each verification
recomputes serial inputs at the intended time. It compares all deformation
heads (activated state for E-D3DGS) bitwise against independent serial calls
at matching precision. It compares RGB and depth against gsplat pixels on the
same state with absolute tolerance 1e-4 and relative tolerance 1e-5. An
additional `vs_fp32` section measures the maximum absolute error and RMSE
against native FP32. Inspect these values for image quality separately.

The recorded host dispatch log includes the real stream handles, group leaf
names, frame/time indices, graph replays and cross-frame pairs. A failed
kernel or a wrong path aborts the run. With 50 frames the first deformation
and final raster are standalone in D/E/F/G, giving 49 pairs and 50 RGB+D
outputs. F has exactly 49 static launches and G has 49 persistent launches.
No pose enters the next prefix.

## Explicit measurement commands

Check GPU availability, power mode, clocks, memory and disk before running.
Keep the same power policy and camera sequence for all groups on a device.
Run each model and device separately. The commands below perform measurements.

```bash
python3 bench_fig3_e2e.py "${common[@]}" --out "$RUN/throughput.json"
python3 summarize_fig3_e2e.py "$RUN/throughput.json" \
  --out "$RUN/waterfall.json" --csv-out "$RUN/rounds.csv"
python3 bench_pose_latency.py "${common[@]}" --samples 300 --period-ms 33.333 \
  --out "$RUN/pose.json"
python3 summarize_fig3_e2e.py "$RUN/pose.json" \
  --out "$RUN/ready.json" --csv-out "$RUN/ready.csv"
```

Throughput includes a mandatory untimed validation and at least one warmup
sequence per group. Each of six rounds rotates the first group and times
cam00 frames 0–49 for N3DV or test frames 0–19 for D-NeRF.
Each interval uses a device sync at both boundaries and
a monotonic host clock. It includes all per-frame GPU preparation, state
updates, projection, sorting, both main operators, stream joins, RGB+D
materialization and host dispatch logging. Static weight packing, JIT,
validation, display and file I/O stay outside. Divide by the frame count,
then take the median of six intervals. FPS = 1000 / median ms. Saved ms =
parent minus child and step speedup = parent / child. The CSV follows the
throughput sheet column order. With seven groups, six rotations give six
different starting groups. Extend the original template by one throughput
row and one pose block for G before pasting the expanded CSVs. The last
throughput field is the path validation flag.
Review the separate errors before accepting a mixed-precision result.

## Pose and optical records

Every group uses the same seeded translation sequence, with one outstanding
pose and a common minimum interval. The time index cycles through 0–49.
The CPU view is uploaded immediately before projection. Record the actual
injection intervals to identify missed pacing when a group takes longer.
A CUDA event after RGB+D materialization is synchronized on the host. Both
injection and notification use `time.perf_counter_ns`. This endpoint includes
notification overhead. Queue depth limits pending renders, independently of
display buffering. Per-group images and views are retained for post-run
verification (about 6.6 GB for 300 RGB+D frames). Verify the actual view
hash, RGB and depth against serial C at the same timestamp for C/E/F.
G uses a separate serial reference with G's standalone deformation and
the same backbone precision, leaving C unchanged. A fixed-time
two-view switch and return must produce distinguishable images, then recover
the initial one. `--check-only` performs these checks without reporting latency.

A software-only run yields **Pose-to-Render-Ready**. For a real optical
measurement, attach a monitor and a light sensor and use OpenCV with an
active display. Add `--display` to the timed pose command. Observe the upper
left 96 × 96 patch in the image, which alternates white (1) and black (0)
beginning with white after a blank reset. The program prints the run ID and
group for the external recorder. Record actual threshold transitions and
associate each one with its group and 1-based sample. Do not infer a missing
transition from software timestamps. Display submission time is diagnostic.

Supply a CSV with header `run_id,arm,sample,level,sensor_ns`, one measured
edge per sample. Use two shared synchronization edges that bracket the
capture to map an independent sensor clock to the host clock by linear
interpolation. Use `--same-clock` instead of anchors only for a sensor
already timestamped in that host clock domain.

```bash
python3 summarize_fig3_e2e.py "$RUN/display.json" --optical "$EDGES" \
  --anchor "$SENSOR_START_NS" "$HOST_START_NS" \
  --anchor "$SENSOR_END_NS" "$HOST_END_NS" \
  --out "$RUN/optical.json" --csv-out "$RUN/optical.csv"
```

The importer checks sample identity, polarity, clock range, order and
completeness. Only a display run with matching optical data adds
**Pose-to-Photon**. Percentiles use linear interpolation at (n−1)q.
The pose CSV uses one common relative millisecond origin across groups and
leaves optical cells empty for software-only runs. The external recorder,
clock calibration, display pipeline and sensor placement need a hardware
check before interpreting photon measurements.
