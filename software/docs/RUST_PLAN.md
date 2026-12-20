# OpenHandScan: Rust plan

Written 2026-12-18, at the owner's request: move the whole code base to Rust, to make the scanner as fast, efficient and accurate as it can be.

**Status (2026-12-18).** Steps A1 and A2 are built: the module `ohs_native` (`software/native`) and the laser line extraction except its OpenCV filter, identical to the Python code bit for bit (`tests/test_native.py`). Everything else here is a proposal.

## 1. The rule

**The scanner works after every step, and no number changes unseen.**

- One part moves at a time. The Python part it replaces stays until the Rust part has run beside it on real recordings.
- Where the same arithmetic can be done in the same order, the Rust part must give the same numbers bit for bit, tested with `np.array_equal`, never with a tolerance.
- Where it cannot (a library is replaced whose order of operations is its own), the change is judged by the scorecard (`software/tools/scorecard.py`) on the kept recordings, and the plan says so before the work starts.
- A speed claim is a measurement: alternating runs through the PC's waiting line, with nothing else running. Not an estimate.
- Thin parts keep the owner's rule: nothing is thinned, closed or removed unseen.

## 2. What "the whole code base" is

| Part | Lines | Language now | Plan |
|---|---|---|---|
| Engine (`software/ohs`) | 102,000 | Python | Rust, in the order of section 5 |
| Tests (`software/tests`) | 89,000 | Python | Tests that speak HTTP stay as they are; unit tests move with their module |
| Tools (`software/tools`) | 15,500 | Python | Stay in Python until the engine has moved; they call the engine |
| App (`software/ui`) | 76,000 | TypeScript | Stays. It runs in the window, and Rust does not replace it |
| Board program (`firmware`) | 1,000 | MicroPython | Stays (section 7) |

The engine by folder, largest first: server 27,900; track 16,100; app 12,000; mesh 8,200; vision 5,600; calib 5,200; measure 5,100; sim 5,100; cad 3,200; inspect 3,100; devices 2,300; align 2,300; report 1,700; io 1,400; fea 1,100; assist 1,000.

## 3. What Rust gives, and what it does not

**It gives:**

- **Threads that run at the same time.** Python lets one thread run Python code at a time. The engine's laser, tracker, reader and calibration threads wait for each other. Rust code has no such lock.
- **No per-call cost.** The engine does thousands of small array operations per frame; each costs more in bookkeeping than in arithmetic.
- **One program.** No Python to install, no 400 MB of packages, a faster start, a smaller installer.
- **Memory under control.** Buffers are reused instead of made again for every frame.
- **Mistakes caught when building**, not during a scan.

**It does not give:**

- **Faster work on the graphics card.** Depth (about 123 ms of about 190 ms per frame on the Radeon 680M, measured 2026-12-18) runs in OpenCL kernels. Rust starts the same kernels. Faster depth is kernel work, a separate matter (section 8).
- **Better accuracy by itself.** Accuracy comes from the methods. Rust helps where time is the limit: what is too slow to run on every frame today may fit.

## 4. The libraries in the way

| Library | What the engine uses it for | In Rust | Same numbers? |
|---|---|---|---|
| pyopencl | Depth, the mesh model, the tracking filter | `opencl3`, the kernels unchanged | Yes: the same kernels |
| OpenCV | Filters, remap, PNG files, ArUco and ChArUco boards, camera calibration, the camera itself | **Decision 1**: the `opencv` crate (the same C++ library underneath) or pure Rust | Crate: yes. Pure Rust: filters yes with care, calibration no |
| Open3D | Marching cubes from the voxel grid, Poisson surfaces, ray casting, point-cloud alignment | No equal exists. Written anew, part by part | No. Judged by the scorecard (**decision 2**) |
| SciPy | Nearest-neighbour trees, sparse matrices, graph components, least squares | `kiddo`, `sprs`, `faer`, or own code | Trees and graphs: yes. Solvers: to rounding |
| numpy | Everything | `ndarray`, plain slices | Yes, when the order of operations is kept. A sum whose order the library chooses (BLAS dot products, `np.convolve`) is the exception |
| FastAPI, uvicorn | The engine's 164 addresses | `axum`, `tokio` | The contract is `docs/APP_API.md`; the app does not change |
| pywebview | The window | `wry` or Tauri | Not applicable |
| pyserial | The control board | `serialport` | Yes |
| numba | One compiled loop | Gone | Yes |

## 5. The order

Each step is a branch, lands by itself, and leaves a working scanner. Sizes: **S** days, **M** a week or two, **L** several weeks, of agent sessions with the owner reviewing.

### A. Compiled steps inside the Python engine (M)

The module `ohs_native`, optional, called from Python. Bit-identical throughout.

- **A1 (done).** Laser lines: the ridge candidates and their centres. The extraction takes 11.6 ms a picture in place of 16.4.
- **A2 (done).** The rest of the laser extraction, identical to the Python code bit for bit (`tests/test_native.py`, on made-up pictures with every setting of the linking, the checks, the fit and the trimming, and on 48 recorded rectified pictures). Moved, in the order of their cost: the crossing of the two families (`cross_stage`: points found by both, points near a line of the other, the chaining of segments; a grid in place of scipy's `cKDTree`); the linking into tracks, the checks of the segments, the fit along each line and the trimming (`axis_tail`, replacing the numba loop too); the adaptive floor (`noise_threshold`). Measured on the 48 pictures (800 x 1280), alternating Python, A1 and A2 eight times through the waiting line: Python 21.2 ms a picture (median; best 20.3), A1 steps only 15.0 (best 14.0), A2 10.2 (best 9.4). Output identical in every round. What is left: the response filter (`cv2.sepFilter2D`, about 4.5 ms, OpenCV's own order of sums and fused operations, so not copied), the candidates, centres and tail in Rust (about 3.5 ms), and under 1 ms of NumPy calls between them.
  **Two places stay in Python where the numbers cannot be promised.** (1) The fit along a line sums with `np.convolve`, whose order NumPy leaves to its BLAS library: for windows of up to 15 taps (`smooth_half` up to 7, the default is 6) NumPy adds in order and Rust does the same, checked once per window size on the machine at the first use; longer windows are summed in blocks and run in Python. (2) A crossing query whose nearest point depends on the order of scipy's tree (two points equally near, or one on the edge of the radius) hands the whole step back to Python; on the 48 recorded pictures that is the exception (the test requires 90 % compiled).
- **A3 (done).** Laser points: the stereo residual, the right camera's measurement and the depth check (`points.rs`, `tests/test_native_points.py`). The step takes 1.25 ms a frame in place of 4.63, identical.
- **A4 (done).** The tracker's processor side (`track.rs`, `tests/test_native_track.py`): the depth cleaning (`clean_depth`, `with_raw_depth`), the source points of each level (`source_level`), the pairing and its gates (`associate`, `normal_gate`) and the rows of each alignment step (`icp_rows`), all called from `ohs/track/markerless.py` and `ohs/app/pipeline.py` with the Python code as the fallback. Measured on 150 frames, three alternating runs each: the tracker 68.5 ms a frame in place of 77.7. **What is left in the tracker is not for Rust:** the products `Jw.T @ J`, `np.linalg.solve` and the rotation maps (the library's own order of operations), about 15 ms of waiting for the graphics card's ray cast, and pieces under 2 ms. The helpers of the re-lock and the slip check are not called on a normal frame and were not measured. The compiled dot product and norm of 3-vectors follow NumPy's order of sums, which a test pins (`test_einsum_and_norm_order`); there is no check at run time.
- **A5 (measured, not done).** Reading a recording: of about 14 ms a picture, 13 are the PNG decoding inside OpenCV, already in a thread of its own. Nothing to gain without another decoder, which is a new library.
- **A6 (done).** The calibration check before a scan (`ohs/calib/selfcal.py`), which runs the laser extraction on up to 300 pictures of the recording. Three alternating runs each: 34.8 s in Python, 14.6 s with A1 to A3, 13.5 s with the one piece of its own that was worth moving, the search for the nearest pair of two lines (`selfcal.rs`, `crossing_candidates`: Rust names the few candidate cells, `np.hypot` and `np.argmin` still decide). The report was identical in all nine runs. Of what is left, a third is PNG decoding and most of the rest OpenCV.

**The whole of step A, measured** (600 frames of one recording with Studio's Make mesh settings, three alternating pairs through the waiting line, mesh, camera path and laser points identical in all six runs): 152.7 s without the module and 139.8 s with it (medians), so 8 % less time; 217 s of processor time against 167 s, so 23 % less; a frame 238 ms against 219, of which depth on the graphics card is about 127. `tests/test_app_process_unchanged.py` passes with the module on and off.

**Gate:** a measured gain on a whole Make mesh, through the waiting line, on at least two recordings. **Met, with a limit.** A second recording (600 frames, two alternating pairs, the three files identical in all four runs): processor time 127 and 130 s with the module against 183 and 186 s without, so 29 % less; the run times were 110 and 133 s against 121 and 129 s, too far apart between runs of the same kind to show a gain.

**The other two passes, measured** (the first recording to frame 2400, 1,200 frames, the passes chained as `ohs/server/processing.py` chains them):

- **Straighten** takes 130 s with the module and 142 s without, the outputs identical. Of the 130 s, 101 are a second run over every frame (the fuse at the corrected poses), 20 the laser crossings and 9 the closing of the loops. Summed over its threads, the fuse spends 47 s on the files of kept depth (zlib and reading), 40 s in OpenCV, 27 s waiting for the graphics card, 23 s decoding PNG pictures, 13 s in the module and 33 s in the engine's own Python, the last spread over more than a hundred lines of which none is above 4 s. **Nothing there is a step for this module.**
- **Refine with lasers** takes 4 s, 60 % of it scipy's sparse products. Not worth a step.
- **What would shorten Straighten is not a language.** The first pass did not keep the depth of 117 of 1,200 frames because the writer was busy, so the second matches them again on the graphics card; the kept depth is compressed with zlib and copied once more when read (`ohs/app/process.py`, `_decode`); the laser lines are extracted a second time. Each is a change to the engine, to be measured as one.
- **The kept depth, done (2026-12-18).** zlib took about 230 ms a frame to compress, longer than a frame takes, which is why frames were not kept. Only 18 % of a frame's pixels hold a depth, so the file is now a bit mask and the values under it, with a checksum and no compression (`DepthCache`, format 2): 21 ms to write, 23 ms to read, bit for bit the same arrays, files 38 % larger (2.4 against 1.75 MB a frame). One run of each, back to back on the same 1,200 frames, outputs identical: the first pass kept 1,200 frames instead of 1,040, in 346 s against 353 s, with 462 s of processor time against 717 s; Straighten took 130 s against 173 s (its fuse 93 s against 136 s). The laser lines are still extracted twice.
- **The near check, kept too (2026-12-19).** Keeping the laser lines would save little: they are extracted in side threads and the fuse waits about 5 ms a frame for them. The near check runs in line, 19 ms a frame, on pictures the first pass already checked, so its result (share, picture, agree; not the switch, which follows the frames before) is now kept beside the depth (`DepthCache.put_near`, `near.json`). Two runs of each in turn on the same first pass, outputs identical: Straighten 84 s and 84 s against 113 s and 108 s, its fuse 55 s against 84 s and 78 s.

So step A is finished as far as it pays: what is left in Python on a frame's path is small, or belongs to a library, or waits for the graphics card. More speed from Rust needs step B.

### B. The frame loop in Rust (L)

`ohs/app/pipeline.py`, `ohs/track/markerless.py`, `ohs/track/recon_tsdf.py`, `ohs/track/volume_gpu.py`, `ohs/vision/depth_gpu.py`: one Rust pipeline that owns the loop and the graphics card, with the kernels unchanged. Python calls it once per scan and gets the report. From here Python is out of the per-frame work.

**Gate:** the same mesh bit for bit on the GPU path, on the kept recordings. The CPU path (OpenCV's matcher) follows decision 1.

**Wait for:** the main session's changes to the tracker, the pose graph and the scan session, which are in flight.

**Measured before starting (2026-12-19): step B would save little.** One first pass of Make mesh (600 frames, the module on), the main thread sampled every 6 ms. Of a frame's 200 ms the main thread waits 156 for the graphics card (the depth 129, the ray cast 12, the tracking filter 5), spends 17 in OpenCV (the near check's matcher and template search, the rectification), 8 in the module, 6 in NumPy's matrix products, and about 20 in the engine's own Python. Of those 20, 3 hash the frame for the kept depth and 5 copy the depth for its writer; what a loop in Rust would remove is the rest, some 10 ms in a frame, 5 %. The estimate of 30 to 50 ms was wrong. So step B is not started.

**OpenCV from Rust gives the same numbers (2026-12-19).** The official OpenCV 5.0.0 library called through the `opencv` crate (0.102, Microsoft's toolchain) against the installed `cv2`: 25 routines of the frame's path byte for byte the same on three recorded frames; the same library through its own Python binding, 62 of 62. The build needed three workarounds (a stand-in for the `clang` program, the check of the compiler's version switched off, two unused symbols of the neural-network part forced past the linker), and the module would have to move from the MinGW toolchain to Microsoft's. Decision 1 is open; this says only that the crate does not change numbers.

**What the measurement points to instead: the next frame's depth begun while a frame is tracked.** The pipeline can do it (`process(ahead=...)`, the live scan's `[live] depth_ahead`); Make mesh did not use it. It is now on in Make mesh's tracking pass (`ProcessParams.depth_ahead`, `ohs/app/process.py`; `OHS_MESH_AHEAD=0` in the environment turns it off; a tracked pass only, never across a laser-only frame, a cut or a forgotten near switch). The depth and the near check of a frame begun ahead are kept for the later passes like any other (`ohs/app/pipeline.py`).

The order on the graphics card matters: the next depth is queued behind this frame's ray cast, not before it (the tracker calls `MarkerlessTracker.after_ray_start` once its ray cast is queued). Queued before it, the ray cast waited 94 to 135 ms behind the depth and a second recording gained nothing (141 and 143 s against 138 and 140 s).

Measured 2026-12-19 on the mini PC (Radeon 680M), 600 frames, taking turns, with the final order:

| Recording | On (s) | Off (s) | Less |
|---|---|---|---|
| scan 20261216-161108 | 154, 156, 157 | 170, 174, 170, 177 | 9 % |
| scan 20261214-191005 | 115, 122 | 129 | 8 % |

The mesh, the camera path, the laser points and every kept file are identical with it on and off in every run. Processor time rises (about 335 s against 260 s on the first recording): the work overlaps, it is not less. Tests with it on: 366 on the graphics card (0 failures, 3 skipped), 71 on the processor.

On a faster card it gains nothing and costs nothing: on a laptop's RTX 3070 Ti (depth 39 ms a frame against about 130 here) the pass took 84 and 80 s with it against 82 and 82 s without on the first recording, 77 and 75 s against 75 and 75 s on the second, the same files with it on and off; its tests 361 passed, 5 skipped. There is little waiting for the card to overlap there.

Not measured: the whole Make mesh (the later passes after a pass tracked this way read the same kept files, which are identical), and more than 600 frames.

### C. The mesh out of the model (M)

Marching cubes, the fixed order, the cleaning and the export (`ohs/track/export.py`, `ohs/mesh/order.py`), without Open3D. Poisson surfaces written anew or kept as an option that needs Open3D.

**Gate:** the scorecard, since Open3D's own order of operations cannot be copied. Thin walls checked by `tests/test_recon_thin_feature.py`, `tests/test_mesh_thin_parts.py` and the wall study (`tools/wall_thickness_study.py`).

### D. Working on the part (L)

`ohs/mesh`, `ohs/measure`, `ohs/align`, `ohs/inspect`, `ohs/cad`, `ohs/report`, `ohs/fea`: about 24,000 lines, mostly geometry on arrays. These are the Viewer's tools, where a wait is felt directly.

### E. Calibration and the devices (L)

`ohs/calib`, `ohs/devices`, `ohs/vision/targets.py`. The most OpenCV in the engine: board detection and the camera solve. With the `opencv` crate the numbers stay; in pure Rust every calibration changes slightly and has to be proven again on the kept calibration sets.

### F. The engine's desk (L)

`ohs/server`: 27,900 lines, 164 addresses, the jobs, the projects on disk. The app and `docs/APP_API.md` do not change, so the tests that speak HTTP (most of `tests/test_server_*`) run against the Rust server as they are. This is the largest part and gives the least speed; it comes late because it is what lets Python go.

### G. One program (M)

The window (`wry` or Tauri), the installer, the simulator (`ohs/sim`), the tools. Python is no longer needed to run Studio.

## 6. What it costs

- **Size.** About 100,000 lines of engine and the tests that prove them. Steps A to C are where the speed is; D to G are most of the lines.
- **Two engines for a while.** Until G, a fix may have to land twice. The main session's work goes on in Python meanwhile, so each step ports a part only when it is quiet there.
- **Builders need Rust.** From step A on, a build from source needs the Rust tools, or ready-built files have to be offered for Windows, Linux and macOS (**decision 3**).
- **The risk is accuracy, not speed.** A port that is 1 % different in a place nobody tests is worse than a slow one. Hence the rule in section 1.

## 7. The board program stays

`firmware/main.py` is 1,000 lines of MicroPython that switch the lasers and keep them safe: all lights off at start and when the PC is silent for 1.5 seconds. It is not what makes anything slow, it has been tested on the real board, and a rewrite risks exactly the code that must not fail. Rust on the Pico is possible later; it is not part of this plan.

## 8. Faster depth is a separate matter

Depth is most of each frame and runs on the graphics card. What could make it faster is not a language: fewer disparities searched, a coarser first pass, depth for the next frame started while this one is tracked (already an option, `ENGINE_PLAN.md` X4q-5), or a stronger card. Each needs its own measurement on this PC, and none is promised here.

## 9. What the owner decides

1. **OpenCV:** keep it under Rust through the `opencv` crate (the same numbers, but the C++ library still ships), or replace it part by part (one program with no C++ library, but calibration numbers change and must be proven again). Suggested: the crate first, replace later where it pays.
2. **Open3D:** accept that the mesh is no longer bit-identical once marching cubes is written anew, and judge it by the scorecard. There is no other way to leave Open3D.
3. **Builds:** offer ready-built files for the three systems from step A on, or ask builders to install Rust.
4. **How far:** A to C give the speed. D to G give one program without Python. They can be decided when C is done.

## 10. How the work is done

- A branch per step, cut from main, merged by the main session.
- Heavy runs go through the waiting line (`turn.py` with `quiet.py`), one at a time: this PC switches itself off under two graphics-card jobs at once.
- Each step's commit says what was measured and how.
