# OpenHandScan engine drift investigation

**Decision — keep the production defaults unchanged.** Light smoothing and a narrower loop search reduced the whole-engine median laser discrepancy by 28%, from 0.829 to 0.595 mm. The same settings increased the front-engine median from 0.725 to 0.935 mm. Validate each proposed correction before using it.

The target is agreement with calipers within 1 mm, from pistons to a 600 mm engine. These experiments measure agreement between passes. The corrected mesh has yet to be rebuilt and measured. Even the improved whole-engine trajectory has a 90th-percentile discrepancy of about 2 mm.

## What the recordings showed

The scanner uses 1280 × 800 stereo cameras, a 60 mm baseline, four laser lines and an IMU. It tracks against a 2 mm TSDF and fuses a separate 1 mm mesh. The original investigation reported 44% stereo coverage and a median same-frame laser discrepancy of 0.2–0.3 mm after calibration correction. Relaxing the stereo matching thresholds introduced many large errors.

The saved whole-engine report recorded 16,550 tracked frames out of 16,706. Of 48 loop candidates, 36 lacked enough depth and eight had too few matches. Four passed ICP, then the raw-depth check rejected the proposed path. **Zero loops changed the saved trajectory.** The front-engine report retained six loops and classified the path as already straight.

The original piston observations also point to a recovery problem. Continuously tracked stretches required 0.4–0.7 mm of adjustment, compared with 2.6–3.4 mm after tracking loss. The piston recording was not part of this replay.

## Replay results

Each arrow compares the tracked path with the proposed path. Lower distances are better. Each row uses the laser queries supported under both paths, so the starting values vary slightly across rows. The candidate count is a cap. The whole-engine light-smoothing run found 81 candidates under its cap of 96.

| Recording | Cloud smoothing | Search | Candidate cap | Loops kept | Median gap (mm) | 90th percentile (mm) |
|---|---|---|---:|---:|---:|---:|
| Whole engine | Off | Wide | 48 | 4 | 0.840 → 1.019 | 2.526 → 2.453 |
| Whole engine | Off | Wide | 160 | 6 | 0.840 → 0.968 | 2.522 → 2.591 |
| Whole engine | 1.5 px | Local | 96 | 17 | **0.829 → 0.595** | **2.354 → 2.010** |
| Front | Off | Wide | 48 | 25 | 0.726 → 1.024 | 1.563 → 1.956 |
| Front | Off | Wide | 160 | 43 | 0.706 → 0.793 | 1.524 → 1.720 |
| Front | 1.5 px | Local | 96 | 28 | 0.725 → 0.935 | 1.553 → 2.035 |

A second sample of the same whole-engine recording gave 0.838 → 0.597 mm median and 2.402 → 2.072 mm at the 90th percentile. This checks sampling sensitivity. It does not establish performance on another part. The trials changed several settings together, so their individual contributions remain uncertain.

### Why the existing check missed regressions

[Straighten](../software/ohs/track/posegraph.py) counts depth agreement within 3 mm and checks for visibility conflicts beyond 10 mm. It selects up to 24 pairs per path and combines them. When no pair can be judged, the current rule allows the correction. On the whole engine, the unfiltered 48-candidate trial improved the depth fit from 65.1% to 67.1% while the laser median worsened. A coarse depth check alone cannot certify a 1 mm tolerance.

### How the laser comparison works

The [diagnostic](../software/tools/laser_pass_check.py) samples up to 50,000 saved laser points. It divides the recording into 15-second blocks and compares each query with blocks at least three block indices away. It fits a plane to 24 nearby laser points within 5 mm, rejecting rough patches, isolated lines and excessive extrapolation. Neither pass is registered to the final mesh.

The tool interpolates pose corrections onto saved laser points. This approximates a fresh fusion. It reports common-support distances, total supported comparisons and counts within 1 mm. A query may contribute to several blocks. Flat surfaces can hide sideways slides, and different repeats can look alike. The lasers also contributed to calibration, so this is a consistency test with shared error sources.

Export requires both random samples to have at least 1,000 common comparisons, a median improvement of at least 0.05 mm, no increase in the 90th percentile, more comparisons within 1 mm and at least 98% of the original support. These are experimental thresholds.

## Reproduce the comparison

Run PowerShell from the repository root on the scanner computer. The commands use the local Python environment and a single continuous recording. For the front scan, change the folder to `scan-20261222-004226`.

```powershell
Set-Location software
$env:OMP_NUM_THREADS = '2'
$scan = "$HOME/OpenHandScan/projects/test-0c65/scans/scan-20261221-224239"
$python = "$HOME/.venvs/ohs/Scripts/python.exe"

# Compare two unfiltered runs without exporting.
& $python -m tools.laser_pass_check $scan --filter-px 0 --candidates 48
& $python -m tools.laser_pass_check $scan --filter-px 0 --candidates 160

# Try light smoothing and local search. Export only if both samples improve.
& $python -m tools.laser_pass_check $scan --filter-px 1.5 --candidates 96 --local-only --output ../engine-224239-replay.csv

# Run the diagnostic tests.
& $python -m pytest -q tests/test_tools_laser_pass_check.py
```

The original experimental trajectory is `engine-224239-experimental.csv` in the local repository root. It contains 16,706 rows including 16,550 tracked poses. The tool refuses to overwrite an existing output. Choose a fresh filename outside the scan folder for each export. A CSV export leaves the saved scan and mesh unchanged.

## Engineering priorities

1. **Validate corrections by region and time.** Report the worst blocks and coverage losses alongside the global median. Compare against held-out laser profiles and caliper measurements across the length of the part.
2. **Improve loop verification.** Use geometry for precise alignment and image features for identity where grain is repeatable. Test competing poses one feature pitch apart. Reject ambiguous matches and require agreement across independent nearby loops. The existing large-correction count can include unrelated loops. [Pairwise Consistency Maximization](https://ieeexplore.ieee.org/document/8460217/) describes a way to check agreement.
3. **Treat recovery as a separate decision.** After a tracking loss, keep the recovered segment separate until multiple views confirm its placement. Replay the piston failure as a regression test.
4. **Keep local TSDF tracking and test overlapping submaps.** Point-to-plane ICP poorly constrains motion along flat or repeating surfaces. A 0.5° orientation error over 600 mm corresponds to about 5.2 mm of displacement. The gyro helps rotation but cannot directly anchor translation. Try overlapping 2–5 second segments, split at recovery, optimise their relative poses globally and rebuild from the original depth. Choose boundaries using overlap and uncertainty as evidence accumulates. See [InfiniTAM v3](https://arxiv.org/abs/1708.00783) and [BundleFusion](https://graphics.stanford.edu/projects/bundlefusion/).
5. **Measure stereo bias.** For focal length 1,100 px and baseline 60 mm, the first-order depth error is `Z² × |disparity error| / (1100 × 60)` with Z in mm. A 0.4 px bias gives about 0.14 mm at 150 mm, 0.38 mm at 250 mm and 1.23 mm at 450 mm. Bin signed stereo-minus-laser disparity by laser-predicted fractional disparity, image position and range. Fit on one recording, freeze the correction and replay another with the same tracking settings. Compare trajectory drift and laser discrepancies. See [Intel's subpixel linearity study](https://www.intelrealsense.com/wp-content/uploads/2019/07/White_Paper_on_Subpixel_Linearity_Improvement-1.pdf).
6. **Use laser profiles beyond crossings.** The whole-engine scan found 130 crossings against a minimum of 150. Test robust point-to-surface constraints against other time blocks, first in local tracking and then in a joint pose optimisation. Account for laser-plane calibration and timing uncertainty. Reserve separate profiles for validation.

The next acceptance test is a fresh mesh fused from the experimental path, compared with the original at the same voxel size and refinement settings. Check for doubled edges and measure known widths, bore spacings and long spans against calipers before changing defaults.
