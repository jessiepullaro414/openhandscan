# Faster depth on the graphics card: what was measured (2026-12-18)

Measured on the owner's mini PC (Ryzen 7 7735U, Radeon 680M, power plan High performance), one job at a time through
the waiting line, on the recording of scan 20261216-161108 (1280x800, 150-450 mm, 304 disparities). Every comparison
took turns (old, new, old, new) and compared the depth bit for bit.

## Where the time goes

| Per frame | ms |
|---|---|
| The matcher alone (`tools/depth_timing.py`) | 118 |
| Its kernels on the card | 100 |
| `sgm_horizontal` / `sgm_vertical` | 47 / 42 |
| Every other kernel together | about 11 |
| A whole frame in the pipeline, with or without the laser threads | 229 / 230 |

The two aggregation kernels are nine tenths of the card's time. Their time follows the disparity count and the picture
size.

## Done: one row per group for a wide range (`GpuTuning.lines_h_wide`)

Above 256 disparities the horizontal kernel is faster with one row per work-group, below it with two (today's).
The numbers are in the comment at `GpuTuning.lines_h_wide`. For the owner's range: 104.6 against 112.2 ms (7 %), the
same depth. 272 disparities not measured (256 and 288 were).

On a second card, an RTX 3070 Ti Laptop (2026-12-20, the recording of scan 20261216-161108 at 1280x800, taking turns,
the same depth bit for bit in every comparison), the gain is 1 to 2.5 % instead of 5 to 7 %:

| Disparities | One row (ms) | Two rows (ms) |
|---|---|---|
| 288 | 30.9 | 31.3 |
| 304 | 36.2 | 36.7 |
| 336 | 36.6 | 37.5 |
| 400 | 41.0 | 41.6 |
| 496 | 46.0 | 45.3 |
| 512 | 41.2 | 42.0 |

At 496 one row is slower there (1.5 %). Make mesh's ranges on that recording are 304 (the ordinary matcher) and 512
(the near search's), where one row is not slower. In the tracking pass the difference (about 0.5 ms a frame) is lost
in the run-to-run spread on that machine; the mesh, the camera path and the laser points are the same with and
without the change on two recordings. Its tests with the Rust module loaded: 246 passed, 2 skipped.

Other groupings, at 304 disparities: `lines_v` 8 the same as 13, 4 and 2 slower; `lines_h` 4 a little slower than 1,
8 much slower, 13 does not build; `dpt` 8 slower by a third in every form.

## Ruled out: a narrower range for the whole frame

The time falls nearly in step with the range (matcher alone, 1280x800):

| Near limit | Disparities | ms | Of this scan's depth nearer than the limit |
|---|---|---|---|
| 150 mm | 304 | 109 | 0 % |
| 175 mm | 240 | 83 | 11 % |
| 200 mm | 192 | 73 | 21 % |
| 250 mm | 128 | 59 | 37 % |

But a window that follows the part frame by frame gains nothing on this scan: in 120 frames spread over it, the valid
depth of a single frame covers the whole range in more than nine frames of ten (a window with 16 px of margin needs 336
disparities at the median; 6 % of the frames fit in 256, 3 % in 192). The view holds the part, the table and what is
behind it at once. So a per-frame window is not worth building.

## What is left, and what each costs

1. **A range per pixel, from a coarse pass** (quarter or half size first, then full size searched only near the coarse
   disparity). This is where the large gain is: the full-size search would shrink from 304 to a few tens of
   disparities. It is another matcher, not a setting: the depth changes, and a coarse pass does not see sub-mm parts, so
   a thin part can get the range of what is behind it and vanish. It needs a guard (full range where the coarse pass
   is unsure or the picture has fine detail) and the thin-part tests and the scorecard on the kept recordings before it
   is believed. Weeks, not days.
2. **Half size for the tracking pass, full size for the pass that makes the mesh.** Half size takes about 20 ms. Make
   mesh spends 71 % of its time in the tracking pass, whose depth is used to find the poses. Whether poses from half
   size are as good is what the scorecard would have to show; the mesh's own depth stays full size.
3. **A separate graphics card.** An RTX laptop ran the same kernels in 18 ms at 208 disparities.

None of these is started.
