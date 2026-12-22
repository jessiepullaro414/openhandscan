"""Sparse reconstruction TSDF that says how sure it is of every voxel (M3 phase 3, item 2).

:class:`ConfidenceTsdf` is the reconstruction model of :class:`ohs.app.pipeline.FramePipeline`: the
fused surface that becomes the mesh. It averages the depth exactly as Open3D's
``VoxelBlockGrid.integrate`` does (every observation weighs the same; with all sigmas the same it
gives Open3D's mesh, vertex for vertex), and alongside the average every voxel keeps what it takes
to say how sure it is ("honest averaging", ``docs/RESEARCH_PLAN.md`` 7.10). The per-pixel
uncertainty comes from the matcher (:meth:`ohs.vision.depth.DepthEstimator.compute_with_sigma`).

Weighting the average itself by ``1 / sigma^2`` (the research plan's 4.5.1) made the mesh worse on
the simulator (median +15-25 %, more spurious surface): the weights span many orders of magnitude,
so a few "confident" frames outvote many frames that agree, and the camera-fixed dot errors that
plain averaging cancels across frames come back (``VALIDATION.md``, "Depth confidence").

**Layout.** Bricks of 8^3 voxels (8 mm at 1 mm voxels) in a pool that grows by half (``POOL_GROWTH``), indexed on
the CPU (sorted brick keys -> pool slot). The pool grows one channel at a time, each channel's old storage released
as soon as it is copied, so the old and the new pool are never held whole at once. A growth that cannot get its
memory leaves the pool as it was, and the surface that needed the room is refused as a full pool refuses it, with
``no_memory`` in :meth:`ConfidenceTsdf.capacity_status` (ENGINE_PLAN SR8). A frame allocates the bricks its depth band ``[d - trunc,
d + trunc]`` reaches, sampled about every 2.5 mm across the image (every 4th pixel at 1280 px width)
and at three depths (the spacing grows with the voxel size, so the samples per brick stay the same).
**Bricks on disk** (2026-12-22; ``spill_dir``, given by Make mesh's passes, never by the live scan). A model larger
than the pool's share moves its coldest bricks to a table in the computer's memory (``resident_bricks``); when that
memory cannot take more (:meth:`ConfidenceTsdf._host_reserve`: the free memory asked, or an allocation failed) and the
model has a folder, the rest go to a file there (``.mesh_bricks.<process id>.<n>.bin``) and come back from it when the
scan reaches them again, byte for byte as they went: the model and its mesh are the ones made with room for all, and a
scan's size is bounded by the disk. The file is made at the first such move (a scan that fits makes none), grows by
segments of ``DISK_SEG_ROWS`` bricks after the disk was asked for the growth and a margin more
(:func:`disk_margin_bytes`: at least 8 GB, or half the physical memory), reuses freed rows, keeps its size, is read
and written a piece at a time (a move's piece, a meshing piece of ``MESH_PIECE_BRICKS``), and is removed with the model
(:meth:`ConfidenceTsdf.close`, a reset, or a model dropped); one a stopped process left is swept
(:func:`sweep_brick_files`). Only when the disk is short too (or the drive cannot be reached, or a write fails) is the
move refused, as a move without memory always was (``no_memory``, every refused brick counted), with both figures in
the log. Bricks coming back from the file are read before the model changes (:meth:`ConfidenceTsdf._disk_prefetch`):
a read that fails is raised with the model as it was. :meth:`ConfidenceTsdf.download` reads the whole model, the file
included, into memory: for small models only (the fine walls' own model; never the main model of a long scan).
**The block search** (``block_search``, OFF by default, ``ConfidenceTsdf(block_search=True)`` turns it on;
ENGINE_PLAN SR1; off because a feature narrower than a voxel is then fused as free space in more frames and can be
lost, until a voxel reads more than one pixel): each sample stands for a block of
step x step pixels; when the sample has no depth, or the block's valid depths span more than ``BLOCK_SPAN``
times the truncation, the block's nearest and farthest valid pixel are searched as well (the first in the
block's row-major order on a tie), so a feature narrower than the step (a strip, a slot, an edge) and a block
whose sample has no depth still get their bricks; about 1.5-2 % more bricks. A block within the span (one
truncation) lies in its sample's depth band and keeps the sample alone. Off: the samples alone, as before.
With a GPU this search runs there: a hash set of the frame's bricks, of which only the list comes
back (keys of 10 bits per axis, within 512 bricks of the first camera; beyond that, the CPU search).

**The footprint read** (``footprint``, OFF by default, ``ConfidenceTsdf(footprint=True)`` turns it on; ENGINE_PLAN
SR1b). A voxel reads the depth of the one pixel its centre projects to, so a feature narrower than a voxel is fused
as free space in every frame where that pixel lands on what lies behind it. With the footprint read, a voxel whose
centre pixel has no depth, or carves it (depth beyond the voxel's band, and the gap guard keeps the pixel), reads
instead a pixel of its footprint: the pixels whose centre lies within half a voxel of the projection (``voxel fx /
z / 2`` px, about 3 x 3 at 1 mm and 250 mm), at most ``FOOTPRINT_PX`` (2) from the centre pixel. Of those with depth
that the gap guard keeps and whose band holds the voxel, it takes the nearest (the first in row-major order on a
tie), but only one with a carving pixel on either side along its row or its column, within the footprint and one
pixel round it, and one of whose four neighbours has depth in the band too: a proud feature narrower than the
footprint (a strip, a wall seen edge-on), not a lone pixel (an outlier in front of a surface was read as a feature
and made false surface: 2192 vertices in a test scene at 150 mm). An edge or a slot has
carving pixels on one side only and is read as before, so neither grows; reading any footprint pixel whose band
holds the voxel grew free edges by 0.4 mm and closed slots by a voxel, and the nearest one of the footprint moved a
plane at 45 degrees by 0.2 mm. Everything is then read from the chosen pixel: depth, sigma, the factor next to
missing depth, the gap guard, the four neighbours of the normal and the pixel of the look. A centre pixel the gap
guard drops is read as before (no observation). Off: the centre pixel alone, bit for bit as before.
Voxel ``(x, y, z)`` of brick ``b`` sits at world position ``(8 b + (x, y, z)) *
voxel_mm``, Open3D's convention for block resolution 8. Per voxel, 40 bytes:

- ``tsdf``: the mean of the truncated projective SDF ``min(d - z, trunc)`` (mm, camera z);
- ``wsum``: the sum of the averaging weights (1 per observation; 0.001 for one that lies deep
  behind its surface, "The band behind the surface" below), and ``m2``: the sum of squared
  deviations from the mean (Welford): the scatter actually observed, along the camera z;
- ``xc`` and ``mxc``: the same mean and scatter of the distance along the surface *normal* (the SDF
  times the cosine of the ray with the depth map's own normal);
- ``snh2``: the sum of the observations' variances ``min(sigma, trunc)^2``, with the matcher's
  factor for pixels next to missing depth taken out of the sigma again (below);
- ``hnear``: the number of observations next to a pixel without depth;
- ``nobs``: the number of observations, and ``nlook``: the number of *independent looks*;
- ``luv``: the pixel of the last counted look.

**Independent looks.** The dots are fixed to the scanner, so a surface point keeps seeing the same
dots until its image position has moved by about a dot spacing, and frames that see the same dots
make nearly the same error (``VALIDATION.md``: a correlation of 0.4 between frames 0.1 s apart). A
look counts when the voxel's pixel is at least ``look_px`` from the last counted one: the dot
spacing, 10 px at 1280 px width.

**A voxel's standard deviation** (mm, along the surface normal; :func:`voxel_sigma`) has a noise
part and bias parts::

    sigma^2 = C_NOISE^2 (mxc / wsum) / nlook
            + (A_GAP hnear / nobs)^2
            + A_SCATTER^2 max(m2 / wsum - snh2 nobs / wsum^2, 0)

The noise part is the scatter observed along the normal, divided by the independent looks, never by
the correlated frames. The bias parts do not average out: the share of observations within 6 px (at
1280 px width) of a pixel without depth, where the matcher's windows carry a surface into a gap or
over an edge; and the scatter beyond what the pixels' own sigmas predict, the mark of two surfaces
fused into one voxel. For that prediction the matcher's sigma is used without its factor for pixels
next to missing depth (``hole_factor``; up to 121 times, made to cover a tail, not a variance).
Marching cubes interpolates the voxels' sigma to every vertex, and :meth:`ConfidenceTsdf.extract_mesh`
adds what only the mesh shows (:func:`mesh_sigma_terms`): curvature and nearness to the open border.

The five constants were fitted on simulated scans against the true error (``VALIDATION.md``, "The
vertex sigma"; 1280 px, 1 mm voxels, the GPU matcher). There 2 sigma covers 96-99 % of the vertices
on flat surface and about 90 % at edges, with a sigma a quarter of the earlier rule's on flat
surface. The bias constants that are lengths grow with the voxel size (:func:`bias_scale`): at 640 px
with 2 mm voxels the errors next to gaps, edges and borders are about twice as large, and without
that factor 2 sigma covered 91 % there instead of 98 %. That rule, ``max(mean of the pixels' capped variances, m2 / wsum) / nlook``, was 4 to 5.5
times too large there (the mean is ruled by the few observations next to gaps) and too small at
edges, where the error is a bias.

**The distance to missing depth** is the Euclidean distance (px) to the nearest pixel without depth
in the fused range, searched up to 3 radii of the matcher's factor (15 px), as the GPU matcher
measures it: two kernels (along the rows, then across them), or OpenCV's exact transform in numpy.

**The gap guard** (on by default). Where nothing can be matched behind an edge (a hole whose background is dark,
unlit or seen by one camera only), the matcher's windows carry the near surface a few pixels into
the gap, on every side, and fused from all round these fills close the hole: a 25 mm hole fused to
an opening of 12-14 mm (``VALIDATION.md``, "Holes filled in"). So depth within ``gap_guard_px`` (8 px
at 1280 px width) of a *patch* without depth is not fused (:func:`gap_guard_mask`). A pixel without
depth belongs to a patch when at least 13 of the 5x5 around it have none either, so the single gaps
between dots do not count. The guard works on the fused depth only: the tracker keeps every pixel
(dropping them there moved the trajectory), and the bricks are searched on the whole depth. Its
price is a thinner rim next to gaps: less of a steep side wall, and convex features 0.2-0.5 mm
smaller in diameter; with tracking, a small part with many edges lost 1-7 points of its coverage
and its worst errors grew by 0.1-0.2 mm (``VALIDATION.md``, "The gap guard in the engine": the
holes were judged worth it; ``gap_guard_px=0`` turns it off). For the sigma's count of observations "next to a pixel without depth"
(``hnear``), what the guard drops counts as without depth: the count is about the depth that is
fused. (The matcher's factor is taken out with the distance on the depth as the matcher made it.)

**The guard by the matcher's own doubt** (``sigma_guard_mm``, ``sigma_guard_px``; off by default,
ENGINE_PLAN X1). The matcher's fill has a sigma of its own: in a hole over a dark background its
median ``sigma_z`` is 34 mm, while real surface 1-4 mm outside the edge has about 0.5 mm. So with
``sigma_guard_mm`` set, depth within ``sigma_guard_px`` (16 px at 1280 px width unless given) of a
patch without depth is also dropped when its sigma is above ``sigma_guard_mm``; nearer than
``gap_guard_px`` everything goes as before, and beyond the reach nothing does, whatever its sigma
(``gap_guard_px=0`` with the sigma guard on: the sigma guard instead of the distance one). A sigma
that is not a number is no doubt. ``sigma_guard_angle=False`` first takes the matcher's factor for
a steep view out of the sigma (:func:`sigma_without_incidence`, with the cosine of the depth map's
own normal as the integration uses it), so that a steep side wall next to a gap is not taken for
fill. It needs the sigma: a frame fused without one gets the distance guard alone. What it drops
counts as without depth for the sigma's count, as the distance guard's does.

**The band behind the surface** (``back_mm``; off by default here, the pipeline turns it on:
:mod:`ohs.app.pipeline`, "Thin walls"). A TSDF marks the space behind every surface it sees as
inside, as far as the truncation. Through a wall thinner than that, and past a convex edge, the
mark reaches the open air on the far side, where the views from that side say "outside". The two
average, and the wall swells: a 2 mm wall read 2.6 mm on exact depth and 3.4 mm in a tracked scan.
With ``back_mm`` an observation counts in full only down to that far behind its surface, measured
at right angles to it (the distance along the view times the cosine of the ray with the depth
map's normal), and with ``BACK_WEIGHT`` beyond, down to the truncation as before. Where a voxel is
also seen near a surface, those views decide; a voxel that only ever lies deep behind surfaces
keeps its "inside" (dropping such observations left marching-cubes cells without all their
corners: pinholes). The band in front of a surface is unchanged, and so is a surface seen from one
side. What was tried and dropped: a cut along the view (it shrinks faces that lie between voxel
planes and sinks flat surfaces), fading weights (worse than a stop), and cuts under 2 voxels (the
surface sinks where the frames disagree, as in marker mode). ``nobs`` (the meshing weight) and the
sigma's counts take every observation as before; 2 sigma covered the true error as before with it
(``VALIDATION.md``, "A band that is short only behind the surface").

**Seen from opposite sides** (``opposite_mm``; off by default here, the pipeline turns it on with
the band above: :mod:`ohs.app.pipeline`, "Thin walls"). The cut above cannot
go below 2 voxels everywhere: where the frames disagree, a short cut drops the observations a
little behind the surface while those in front all count, and the surface sinks. But a voxel in
the open air next to a thin wall can be told from a voxel at a noisy surface: some of its
observations saw it *in front of* their surface (free space, seen from its own side), others saw
it *deeper than* ``opposite_mm`` behind one, and the two groups saw surfaces that face opposite
ways. With ``opposite_mm`` every voxel keeps a second mean with the cut at that depth (``t2``,
``w2``), the number of observations that saw it in front (``npos``) and the sum ``D`` of the
observed surfaces' unit normals (the depth map's own, as for the cosine; world frame, pointing
away from the camera; the view direction where the depth map gives none), + for the observations
in front and - for those deeper than the cut (``dx``, ``dy``, ``dz``): 24 bytes more. Two faces
of a wall add up in ``D``, one surface's observations cancel however it was looked at, so
``(|D| - |npos - ndeep|) / 2`` counts the pairs of opposite observations (at most
``min(npos, ndeep)``). When the mesh is made, a voxel's value goes from the first mean to the
second as ``f``, the pairs' share of the voxel's observations (plus ``OPPOSITE_PRIOR``, so that a
voxel seen a few times is not judged), goes from ``OPPOSITE_FROM`` to ``OPPOSITE_FULL``.
Everywhere else the mesh is the one without the rule, value for value. The sigma channels are
untouched. On the simulated sheet at true poses a 2 mm flange read 2.10-2.18 instead of
2.72-2.85 mm and a 1 mm rib 1.24-1.28 instead of 1.96-2.04 mm, with the same pinholes, bracket,
bosses and car-panel hole; the price is 24 bytes per voxel and about 3 ms per integration
(``VALIDATION.md``, "Thin walls seen from opposite sides"). What was tried and dropped: the
shares without the normals (bosses and holes shrank, a table sank where frames disagree) and
view directions instead of the normals (two views of a plane from opposite azimuths look like
the two sides of a wall).

**Backends.** ``"gpu"``: OpenCL on :func:`ohs.compute.get_device` (one work-item per voxel of the
frame's bricks, so no voxel is written twice). ``"cpu"``: the same arithmetic in numpy, which is
also the tests' reference. ``"auto"`` picks the GPU when there is one.

**Meshing** copies the bricks into a CPU Open3D ``VoxelBlockGrid`` (block resolution 8), in pieces of
``MESH_PIECE_BRICKS`` bricks (all it computes is per voxel, so the pieces change nothing; the host never holds the
whole model at once). A model larger than ``MESH_WHOLE_MAX_BRICKS``, or whose grid does not fit in the free
memory, is meshed **in parts** (2026-12-21; a 347,000-brick model ended in a crash inside Open3D): boxes of bricks
(halved at the median along the longest side) with a border of one brick, each its own grid; of each box's mesh the
triangles whose centre lies in the box are kept (a triangle and every vertex and normal it needs depend on voxels
at most two away, all in the box and its border, so they are the whole grid's, bit for bit), and the boxes' meshes
are joined by the vertices' bits (position, normal, colour; where two vertices of one mesh share those, a vertex at
a grid point that Open3D makes once for each edge ending there, by a hash of the triangles around it): after
:func:`ohs.mesh.order.order_mesh` the mesh is the whole grid's byte for byte, except coincident vertices of
zero-area triangles near a box side (a voxel exactly 0 among voxels of one sign: its vertices share their bits and
their star), which are joined into one; no surface changes. Its
``weight`` is ``nobs``, so ``weight_threshold`` keeps meaning "fused more than so many times", and
its ``color`` carries ``(sigma, nlook, wsum)``, which marching cubes interpolates like a colour
(Open3D scales colours by 1/255 on the way out; undone here).

**Speed** (1280x800): about 10 ms per frame on the Radeon 680M (the brick search 1 ms of it, 8 ms
on the CPU; Open3D's CPU integration: 15-18 ms), at 640x400 with 2 mm voxels about 4 ms. The kernels
apply :func:`pixel_weights`' rules themselves, on the raw depth and sigma. The numpy twin needs about
0.5 s per frame, so without a GPU the pipeline keeps Open3D (no confidence) unless asked for this model.
The mesh's own sigma terms take about a second per million triangles, once, when the mesh is made.

**Short launches** (ENGINE_PLAN X5; ``ohs.compute.launches`` records their times). Windows resets a display
driver whose command runs over 2 s, and on a mini PC the same card draws the desktop. A frame's fusion is one
launch, left running, as long as its bricks are fewer than the pace measured does in ``INTEGRATE_TARGET_S``
(``INTEGRATE_FIRST_BRICKS`` before a pace is known, never more than ``INTEGRATE_MAX_BRICKS``); a frame with more
goes in batches of bricks, each waited for. Every ``INTEGRATE_PACE_EVERY``-th frame (the first too) is waited for
and timed: the pace. Every voxel is one work-item written once per frame, so batches give the same model bit for
bit. The pool's fills and copies when it grows, and the download, go in pieces of at most ``CHUNK_BYTES``, with a
wait between. **The self-check** (:meth:`ConfidenceTsdf.self_check`, before every download): the last fusion
launch must have ended without an error, and a small buffer filled with a pattern when the model was made must
still hold it; otherwise :class:`~ohs.compute.launches.GpuResetError` (a driver reset part way), so that the job
fails instead of writing a wrong mesh.

The interface mirrors :class:`ohs.track.markerless.MarkerlessTracker`'s model side (``integrate``,
``extract_mesh``, ``extract_points``, ``n_integrated``, ``reset``, ``close``), so the pipeline can use
either. Not thread-safe.
"""
from __future__ import annotations

import itertools
import logging
import os
import shutil
import time
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ohs.compute import launches
from ohs.compute.launches import GpuResetError
from ohs.hostmem import available_bytes

__all__ = ["ConfidenceTsdf", "BRICK", "RECON_BACKENDS", "voxel_sigma", "mesh_sigma_terms", "bias_scale", "pixel_weights",
           "gap_guard_mask", "sigma_without_incidence", "GUARD_PX_1280", "SIGMA_GUARD_PX_1280", "GUARD_SEED", "BACK_VOXELS", "BACK_WEIGHT", "OPPOSITE_VOXELS",
           "C_NOISE", "A_GAP", "A_SCATTER", "A_CURV", "A_BORDER", "GAP_NEAR_PX_1280", "BORDER_MM"]

log = logging.getLogger(__name__)

BRICK = 8
NVOX = BRICK ** 3
RECON_BACKENDS = ("auto", "gpu", "cpu")
LOOK_PX_1280 = 10.0  # dot spacing (px) at 1280 px width: one independent look per move of this much
_OFF = 1 << 20  # brick key offset: +-1M bricks per axis
_FLOAT_CHANNELS = ("tsdf", "wsum", "m2", "nobs", "nlook", "xc", "mxc", "hnear", "snh2")
# The sigma model's constants (module docstring; fitted on simulated scans, VALIDATION.md "The vertex sigma")
C_NOISE = 0.5583  # share of (normal scatter / looks) that is the noise of the mean
A_GAP = 0.9177  # mm at a voxel all of whose observations were next to a pixel without depth
A_SCATTER = 2.970  # times the scatter (mm) beyond what the pixels' sigmas predict
A_CURV = 1.0579  # mm times sqrt(1 - n . mean normal of the 2-ring), its largest value in the 2-ring
A_BORDER = 0.5325  # mm on the mesh's open border, falling off as exp(-distance / BORDER_MM)
GAP_NEAR_PX_1280 = 6.0  # "next to a pixel without depth": within this many px, at 1280 px width
BORDER_MM = 1.5
# The gap guard (module docstring)
GUARD_PX_1280 = 8.0  # depth within this many px of a patch without depth is not fused, at 1280 px width
GUARD_SEED = 13  # a pixel without depth is part of a patch when this many of the 5x5 around it have none
SIGMA_GUARD_PX_1280 = 16.0  # the guard by the matcher's doubt: its reach when not given, at 1280 px width (X1)
# The band behind the surface (module docstring)
BACK_VOXELS = 2.0  # the cut the pipeline asks for, in voxels: full weight down to this far behind a surface
BACK_WEIGHT = 1e-3  # the weight of an observation that lies deeper behind its surface than the cut
_BACK_OFF = 3.0e38  # the kernel's cut when the rule is off: nothing lies that deep
# Seen from opposite sides (module docstring; off unless ``opposite_mm`` is given)
OPPOSITE_VOXELS = 1.0  # the second mean's cut behind a surface, in voxels
OPPOSITE_FROM, OPPOSITE_FULL = 0.05, 0.15  # the share of opposite pairs from which the second mean counts / counts alone
OPPOSITE_PRIOR = 16.0  # observations added to a voxel's count for the shares: a voxel seen a few times is not judged
_OPP_CHANNELS = ("w2", "t2", "npos", "dx", "dy", "dz")
# Short launches (module docstring): a frame's fusion is one launch unless it has more bricks than the pace measured
# does in INTEGRATE_TARGET_S (INTEGRATE_FIRST_BRICKS before any pace is known), never more than INTEGRATE_MAX_BRICKS;
# every INTEGRATE_PACE_EVERY-th frame (the first one too) is waited for and timed. The pool's fills and copies and the
# download go in pieces of at most CHUNK_BYTES. Measured on the Radeon 680M at 1 mm (2026-11-22): 1.6 to 4e8 voxels a
# second, a frame of the bracket at most 7523 bricks (25 ms); so the cap, 16.8 million voxels, is about 0.1 s there.
INTEGRATE_TARGET_S = 0.1
INTEGRATE_FIRST_BRICKS = 16384
INTEGRATE_MAX_BRICKS = 32768
INTEGRATE_PACE_EVERY = 64
CHUNK_BYTES = 64 << 20
# The pool (module docstring, "Layout"; ENGINE_PLAN SR8): it grows by this share of itself until the bricks fit (by half:
# 77,598 bricks get 104,976, not 131,072 as by doubling), and meshing takes the bricks in pieces of this many
POOL_GROWTH = 0.5
SPILL_SHARE = 0.125  # a pool at its card share moves at least this share of it to the computer's memory at once (X4r-14)
# a move works in pieces of this many bricks (one launch of recon_copy_slots each, 8.4 M words: milliseconds), through a
# stage of one channel of a piece (32 MiB, made at the first move, outside the card's share); the computer keeps this
# much free beyond what the bricks in its memory need
MOVE_PIECE_BRICKS = 16384
HOST_MARGIN_BYTES = 2 << 30
MESH_PIECE_BRICKS = 4096
# Meshing in parts (module docstring, "Meshing"): what Open3D's grid and its marching cubes take a brick (measured
# 2026-12-21 at 1 mm on 19,002 bricks: the grid 10.5 KB, the marching cubes' own arrays 10.5 KB more at their peak),
# and what meshing takes beyond that (the pieces of MESH_PIECE_BRICKS worked out at a time, ~250 MB, and room). A model
# whose grid does not fit in the free memory is meshed in parts of at most half of what is free (the other half for
# the mesh they add up to), none smaller than MESH_MIN_PART_BRICKS: without even that, MemoryError
MESH_BYTES_PER_BRICK = 22 * 1024
MESH_SPARE_BYTES = 1 << 30
MESH_MIN_PART_BRICKS = 512
# ... and above this many bricks always in parts, whatever is free: the whole-model grid has been seen to work up to the
# 8 GB laptop's card share (131,056 bricks) and to end in a crash inside Open3D at ~347,000 (2026-12-21, cause not
# proven: memory, or a limit of Open3D's at that size); no part has more than MESH_MAX_PART_BRICKS
MESH_WHOLE_MAX_BRICKS = 131056
MESH_MAX_PART_BRICKS = 65536
# the table of the bricks in the computer's memory grows by half of itself, but by at most this many rows at once (1 GB
# at 16 channels): its growth's headroom is checked against the free memory with each move (_host_reserve)
HOST_GROW_ROWS = 2 * 16384
# Waiting bricks on disk (module docstring, "Bricks on disk"; 2026-12-22): a model given a folder (``spill_dir``) sends
# the bricks the computer's memory cannot take to a file there. Rows of the table from DISK_ROW0 on are the file's rows
# (row - DISK_ROW0). The file grows by segments of DISK_SEG_ROWS rows (one move's worth), laid out channel after channel
# within a segment so that a channel of consecutive rows is one read or write; it is read and written in runs of
# consecutive rows. Before it grows the disk must have the growth and the margin (disk_margin_bytes) free
# (disk_free_bytes). The margin: the larger of DISK_MARGIN_MIN_BYTES and DISK_MARGIN_MEMORY_SHARE of the physical memory,
# since the file is written exactly when the memory is exhausted, usually on the system drive, where Windows then grows
# its page file (by up to the memory's size, and a share of it is the likely growth) and a recording may be writing
DISK_ROW0 = 1 << 40
DISK_SEG_ROWS = MOVE_PIECE_BRICKS
DISK_MARGIN_MIN_BYTES = 8 << 30
DISK_MARGIN_MEMORY_SHARE = 0.5
BRICK_FILE_PREFIX = ".mesh_bricks."  # <folder>/.mesh_bricks.<process id>.<number>.bin (sweep_brick_files)
BRICK_FILE_SUFFIX = ".bin"
# mesh_sigma_terms works out the 2-ring of this many vertices at a time on a larger mesh (the same values; measured
# 2026-12-21: the whole 2-ring at once took ~1.4 KB a vertex at its peak, 15 GB for a mesh of 347,000 bricks)
SIGMA_ROWS = 1 << 18
# in parts, what the parts' meshes and the joined mesh with the join's temporaries hold at once, a brick of the whole
# model (measured 2026-12-21: parts 2.1 KB, joined 2.7 KB, the join's peak below the value here; see _mesh_plan)
MESH_JOIN_BYTES_PER_BRICK = 8 * 1024
_CANARY = 0x5AC3E197  # the self-check's pattern (module docstring, "Short launches")
_CANARY_WORDS = 4096
# The block search (module docstring): the default of the constructor's ``block_search`` (internal: no setting).
# Off (ENGINE_PLAN SR1): it gains features of a voxel or more that fall between the sampled pixels, but today a
# feature narrower than a voxel is then fused as free space in more frames and can be lost. On: block_search=True.
BLOCK_SEARCH = False
# ... and the span of a block's valid depths (times the truncation) above which it reads the block's nearest and
# farthest pixel: within one truncation every pixel's depth lies in its sample's band [d - trunc, d + trunc], so
# the sample alone stands for the block, as before (a negative value: every block)
BLOCK_SPAN = 1.0
# The footprint read (module docstring): the default of the constructor's ``footprint`` (internal: no setting).
# Off (ENGINE_PLAN SR1b): every voxel reads the one pixel its centre projects to, as before. On: footprint=True.
FOOTPRINT = False
# ... and the most pixels the footprint reaches from the centre pixel, along each axis (5 x 5 at most)
FOOTPRINT_PX = 2

_SRC = r"""
// OpenCL C 1.2. Sparse confidence TSDF of ohs/track/recon_tsdf.py (see its docstring).
// Brick slot s holds voxels s * 512 + (lz * 64 + ly * 8 + lx), one array per channel.

// The footprint read (module docstring): whether pixel (x, y) carves a voxel at camera z pz: inside the image, and
// without depth or with depth beyond the voxel's band.
int recon_fp_far(__global const float *depth, const int x, const int y, const int w, const int h, const float pz,
                 const float trunc, const float depth_min, const float depth_max)
{
    if (x < 0 || x >= w || y < 0 || y >= h) return 0;
    const float d = depth[y * w + x];
    return !(d >= depth_min && d <= depth_max) || d - pz > trunc;
}

// ... and whether pixel (x, y) has depth in that voxel's band: inside the image, depth in range, within +-trunc of pz.
int recon_fp_band(__global const float *depth, const int x, const int y, const int w, const int h, const float pz,
                  const float trunc, const float depth_min, const float depth_max)
{
    if (x < 0 || x >= w || y < 0 || y >= h) return 0;
    const float d = depth[y * w + x], s = d - pz;
    return d >= depth_min && d <= depth_max && s >= -trunc && s <= trunc;
}

__kernel void recon_integrate(
    __global float *tsdf, __global float *wsum, __global float *m2, __global float *nobs,
    __global float *nlook, __global uint *luv,
    __global float *xc, __global float *mxc, __global float *hnear, __global float *snh2,
    __global const int *slots, __global const int *keys, const int n_active,
    __global const float *depth, __global const float *sigma, const int has_sigma, const int w, const int h,
    __global const float *gap2, __global const float *gapg,
    const float fx, const float fy, const float cx, const float cy, const float sk,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float t0, const float t1, const float t2,
    const float voxel, const float trunc, const float depth_min, const float depth_max, const float look2,
    const float near2, const float hole_amp, const float hole_r2, const float back_cut, const float back_w,
    __global float *ow, __global float *ot, __global float *npos, const float cut2,
    __global float *odx, __global float *ody, __global float *odz, const int fp_px)
{
    const int gid = get_global_id(0);
    const int b = gid >> 9;
    if (b >= n_active) return;
    const int l = gid & 511;
    const float X = (float)(keys[3 * b] * 8 + (l & 7)) * voxel;
    const float Y = (float)(keys[3 * b + 1] * 8 + ((l >> 3) & 7)) * voxel;
    const float Z = (float)(keys[3 * b + 2] * 8 + (l >> 6)) * voxel;
    const float pz = r20 * X + r21 * Y + r22 * Z + t2;
    if (pz <= 1e-3f) return;
    const float px = r00 * X + r01 * Y + r02 * Z + t0;
    const float py = r10 * X + r11 * Y + r12 * Z + t1;
    const float iz = 1.0f / pz;
    const float u = fx * px * iz + sk * py * iz + cx;
    const float v = fy * py * iz + cy;
    if (!(u >= -0.5f && u < (float)w - 0.5f && v >= -0.5f && v < (float)h - 0.5f)) return;
    int ui = min((int)floor(u + 0.5f), w - 1), vi = min((int)floor(v + 0.5f), h - 1);
    int pix = vi * w + ui;
    if (fp_px > 0) {
        const int R = min(fp_px, 4);  // the reach, never more than 4 px: a work-item never runs long
        // the footprint read (module docstring): a voxel whose centre pixel has no depth, or carves it (the gap
        // guard keeps it, and its depth lies beyond the voxel's band), reads instead the nearest pixel of its
        // footprint whose band holds it and that has a carving pixel on either side along its row or its column
        // and a neighbour whose depth lies in the band too (the first in row-major order on a tie); everything
        // below reads that pixel
        const float dc = depth[pix];
        if (!(dc >= depth_min && dc <= depth_max) || (gapg[pix] != 0.0f && dc - pz > trunc)) {
            // the window: the pixels whose centre lies within half a voxel of (u, v), at most R from the centre
            // pixel, the centre pixel always, inside the image
            const float hu = 0.5f * voxel * fx * iz;
            const float hv = 0.5f * voxel * fy * iz;
            const float ulo = u - hu, uhi = u + hu, vlo = v - hv, vhi = v + hv;
            const int lu = max(min(max(ui - R, (int)ceil(ulo)), ui), 0);
            const int hu_ = min(max(min(ui + R, (int)floor(uhi)), ui), w - 1);
            const int lv = max(min(max(vi - R, (int)ceil(vlo)), vi), 0);
            const int hv_ = min(max(min(vi + R, (int)floor(vhi)), vi), h - 1);
            float best = INFINITY;
            int bu = ui, bv = vi;
            for (int cv = lv; cv <= hv_; ++cv) {
                for (int cu = lu; cu <= hu_; ++cu) {
                    const int p = cv * w + cu;
                    const float dp = depth[p];
                    if (!(dp >= depth_min && dp <= depth_max) || gapg[p] == 0.0f) continue;
                    const float s = dp - pz;
                    if (!(s >= -trunc && s <= trunc && dp < best)) continue;
                    // a lone pixel is no feature: one of its four neighbours has depth in the band too
                    if (!(recon_fp_band(depth, cu - 1, cv, w, h, pz, trunc, depth_min, depth_max) ||
                          recon_fp_band(depth, cu + 1, cv, w, h, pz, trunc, depth_min, depth_max) ||
                          recon_fp_band(depth, cu, cv - 1, w, h, pz, trunc, depth_min, depth_max) ||
                          recon_fp_band(depth, cu, cv + 1, w, h, pz, trunc, depth_min, depth_max))) continue;
                    // a carving pixel on either side (fa, fb): along the row, else along the column
                    int fa = 0, fb = 0;
                    for (int x = cu - 1; x >= lu - 1 && !fa; --x)
                        fa = recon_fp_far(depth, x, cv, w, h, pz, trunc, depth_min, depth_max);
                    for (int x = cu + 1; x <= hu_ + 1 && fa && !fb; ++x)
                        fb = recon_fp_far(depth, x, cv, w, h, pz, trunc, depth_min, depth_max);
                    if (!(fa && fb)) {
                        fa = 0;
                        fb = 0;
                        for (int y = cv - 1; y >= lv - 1 && !fa; --y)
                            fa = recon_fp_far(depth, cu, y, w, h, pz, trunc, depth_min, depth_max);
                        for (int y = cv + 1; y <= hv_ + 1 && fa && !fb; ++y)
                            fb = recon_fp_far(depth, cu, y, w, h, pz, trunc, depth_min, depth_max);
                    }
                    if (fa && fb) {
                        best = dp;
                        bu = cu;
                        bv = cv;
                    }
                }
            }
            ui = bu;
            vi = bv;
            pix = vi * w + ui;
        }
    }
    const float d = depth[pix];  // raw: NaN, or outside [depth_min, depth_max], is no depth
    if (!(d >= depth_min && d <= depth_max)) return;
    const float sdf = d - pz;
    if (sdf < -trunc) return;
    // the variance of pixel_weights(): min(sigma, trunc)^2 (trunc^2 / 9 without sigmas),
    // without the matcher's factor for pixels next to missing depth (1 + hole_amp exp(-g2 / hole_r2))
    const float g2 = gap2[pix];  // squared distance (px) to the nearest pixel without depth
    const float gg = gapg[pix];  // the same, with what the gap guard drops counted as without depth
    if (gg == 0.0f) return;  // the gap guard dropped this pixel
    float var = trunc * trunc / 9.0f;
    if (has_sigma) {
        const float sg = sigma[pix];
        const float sc = (isnan(sg) || isinf(sg)) ? trunc : fmin(sg / (1.0f + hole_amp * exp(-g2 / hole_r2)), trunc);
        var = sc * sc;
    }
    // cosine of the ray with the depth map's own normal (as the matcher's sigma_z); 1 next to no depth
    float cs = 1.0f;
    // the depth map's normal in the camera frame, away from the camera; without one: the view direction
    const float il0 = 1.0f / sqrt(px * px + py * py + pz * pz);
    float ncx = px * il0, ncy = py * il0, ncz = pz * il0;
    if (ui > 0 && ui < w - 1 && vi > 0 && vi < h - 1) {
        const float dl = depth[pix - 1], dr = depth[pix + 1], dt = depth[pix - w], db = depth[pix + w];
        if (dl >= depth_min && dl <= depth_max && dr >= depth_min && dr <= depth_max &&
            dt >= depth_min && dt <= depth_max && db >= depth_min && db <= depth_max) {
            const float zu = 0.5f * (dr - dl), zv = 0.5f * (db - dt);
            const float pu = (float)ui - cx, pv = (float)vi - cy;
            const float n3 = pu * zu + pv * zv + d;
            const float gu = zu * fx, gv = zv * fy, ru = pu / fx, rv = pv / fy;
            const float nn = sqrt(gu * gu + gv * gv + n3 * n3);
            const float rr = sqrt(ru * ru + rv * rv + 1.0f);
            cs = clamp(d / fmax(nn * rr, 1e-6f), 0.05f, 1.0f);
            if (nn > 1e-6f) {
                ncx = -gu / nn;
                ncy = -gv / nn;
                ncz = n3 / nn;
            }
        }
    }
    // the weight of pixel_weights(), 1; deeper behind the surface than back_cut, at right angles to it: back_w
    // (module docstring, "The band behind the surface"; the cut is huge when the rule is off)
    const float wt = (sdf * cs < -back_cut) ? back_w : 1.0f;
    const float x = fmin(sdf, trunc);
    const int a = slots[b] * 512 + l;
    const float W0 = wsum[a], m0 = tsdf[a];
    const float W1 = W0 + wt;
    const float m1 = m0 + (wt / W1) * (x - m0);
    m2[a] += wt * (x - m0) * (x - m1);
    snh2[a] += wt * wt * var;
    const float xn = x * cs, q0 = xc[a];
    const float q1 = q0 + (wt / W1) * (xn - q0);
    mxc[a] += wt * (xn - q0) * (xn - q1);
    xc[a] = q1;
    hnear[a] += (gg < near2) ? 1.0f : 0.0f;
    tsdf[a] = m1;
    wsum[a] = W1;
    nobs[a] += 1.0f;
    if (cut2 > 0.0f) {
        // the second mean (module docstring, "Seen from opposite sides"): the same average with the cut at
        // cut2, and the number of observations that saw the voxel in front of their surface
        const float wb = (sdf * cs < -cut2) ? back_w : 1.0f;
        const float V1 = ow[a] + wb;
        ot[a] += (wb / V1) * (x - ot[a]);
        ow[a] = V1;
        npos[a] += (sdf >= 0.0f) ? 1.0f : 0.0f;
        // the observed surface's normal (world), + for an observation in front of its surface, - for one deeper than the cut
        const float sg = (sdf >= 0.0f) ? 1.0f : ((wb < 1.0f) ? -1.0f : 0.0f);
        if (sg != 0.0f) {
            odx[a] += sg * (r00 * ncx + r10 * ncy + r20 * ncz);
            ody[a] += sg * (r01 * ncx + r11 * ncy + r21 * ncz);
            odz[a] += sg * (r02 * ncx + r12 * ncy + r22 * ncz);
        }
    }
    const uint uv = luv[a];
    const float du = (float)ui - (float)(uv & 0xFFFFu), dv = (float)vi - (float)(uv >> 16);
    if (nlook[a] == 0.0f || du * du + dv * dv >= look2) {
        nlook[a] += 1.0f;
        luv[a] = (uint)ui | ((uint)vi << 16);
    }
}

// The distance to missing depth (module docstring), step 1: along the row, up to R px (R + 1: none).
// With use_mark, the pixels the gap guard drops (mark) count as without depth too.
__kernel void recon_gap_row(__global const float *depth, __global float *hx, const int w, const int h, const int R,
                            const float depth_min, const float depth_max,
                            __global const uchar *mark, const int use_mark)
{
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    const int row = y * w;
    float best = (float)(R + 1);
    for (int dx = 0; dx <= R; ++dx) {
        int gap = 0;
        if (x - dx >= 0) {
            const float d = depth[row + x - dx];
            gap = !(d >= depth_min && d <= depth_max) || (use_mark && mark[row + x - dx]);
        }
        if (!gap && x + dx < w) {
            const float d = depth[row + x + dx];
            gap = !(d >= depth_min && d <= depth_max) || (use_mark && mark[row + x + dx]);
        }
        if (gap) {
            best = (float)dx;
            break;
        }
    }
    hx[row + x] = best;
}

// Step 2: the squared Euclidean distance, from the row distances within +-R rows; at most (R + 1)^2.
__kernel void recon_gap_dist(__global const float *hx, __global float *gap2, const int w, const int h, const int R)
{
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    float g2 = (float)((R + 1) * (R + 1));
    for (int dy = -R; dy <= R; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        const float d = hx[yy * w + x];
        g2 = fmin(g2, d * d + (float)(dy * dy));
    }
    gap2[y * w + x] = g2;
}

// The gap guard's mark: the pixels within sqrt(guard2) px of a patch without depth, from the row
// distances to the patches (hs, searched up to R px). It marks pixels without depth too. With use_sigma
// (the guard by the matcher's doubt), also the pixels with depth within sqrt(sguard2) px whose sigma is
// above smm; with no_angle, the matcher's factor for a steep view taken out of the sigma first (the
// cosine as recon_integrate's).
__kernel void recon_guard_mark(__global const float *hs, __global uchar *mark, const int w, const int h, const int R,
                               const float guard2, __global const float *depth, __global const float *sigma,
                               const int use_sigma, const float sguard2, const float smm, const int no_angle,
                               const float fx, const float fy, const float cx, const float cy,
                               const float depth_min, const float depth_max, const float inc_amp, const float inc_cos2)
{
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    float s2 = (float)((R + 1) * (R + 1));
    for (int dy = -R; dy <= R; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        const float d = hs[yy * w + x];
        s2 = fmin(s2, d * d + (float)(dy * dy));
    }
    uchar m = (uchar)(s2 <= guard2);
    if (!m && use_sigma && s2 <= sguard2) {
        const int pix = y * w + x;
        const float d = depth[pix];
        if (d >= depth_min && d <= depth_max) {
            float sg = sigma[pix];
            if (no_angle) {
                float cs = 1.0f;
                if (x > 0 && x < w - 1 && y > 0 && y < h - 1) {
                    const float dl = depth[pix - 1], dr = depth[pix + 1], dt = depth[pix - w], db = depth[pix + w];
                    if (dl >= depth_min && dl <= depth_max && dr >= depth_min && dr <= depth_max &&
                        dt >= depth_min && dt <= depth_max && db >= depth_min && db <= depth_max) {
                        const float zu = 0.5f * (dr - dl), zv = 0.5f * (db - dt);
                        const float pu = (float)x - cx, pv = (float)y - cy;
                        const float n3 = pu * zu + pv * zv + d;
                        const float gu = zu * fx, gv = zv * fy, ru = pu / fx, rv = pv / fy;
                        const float nn = sqrt(gu * gu + gv * gv + n3 * n3);
                        const float rr = sqrt(ru * ru + rv * rv + 1.0f);
                        cs = clamp(d / fmax(nn * rr, 1e-6f), 0.05f, 1.0f);
                    }
                }
                sg = sg / (1.0f + inc_amp * exp(-(cs * cs) / inc_cos2));
            }
            m = (uchar)(sg > smm);  // NaN compares false: no doubt
        }
    }
    mark[y * w + x] = m;
}

// The gap guard's patches: a pixel without depth of which at least nseed of the 5x5 around it (the
// border repeated) have none either.
__kernel void recon_guard_seed(__global const float *depth, __global uchar *seed, const int w, const int h,
                               const float depth_min, const float depth_max, const int nseed)
{
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    const float d0 = depth[y * w + x];
    uchar s = 0;
    if (!(d0 >= depth_min && d0 <= depth_max)) {
        int n = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            const int row = clamp(y + dy, 0, h - 1) * w;
            for (int dx = -2; dx <= 2; ++dx) {
                const float d = depth[row + clamp(x + dx, 0, w - 1)];
                n += !(d >= depth_min && d <= depth_max);
            }
        }
        s = (uchar)(n >= nseed);
    }
    seed[y * w + x] = s;
}

// The distance along the row to the nearest patch pixel, up to R px (R + 1: none).
__kernel void recon_guard_row(__global const uchar *seed, __global float *hs, const int w, const int h, const int R)
{
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    const int row = y * w;
    float best = (float)(R + 1);
    for (int dx = 0; dx <= R; ++dx) {
        if ((x - dx >= 0 && seed[row + x - dx]) || (x + dx < w && seed[row + x + dx])) {
            best = (float)dx;
            break;
        }
    }
    hs[row + x] = best;
}

// The brick search of _frame_bricks: every step-th pixel's ray at d - trunc, d and d + trunc, in bricks
// relative to an origin brick (r and t are T_wc in bricks, t minus the origin). A key packs 10 bits per
// axis (+-512 bricks); keys outside that are counted in count[1] and the host searches on the CPU instead.
// A hash set (open addressing, 0xFFFFFFFF = empty) lets out[] get every brick once. With wide (the block
// search), each work-item also reads its block of step x step pixels (rows j*step.., columns i*step..,
// those inside the image) and, when the sample has no depth or the block's valid depths span more than span,
// adds the rays of the block's nearest and farthest valid pixel (the first in row-major order on a tie; not
// again when it is the sample itself, or the nearest one): at most 9 inserts per work-item, and a loop of
// step x step reads whatever the depth.
void recon_ray_bricks(
    const int u, const int v, const float z,
    const float fx, const float fy, const float cx, const float cy, const float sk,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float t0, const float t1, const float t2, const float trunc,
    __global uint *table, const int shift, __global uint *out, __global int *count)
{
    const float y = ((float)v - cy) / fy;
    const float x = ((float)u - cx - sk * y) / fx;
    const float dx = r00 * x + r01 * y + r02, dy = r10 * x + r11 * y + r12, dz = r20 * x + r21 * y + r22;
    const float px = dx * z + t0, py = dy * z + t1, pz = dz * z + t2;
    const uint mask = (1u << (32 - shift)) - 1u;
    for (int k = -1; k <= 1; ++k) {
        const float off = (float)k * trunc;
        const int bx = (int)floor(px + off * dx) + 512, by = (int)floor(py + off * dy) + 512;
        const int bz = (int)floor(pz + off * dz) + 512;
        if ((uint)bx > 1023u || (uint)by > 1023u || (uint)bz > 1023u) {
            atomic_inc(count + 1);
            continue;
        }
        const uint key = ((uint)bx << 20) | ((uint)by << 10) | (uint)bz;
        uint hh = (key * 2654435761u) >> shift;
        for (;;) {
            uint cur = table[hh];
            if (cur == 0xFFFFFFFFu) {
                cur = atomic_cmpxchg(table + hh, 0xFFFFFFFFu, key);
                if (cur == 0xFFFFFFFFu) {
                    out[atomic_inc(count)] = key;
                    break;
                }
            }
            if (cur == key) break;
            hh = (hh + 1u) & mask;
        }
    }
}

__kernel void recon_bricks(
    __global const float *depth, const int w, const int h, const int step, const int gw, const int gh,
    const int wide,
    const float fx, const float fy, const float cx, const float cy, const float sk,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float t0, const float t1, const float t2,
    const float trunc, const float depth_min, const float depth_max, const float span,
    __global uint *table, const int shift, __global uint *out, __global int *count)
{
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= gw || j >= gh) return;
    const int u = step / 2 + i * step, v = step / 2 + j * step;
    const float z = depth[v * w + u];
    const int cok = z >= depth_min && z <= depth_max;  // NaN compares false
    if (cok)
        recon_ray_bricks(u, v, z, fx, fy, cx, cy, sk, r00, r01, r02, r10, r11, r12, r20, r21, r22, t0, t1, t2,
                         trunc, table, shift, out, count);
    if (!wide || step < 2) return;
    const int u0 = i * step, v0 = j * step;
    int klo = -1, khi = -1;
    float zlo = 0.0f, zhi = 0.0f;
    for (int dy = 0; dy < step; ++dy) {
        const int yy = v0 + dy;
        for (int dx = 0; dx < step; ++dx) {
            const int xx = u0 + dx;
            if (xx >= w || yy >= h) continue;
            const float d = depth[yy * w + xx];
            if (!(d >= depth_min && d <= depth_max)) continue;
            const int k = dy * step + dx;
            if (klo < 0 || d < zlo) { klo = k; zlo = d; }
            if (khi < 0 || d > zhi) { khi = k; zhi = d; }
        }
    }
    if (klo < 0) return;  // no valid depth in the block
    if (cok && !(zhi - zlo > span)) return;  // within the span: the sample stands for the block
    const int c = (step / 2) * step + step / 2;  // the sample's place in its block
    if (klo != c)
        recon_ray_bricks(u0 + klo % step, v0 + klo / step, zlo, fx, fy, cx, cy, sk, r00, r01, r02, r10, r11, r12,
                         r20, r21, r22, t0, t1, t2, trunc, table, shift, out, count);
    if (khi != klo && khi != c)
        recon_ray_bricks(u0 + khi % step, v0 + khi / step, zhi, fx, fy, cx, cy, sk, r00, r01, r02, r10, r11, r12,
                         r20, r21, r22, t0, t1, t2, trunc, table, shift, out, count);
}

/* Copy n bricks (512 words each) from src to dst, every word as it is (X4r-14: a move to the computer's memory gathers
   the bricks into a stage; the compaction moves bricks within a channel, whose two slot sets never overlap). A brick's
   slot is its list's entry, or base + its number with seq. One work-item a word. */
__kernel void recon_copy_slots(__global uint *dst, __global const uint *src, __global const int *dst_slot,
                               __global const int *src_slot, const int dst_seq, const int src_seq, const int dst_base,
                               const int src_base, const int n) {
    const long g = (long)get_global_id(0);
    const long b = g >> 9;
    if (b >= n)
        return;
    const long l = g & 511;
    const long d = dst_seq ? (long)dst_base + b : (long)dst_slot[b];
    const long s = src_seq ? (long)src_base + b : (long)src_slot[b];
    dst[(d << 9) + l] = src[(s << 9) + l];
}
"""
_I, _F = np.int32, np.float32
_COPY_ARGS = [None, None, None, None, _I, _I, _I, _I, _I]
_ARGS = ([None] * 12 + [_I] + [None, None] + [_I, _I, _I] + [None, None] + [_F] * 5 + [_F] * 12 + [_F] * 10
         + [None] * 3 + [_F] + [None] * 3 + [_I])
_GAP_ROW_ARGS = [None, None, _I, _I, _I, _F, _F, None, _I]
_GAP_DIST_ARGS = [None, None, _I, _I, _I]
_GUARD_MARK_ARGS = [None, None, _I, _I, _I, _F, None, None, _I, _F, _F, _I] + [_F] * 8
_GUARD_SEED_ARGS = [None, None, _I, _I, _F, _F, _I]
_GUARD_ROW_ARGS = [None, None, _I, _I, _I]
_BRICK_ARGS = [None, _I, _I, _I, _I, _I, _I] + [_F] * 5 + [_F] * 12 + [_F] * 4 + [None, _I, None, None]
_KEY_BITS, _KEY_HALF = 10, 512  # compact brick keys of the GPU search: 10 bits per axis around the origin


def _encode(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, dtype=np.int64) + _OFF
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def _decode(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=np.int64)
    return np.stack([(e >> 42) & 0x1FFFFF, (e >> 21) & 0x1FFFFF, e & 0x1FFFFF], axis=1) - _OFF


def _chunks(nbytes: int, size: int | None = None) -> list[tuple[int, int, bool]]:
    """``(offset, bytes, last)`` pieces of ``nbytes`` of at most ``size`` (:data:`CHUNK_BYTES`) bytes, each a whole
    number of 4-byte words; one piece when it fits."""
    size = max(4, int(CHUNK_BYTES if size is None else size) // 4 * 4)
    out = [(o, min(size, nbytes - o), o + size >= nbytes) for o in range(0, nbytes, size)]
    return out or [(0, 0, True)]


def copy_slots_numpy(dst: np.ndarray, src: np.ndarray, dst_slots: np.ndarray, src_slots: np.ndarray) -> None:
    """What ``recon_copy_slots`` does, in numpy: the bricks (``NVOX`` words each) at ``src_slots`` of ``src`` to
    ``dst_slots`` of ``dst``, every word as it is (``dst`` and ``src`` may be one array when the slot sets are apart)."""
    d, s = dst.reshape(-1, NVOX), src.reshape(-1, NVOX)
    d[np.asarray(dst_slots, dtype=np.int64)] = s[np.asarray(src_slots, dtype=np.int64)]


def card_share_bricks(mem_mb: float, max_alloc_mb: float, n_channels: int, initial: int) -> int:
    """The pool's share of a graphics card (bricks): each channel's buffer must fit one allocation, and half the
    memory is kept free (the limit before X4r-14, unchanged; a move's stage is made outside it, at the first move)."""
    by_alloc = int(max_alloc_mb * 2 ** 20 // (NVOX * 4))
    by_mem = int(mem_mb * 2 ** 20 * 0.5 // (NVOX * 4 * n_channels))
    return max(int(initial), min(by_alloc, by_mem))


def move_commands(n_out: int, n_moved: int, n_channels: int) -> int:
    """The commands one move queues on the graphics card (X4r-14): per piece of ``MOVE_PIECE_BRICKS`` bricks going to
    the computer's memory its slot list and, per channel, a gather and the stage's read; per piece of the ``n_moved``
    bricks the compaction moves both slot lists and a launch a channel; then the freed slots' fill per channel."""
    po, pm = -(-n_out // MOVE_PIECE_BRICKS), -(-n_moved // MOVE_PIECE_BRICKS)
    reads = sum(len(_chunks(min(MOVE_PIECE_BRICKS, n_out - p * MOVE_PIECE_BRICKS) * NVOX * 4)) for p in range(po))
    return po + n_channels * (po + reads) + pm * (2 + n_channels) + n_channels * len(_chunks(n_out * NVOX * 4))


_OOM_CODES = ("MEM_OBJECT_ALLOCATION_FAILURE", "OUT_OF_RESOURCES", "OUT_OF_HOST_MEMORY")


def _is_out_of_memory(e: BaseException, cl: Any = None) -> bool:
    """Whether ``e`` says storage could not be had: numpy's ``MemoryError``, and with OpenCL (``cl``, the pyopencl
    module) its ``MemoryError`` or any of its errors whose code is an allocation failure (``_OOM_CODES``)."""
    if isinstance(e, MemoryError):
        return True
    if cl is None:
        return False
    err = getattr(cl, "MemoryError", None)
    if err is not None and isinstance(e, err):
        return True
    if not isinstance(e, cl.Error):
        return False
    try:
        code = int(e.code)
    except Exception:  # noqa: BLE001 - an error without a code is not one of these
        return False
    return code in {int(getattr(cl.status_code, n)) for n in _OOM_CODES if hasattr(cl.status_code, n)}


def bias_scale(voxel_mm: float) -> float:
    """Factor on the model's bias constants that are lengths (``A_GAP``, ``A_CURV``, ``A_BORDER``,
    ``BORDER_MM``): the voxel size in mm, and never below the 1 mm they were fitted at."""
    return max(1.0, float(voxel_mm))


def voxel_sigma(wsum: np.ndarray, m2: np.ndarray, nobs: np.ndarray, nlook: np.ndarray, mxc: np.ndarray,
                hnear: np.ndarray, snh2: np.ndarray, voxel_mm: float = 1.0) -> np.ndarray:
    """Standard deviation (mm, along the normal) of each voxel's mean; 0 where unobserved (module
    docstring): ``sqrt(C_NOISE^2 mxc / wsum / max(nlook, 1) + (A_GAP k hnear / nobs)^2 +
    A_SCATTER^2 max(m2 / wsum - snh2 nobs / wsum^2, 0))`` with ``k`` = :func:`bias_scale` of the
    voxel size. The mesh's own terms are :func:`mesh_sigma_terms`."""
    W = np.asarray(wsum, dtype=np.float64)
    out = np.zeros(W.shape, dtype=np.float32)
    ok = W > 0
    Wk = W[ok]
    nb = np.maximum(np.asarray(nobs, np.float64)[ok], 1.0)
    noise = np.maximum(np.asarray(mxc, np.float64)[ok], 0.0) / Wk / np.maximum(np.asarray(nlook, np.float64)[ok], 1.0)
    gap = np.asarray(hnear, np.float64)[ok] / nb
    pred = np.asarray(snh2, np.float64)[ok] / (Wk * Wk) * nb
    excess = np.maximum(np.maximum(np.asarray(m2, np.float64)[ok], 0.0) / Wk - pred, 0.0)
    out[ok] = np.sqrt(C_NOISE ** 2 * noise + (A_GAP * bias_scale(voxel_mm) * gap) ** 2 + A_SCATTER ** 2 * excess)
    return out


def mesh_sigma_terms(V: np.ndarray, F: np.ndarray, N: np.ndarray, voxel_mm: float = 1.0,
                     parts: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Per vertex, the variance (mm^2) of the two bias terms that only the mesh shows, with ``k`` =
    :func:`bias_scale` of the voxel size the mesh was made at:

    - curvature, ``(A_CURV k)^2 c``: ``1 - n . m`` with ``m`` the mean normal over the vertex, its
      neighbours and theirs (the 2-ring), and ``c`` its largest value over the same vertices;
    - the open border, ``(A_BORDER k exp(-d / (BORDER_MM k)))^2`` with ``d`` the distance (mm) to
      the nearest vertex of an edge that only one face uses.

    0 for a vertex no face uses. About a second per million triangles. With ``parts`` the two terms
    apart, ``(curvature, border)``; their sum is the default answer."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    n = len(V)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if n == 0 or len(F) == 0:
        return (np.zeros(n), np.zeros(n)) if parts else np.zeros(n)
    k = bias_scale(voxel_mm)
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    # every edge once, with the number of faces at it
    E = sp.csr_matrix((np.ones(len(a), np.int32), (np.minimum(a, b), np.maximum(a, b))), shape=(n, n))
    E.sum_duplicates()
    A = (E + E.T).astype(np.float32)
    A.data[:] = 1.0
    Nn = np.asarray(N, dtype=np.float64)
    step = max(1, int(SIGMA_ROWS))
    if n <= step:
        A2 = A @ A  # its pattern: paths of two edges = the vertex itself, its neighbours and theirs
        A2.data[:] = 1.0
        Nm = A2 @ Nn
        Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-12)
        curv = 1.0 - np.clip((Nn * Nm).sum(1), -1.0, 1.0)
        ptr = A2.indptr
        has = ptr[1:] > ptr[:-1]
        curv2 = np.zeros(n)
        curv2[has] = np.maximum.reduceat(curv[A2.indices], ptr[:-1][has])
    else:  # the same, SIGMA_ROWS rows of A2 at a time (a row of A @ A is the row of A times A: the same sums)
        Nm = np.empty((n, 3))
        for r0 in range(0, n, step):
            B = A[r0:r0 + step] @ A
            B.data[:] = 1.0
            Nm[r0:r0 + step] = B @ Nn
        Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-12)
        curv = 1.0 - np.clip((Nn * Nm).sum(1), -1.0, 1.0)
        del Nm
        has = np.zeros(n, dtype=bool)
        curv2 = np.zeros(n)
        for r0 in range(0, n, step):
            B = A[r0:r0 + step] @ A
            ptr = B.indptr
            h = ptr[1:] > ptr[:-1]
            has[r0:r0 + step] = h
            part = np.zeros(len(h))
            part[h] = np.maximum.reduceat(curv[B.indices], ptr[:-1][h])
            curv2[r0:r0 + step] = part
    out = (A_CURV * k) ** 2 * np.clip(curv2, 0.0, None)
    if parts:
        curv_part = out.copy()
        border_part = np.zeros(n)
    open_edge = E.data == 1
    if open_edge.any():
        rows = np.repeat(np.arange(n), np.diff(E.indptr))[open_edge]
        bv = np.unique(np.concatenate([rows, E.indices[open_edge]]))
        Vf = np.asarray(V, dtype=np.float64)
        d, _ = cKDTree(Vf[bv]).query(Vf, workers=-1)
        border = A_BORDER * k * np.exp(-d / (BORDER_MM * k))
        border[~has] = 0.0
        out += border * border
        if parts:
            border_part = border * border
    return (curv_part, border_part) if parts else out


def _o3d_memory(fn: Any, what: str, need: int) -> Any:
    """``fn()``, an Open3D call; Open3D's own words for memory it could not have (it raises ``RuntimeError``, "CPU
    malloc failed", which the pipeline would take for an empty model) become :class:`MemoryError` saying what was
    needed and what is free."""
    try:
        return fn()
    except RuntimeError as e:
        s = str(e)
        if not any(w in s for w in ("malloc failed", "Unable to allocate", "bad_alloc", "out of memory")):
            raise
        free = available_bytes()
        raise MemoryError(f"Open3D had no memory for {what} (about {need / 2**30:.1f} GB needed"
                          + ("" if free is None else f", {free / 2**30:.1f} GB free") + ")") from e


def _mesh_boxes(keys: np.ndarray, budget: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The parts of a model of bricks ``keys`` (M,3) for meshing in parts (module docstring, "Meshing"): boxes made by
    halving at the median brick along the longest side until a box's bricks and the border of one brick around it
    are at most ``budget`` (or the box is one brick). Each ``(lo, hi, sel)``: the box ``lo <= key < hi`` (brick
    coordinates, float, +-inf at the outside: the boxes fill space) and ``sel``, the ascending indices of the bricks
    with ``lo - 1 <= key <= hi`` (the box and its border)."""
    keys = np.asarray(keys, dtype=np.int64)
    out = []
    todo = [(np.arange(len(keys)), np.full(3, -np.inf), np.full(3, np.inf), np.arange(len(keys)))]
    while todo:
        own, lo, hi, cand = todo.pop()
        kc = keys[cand]
        sel = cand[np.all((kc >= lo - 1) & (kc <= hi), axis=1)]
        k = keys[own]
        ext = k.max(axis=0) - k.min(axis=0)
        a = int(np.argmax(ext))
        if len(sel) <= budget or ext[a] == 0:
            out.append((lo, hi, sel))
            continue
        cut = max(int(np.median(k[:, a])), int(k[:, a].min()) + 1)
        left = k[:, a] < cut
        hi1, lo2 = hi.copy(), lo.copy()
        hi1[a] = lo2[a] = cut
        todo.append((own[~left], lo2, hi, sel))
        todo.append((own[left], lo, hi1, sel))
    return out


def _part_mesh(V: np.ndarray, F: np.ndarray, N: np.ndarray, C: np.ndarray, lo: np.ndarray, hi: np.ndarray,
               voxel_mm: float) -> tuple | None:
    """One part's own surface (module docstring, "Meshing"): of Open3D's mesh of the part's grid (``V`` / ``N`` /
    ``C`` float32, ``F``), the triangles whose centre is in the box ``lo <= x < hi`` (mm) and the vertices they use:
    ``(V, F, joint, keys, None, N, C)``. ``joint``: the vertices another part may use too (within 1.5 voxels of the
    box's sides, or outside it); ``keys`` (their count, 13) uint32: their identity, the bits of position, normal and
    colour, and where a vertex has those in common with another of this mesh (one at a grid point: Open3D makes one
    for each edge that ends there) a hash of the triangles around it. None when no own triangle."""
    cen = (V[F[:, 0]].astype(np.float64) + V[F[:, 1]] + V[F[:, 2]]) / 3.0
    own = np.all((cen >= lo) & (cen < hi), axis=1)
    del cen
    if not own.any():
        return None
    Fo = F[own]
    used = np.zeros(len(V), dtype=bool)
    used[Fo.ravel()] = True
    m = 1.5 * float(voxel_mm)
    near = ~np.all((V >= lo + m) & (V < hi - m), axis=1)  # may be shared, or a twin of one that may
    nk = np.flatnonzero(near)
    key = np.zeros((len(nk), 13), dtype=np.uint32)
    key[:, 0:3] = V[nk].view(np.uint32)
    key[:, 3:6] = N[nk].view(np.uint32)
    key[:, 6:9] = C[nk].view(np.uint32)
    if len(nk):
        _, inv, cnt = np.unique(np.ascontiguousarray(key[:, :9]).view(np.dtype((np.void, 36))).ravel(),
                                return_inverse=True, return_counts=True)
        twin = np.zeros(len(V), dtype=bool)
        twin[nk[cnt[inv.ravel()] > 1]] = True
        amb = np.flatnonzero(twin & used)
        if len(amb):
            key[np.searchsorted(nk, amb), 9:13] = _star_hashes(V, F, N, C, amb)
    joint = (near & used)[used]
    remap = np.cumsum(used) - 1
    return (V[used], remap[Fo], joint, key[(used & near)[nk]], None, N[used], C[used])


def _star_hashes(V: np.ndarray, F: np.ndarray, N: np.ndarray, C: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(len(verts), 4) uint32: for each of ``verts`` a hash of the triangles of ``F`` around it, each as the bits of
    its three vertices (position, normal, colour) from the one whose bits are smallest, winding kept: the same in
    every part that has the vertex with all its triangles, and different for two vertices at one point."""
    import hashlib

    vb = np.ascontiguousarray(np.hstack([V.view(np.uint32), N.view(np.uint32), C.view(np.uint32)]))
    is_t = np.zeros(len(V), dtype=bool)
    is_t[verts] = True
    tri = np.flatnonzero(is_t[F].any(axis=1))
    T = F[tri]
    # each triangle turned to start at its smallest vertex (by bits; ties by the next ones)
    rk = np.unique(vb.view(np.dtype((np.void, 36))).ravel(), return_inverse=True)[1].ravel()
    R = rk[T]
    best = T.copy()
    bestR = R.copy()
    for s in (1, 2):
        Rs, Ts = np.roll(R, -s, axis=1), np.roll(T, -s, axis=1)
        smaller = (Rs[:, 0] < bestR[:, 0]) | ((Rs[:, 0] == bestR[:, 0]) & (
            (Rs[:, 1] < bestR[:, 1]) | ((Rs[:, 1] == bestR[:, 1]) & (Rs[:, 2] < bestR[:, 2]))))
        best[smaller], bestR[smaller] = Ts[smaller], Rs[smaller]
    pv, pt = [], []
    for j in range(3):
        h = is_t[T[:, j]]
        pv.append(T[h, j])
        pt.append(np.flatnonzero(h))
    pv, pt = np.concatenate(pv), np.concatenate(pt)
    o = np.lexsort((bestR[pt, 2], bestR[pt, 1], bestR[pt, 0], pv))
    pv, pt = pv[o], pt[o]
    starts = np.flatnonzero(np.r_[True, pv[1:] != pv[:-1]])
    ends = np.r_[starts[1:], len(pv)]
    out = np.zeros((len(V), 4), dtype=np.uint32)
    for s, e in zip(starts, ends):
        out[pv[s]] = np.frombuffer(hashlib.blake2b(vb[best[pt[s:e]]].tobytes(), digest_size=16).digest(), np.uint32)
    return out[verts]


def _join_parts(parts: list) -> tuple:
    """The parts' surfaces (:func:`_part_mesh`) as one mesh ``(V float64, F int64, N float64, C float32)``: a vertex
    two parts share (the same identity) once, the first part's."""
    nv = np.array([len(p[0]) for p in parts], dtype=np.int64)
    off = np.r_[0, np.cumsum(nv)[:-1]]
    gid = np.arange(int(nv.sum()), dtype=np.int64)
    jpos = np.concatenate([o + np.flatnonzero(p[2]) for o, p in zip(off, parts)])
    if len(jpos):
        jk = np.ascontiguousarray(np.concatenate([p[3] for p in parts]))
        _, first, inv = np.unique(jk.view(np.dtype((np.void, jk.shape[1] * 4))).ravel(), return_index=True,
                                  return_inverse=True)
        gid[jpos] = jpos[first[inv.ravel()]]
        del jk, first, inv
    keep = gid == np.arange(len(gid))
    new = np.cumsum(keep) - 1
    F = np.concatenate([new[gid[o + p[1]]] for o, p in zip(off, parts)]).astype(np.int64)
    V = np.concatenate([p[0] for p in parts])[keep].astype(np.float64)
    N = np.concatenate([p[5] for p in parts])[keep].astype(np.float64)
    C = np.concatenate([p[6] for p in parts])[keep]
    return V, F, N, C


def _incidence_model() -> tuple[float, float]:
    """``(inc_amp, inc_cos)`` of the matcher's factor for a steep view (the same for both matchers)."""
    from ohs.vision.depth import SIGMA_MODELS

    m = SIGMA_MODELS["gpu"]
    return float(m.inc_amp), float(m.inc_cos)


def sigma_without_incidence(sigma: np.ndarray, cos: np.ndarray) -> np.ndarray:
    """The matcher's ``sigma`` with its factor for a steep view, ``1 + inc_amp exp(-(cos / inc_cos)^2)``
    (``ohs.vision.depth.SigmaModel``), taken out; ``cos`` is the cosine of the ray with the depth map's
    normal (1 where it has none). The guard by the matcher's doubt without the angle term (module
    docstring)."""
    amp, c0 = _incidence_model()
    c = np.asarray(cos, dtype=np.float32)
    f = np.float32(1.0) + np.float32(amp) * np.exp(-(c / np.float32(c0)) ** 2)
    return (np.asarray(sigma, dtype=np.float32) / f).astype(np.float32)


def gap_guard_mask(depth: np.ndarray, radius_px: float, sigma: np.ndarray | None = None,
                   sigma_mm: float | None = None, sigma_px: float = 0.0) -> np.ndarray:
    """The gap guard (module docstring): True for the pixels with depth (``depth`` > 0) that lie within
    ``radius_px`` (Euclidean) of a patch without depth. A pixel without depth is part of a patch when
    at least :data:`GUARD_SEED` of the 5x5 around it (the border repeated) have none. With ``sigma``,
    ``sigma_mm`` > 0 and ``sigma_px`` > 0 (the guard by the matcher's doubt), also those within
    ``sigma_px`` whose ``sigma`` is above ``sigma_mm`` (NaN is not). What the guard kernels compute,
    in numpy."""
    import cv2

    gap = ~(np.asarray(depth, dtype=np.float32) > 0)
    use_sigma = sigma is not None and sigma_mm is not None and sigma_mm > 0 and sigma_px > 0
    if radius_px <= 0 and not use_sigma:
        return np.zeros(gap.shape, dtype=bool)
    n = cv2.boxFilter(gap.astype(np.float32), -1, (5, 5), normalize=False, borderType=cv2.BORDER_REPLICATE)
    seed = gap & (n >= GUARD_SEED - 0.5)
    if not seed.any():
        return np.zeros(gap.shape, dtype=bool)
    d = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d2 = np.rint(d * d)
    drop = d2 <= float(radius_px) ** 2 if radius_px > 0 else np.zeros(gap.shape, dtype=bool)
    if use_sigma:
        s = np.asarray(sigma, dtype=np.float32)
        with np.errstate(invalid="ignore"):
            drop |= (d2 <= float(sigma_px) ** 2) & (s > np.float32(sigma_mm))
    return ~gap & drop


def pixel_weights(depth: np.ndarray, sigma: np.ndarray | None, trunc_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the averaging weight (1 with depth, as Open3D's) and the variance it brings (mm^2),
    both 0 without depth. The variance is ``min(sigma, trunc)^2``, since truncation caps how far one
    observation can move a voxel; without sigmas it is ``trunc^2 / 9`` (somewhere in the band)."""
    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    t = np.float32(trunc_mm)
    w = valid.astype(np.float32)
    if sigma is None:
        return w, np.where(valid, t * t / np.float32(9.0), np.float32(0.0)).astype(np.float32)
    s = np.minimum(np.nan_to_num(np.asarray(sigma, dtype=np.float32), nan=float(t), posinf=float(t)), t)
    return w, np.where(valid, s * s, np.float32(0.0)).astype(np.float32)


# ---------------------------------------------------------------------- waiting bricks on disk (module docstring)
_LIVE_BRICK_FILES: set[str] = set()  # this process's brick files in use (sweep_brick_files spares them)
_brick_file_ids = itertools.count()


def disk_free_bytes(folder: str | os.PathLike) -> int | None:
    """The free space (bytes) of the drive of ``folder``, or None when it cannot be asked."""
    try:
        return int(shutil.disk_usage(folder).free)
    except (OSError, ValueError):
        return None


def physical_memory_bytes() -> int | None:
    """The computer's physical memory (bytes), or None where it cannot be asked."""
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        class _Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                        ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                        ("avail_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                        ("avail_virtual", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]

        s = _Status()
        s.length = ctypes.sizeof(_Status)
        try:
            return int(s.total_phys) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
        except Exception:  # noqa: BLE001
            return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def disk_margin_bytes() -> int:
    """What the brick file leaves free on its disk (module docstring, "Bricks on disk"): the larger of
    ``DISK_MARGIN_MIN_BYTES`` and ``DISK_MARGIN_MEMORY_SHARE`` of the physical memory."""
    mem = physical_memory_bytes()
    return max(int(DISK_MARGIN_MIN_BYTES), int(DISK_MARGIN_MEMORY_SHARE * mem) if mem else 0)


def _drop_brick_file(state: dict) -> None:
    """Close and remove a brick file (also as the finalizer of a model dropped without :meth:`ConfidenceTsdf.close`:
    it holds no reference to its owner). A file that cannot be removed now is left to :func:`sweep_brick_files`."""
    f = state.pop("f", None)
    if f is not None:
        try:
            f.close()
        except OSError:
            pass
    p = state.pop("path", None)
    if p is None:
        return
    _LIVE_BRICK_FILES.discard(str(p))
    for k in range(3):  # Windows: a scanner of the disk may hold a file just closed for a moment
        try:
            os.remove(p)
            return
        except FileNotFoundError:
            return
        except OSError as e:
            if k == 2:
                log.warning("confidence TSDF: the file of the bricks on disk could not be removed (%s); it is removed "
                            "at the next start", e)
            else:
                time.sleep(0.1)


def _process_alive(pid: int) -> bool:
    """Whether a process with this id runs now (the system's own call; as ``ohs.server.processing._pid_alive``, which
    the engine does not import)."""
    pid = int(pid)
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def sweep_brick_files(folder: str | os.PathLike, alive: Callable[[int], bool] | None = None) -> list[Path]:
    """Remove the brick files (``BRICK_FILE_PREFIX``) in ``folder`` that no model uses: those of a process that is no
    longer running (``alive(pid)`` False, default :func:`_process_alive`: one that stopped on the way leaves its file)
    and this process's that no model holds. Spared: this process's files in use and those of another process that is
    alive; a name without a process id is left as it is. Returns what was removed."""
    alive = _process_alive if alive is None else alive
    gone: list[Path] = []
    d = Path(folder)
    if not d.is_dir():
        return gone
    me = os.getpid()
    for p in sorted(d.glob(BRICK_FILE_PREFIX + "*" + BRICK_FILE_SUFFIX)):
        try:
            pid = int(p.name[len(BRICK_FILE_PREFIX):].split(".")[0])
        except ValueError:
            continue
        if (pid == me and str(p) in _LIVE_BRICK_FILES) or (pid != me and alive(pid)):
            continue
        try:
            if p.is_symlink() or not p.is_file():
                continue
            os.remove(p)
        except OSError:
            continue
        gone.append(p)
    if gone:
        log.info("removed left-over files of the mesh model's bricks: %s", ", ".join(p.name for p in gone))
    return gone


def _row_runs(rows: np.ndarray, seg: int) -> list[tuple[int, int]]:
    """``(start, end)`` of the runs of consecutive ``rows`` (ascending) that stay within one segment of ``seg``."""
    if not len(rows):
        return []
    cut = np.flatnonzero((np.diff(rows) != 1) | (rows[1:] // seg != rows[:-1] // seg)) + 1
    b = np.concatenate([[0], cut, [len(rows)]]).tolist()
    return list(zip(b[:-1], b[1:]))


class _BrickFile:
    """The bricks waiting on disk: a file of rows in ``folder``, each row a brick's ``channels`` (4-byte words, written
    and read as bytes: what comes back is what went), with the free rows listed and the rows' keys kept in memory
    (12 bytes a brick). Made with nothing in it; it grows by whole segments (``DISK_SEG_ROWS`` rows, laid out channel
    after channel) after the disk was asked (:meth:`reserve`); freed rows are used again, and the file keeps its size
    until :meth:`close` (or the finalizer) removes it."""

    def __init__(self, folder: str | os.PathLike, channels: tuple[str, ...]) -> None:
        self.folder = Path(folder)
        self.channels = tuple(channels)
        self.ci = {c: i for i, c in enumerate(self.channels)}
        self.cb = NVOX * 4  # one channel of a brick (bytes)
        self.seg = max(1, int(DISK_SEG_ROWS))
        self.cap = 0  # rows the file may hold (the disk was asked for them)
        self.free = np.zeros(0, dtype=np.int64)
        self.keys = np.zeros((0, 3), dtype=np.int32)
        self.live = 0
        self.last_free: int | None = None  # the disk's free bytes when last asked (reserve)
        self._state: dict = {}
        for _ in range(100):
            p = self.folder / f"{BRICK_FILE_PREFIX}{os.getpid()}.{next(_brick_file_ids)}{BRICK_FILE_SUFFIX}"
            try:
                self._state["f"] = open(p, "x+b", buffering=0)  # noqa: SIM115 - held until close
                break
            except FileExistsError:
                continue
        else:
            raise OSError(f"no new file name for the bricks on disk in {self.folder}")
        self.path = p
        self._state["path"] = p
        _LIVE_BRICK_FILES.add(str(p))
        self._fin = weakref.finalize(self, _drop_brick_file, self._state)

    def _size(self) -> int:
        f = self._state.get("f")
        return 0 if f is None else int(os.fstat(f.fileno()).st_size)

    @property
    def nbytes(self) -> int:
        """The file's size (bytes; 0 when it cannot be asked: a drive gone)."""
        try:
            return self._size()
        except OSError:
            return 0

    def _off(self, r: int, i: int) -> int:
        s, w = divmod(int(r), self.seg)
        return ((s * len(self.channels) + i) * self.seg + w) * self.cb

    def reserve(self, m: int, memory: str) -> np.ndarray:
        """``m`` free rows (ascending), growing the file's room by whole segments when there are too few. The disk
        must have the growth (beyond what the file holds) and :func:`disk_margin_bytes` free, else
        :class:`MemoryError` names ``memory`` (why the computer's memory did not take them) and the disk's figures,
        with nothing changed (also when the drive cannot be asked any more)."""
        if len(self.free) < m:
            cap = self.cap + -(-(m - len(self.free)) // self.seg) * self.seg
            margin = int(disk_margin_bytes())
            try:
                size = self._size()
            except OSError as e:
                raise MemoryError(f"{memory}; and the file of the bricks on disk cannot be reached ({e})") from e
            need = max(0, cap * len(self.channels) * self.cb - size) + margin
            free = self.last_free = disk_free_bytes(self.folder)
            if free is not None and free < need:
                raise MemoryError(f"{memory}; and {free / 2 ** 30:.1f} GB is free on the disk of {self.folder}, "
                                  f"{need / 2 ** 30:.1f} GB needed to move them to a file there (of it "
                                  f"{margin / 2 ** 30:.1f} GB kept free for the system)")
            self.free = np.concatenate([self.free, np.arange(self.cap, cap, dtype=np.int64)])
            k = np.zeros((cap, 3), dtype=np.int32)
            k[: self.cap] = self.keys
            self.keys, self.cap = k, cap
        rows = self.free[:m].copy()
        self.free = self.free[m:]
        self.live += len(rows)
        return rows

    def release(self, rows: np.ndarray) -> None:
        """Free ``rows`` (they came back, or a move did not use them) for the next moves. The file keeps its size until
        it is removed (no disk work here: what was written once is used again, never zero-filled again)."""
        self.free = np.sort(np.concatenate([self.free, np.asarray(rows, dtype=np.int64)]))
        self.live -= len(rows)

    def write(self, rows: np.ndarray, c: str, a: np.ndarray) -> None:
        """Channel ``c`` of ``rows`` (distinct) from ``a`` (len(rows), NVOX) of 4-byte words, run by run."""
        rows = np.asarray(rows, dtype=np.int64)
        o = np.argsort(rows, kind="stable")
        rows = rows[o]
        v = np.ascontiguousarray(np.asarray(a)[o]).view(np.uint8).reshape(len(rows), self.cb)
        f, i = self._state["f"], self.ci[c]
        for s, e in _row_runs(rows, self.seg):
            f.seek(self._off(rows[s], i))
            mv = memoryview(v[s:e]).cast("B")
            while len(mv):
                n = f.write(mv)
                if not n:
                    raise OSError(f"nothing could be written to {self.path}")
                mv = mv[n:]

    def read(self, rows: np.ndarray, c: str, dt: Any) -> np.ndarray:
        """Channel ``c`` of ``rows`` (any order), ``(len(rows), NVOX)`` of ``dt``, read run by run."""
        rows = np.asarray(rows, dtype=np.int64)
        o = np.argsort(rows, kind="stable")
        rs = rows[o]
        tmp = np.empty((len(rows), NVOX), dtype=dt)
        v = tmp.view(np.uint8).reshape(len(rows), self.cb)
        f, i = self._state["f"], self.ci[c]
        for s, e in _row_runs(rs, self.seg):
            f.seek(self._off(rs[s], i))
            mv = memoryview(v[s:e]).cast("B")
            while len(mv):
                n = f.readinto(mv)
                if not n:
                    raise OSError(f"the file of the bricks on disk ended early ({self.path})")
                mv = mv[n:]
        if np.array_equal(o, np.arange(len(o))):
            return tmp
        out = np.empty_like(tmp)
        out[o] = tmp
        return out

    def close(self) -> None:
        """Close and remove the file (now, not at the finalizer)."""
        self._fin()


class ConfidenceTsdf:
    """The sparse confidence TSDF; see the module docstring.

    Parameters
    ----------
    K, image_size:
        Intrinsics and ``(width, height)`` of the depth maps.
    voxel_mm, trunc_mm, depth_min_mm, depth_max_mm:
        Grid, truncation and the depth range that is fused.
    backend:
        ``"auto"`` | ``"gpu"`` | ``"cpu"``; ``"gpu"`` without a GPU raises ``RuntimeError``.
    look_px:
        Pixel move that makes a new independent look (default: the dot spacing at this width).
    hole_factor:
        ``(amp, radius px)`` of the factor ``1 + amp exp(-(distance / radius)^2)`` that the matcher
        puts on the sigma of pixels next to missing depth, which is taken out again for the
        prediction of the scatter (default: the GPU matcher's, ``ohs.vision.depth.SIGMA_MODELS``).
    gap_guard_px:
        The gap guard's radius (module docstring); ``None`` (the default): 8 px at 1280 px width,
        scaled with the width; 0: off.
    sigma_guard_mm, sigma_guard_px, sigma_guard_angle:
        The guard by the matcher's own doubt (module docstring): depth within ``sigma_guard_px``
        of a patch without depth whose sigma is above ``sigma_guard_mm`` is not fused either.
        ``sigma_guard_mm`` ``None`` or 0 (the default): off. ``sigma_guard_px`` ``None``: 16 px at
        1280 px width, scaled with the width. ``sigma_guard_angle=False``: the matcher's factor
        for a steep view is taken out of the sigma first. Frames fused without a sigma get the
        distance guard alone.
    back_mm:
        The band behind the surface (module docstring): an observation counts in full down to
        this far (mm) behind its surface, at right angles to it, and with ``BACK_WEIGHT`` beyond.
        ``None`` (the default): in full down to the truncation, along the view.
    opposite_mm, opposite_shares:
        Seen from opposite sides (module docstring): the second mean's cut behind a
        surface (mm), ``None`` (the default): no second mean, no extra channels; and the shares
        ``(from, full)`` between which a voxel's value goes from the first mean to the second.
    initial_bricks, max_bricks:
        Pool size at the start, and the limit of the whole model (bricks beyond it are dropped, with a warning in the
        log, and counted: :meth:`capacity_status`). ``None`` (the default): 2^20 bricks.
    resident_bricks:
        The most bricks the pool holds at once (X4r-14). When it holds that many, the bricks the longest untouched
        go to the computer's memory, exactly as they are, and come back when a frame reaches them again: the model
        and its mesh are the same as with room for all, and nothing is left out. ``None`` (the default): on the
        graphics card half its memory (what the pool's limit was before), on the CPU ``max_bricks`` (the pool is in
        the computer's memory already). Never more than ``max_bricks``.
    block_search:
        The brick search also takes each block's nearest and farthest valid pixel (module docstring, "The block
        search"); ``None`` (the default): ``BLOCK_SEARCH`` (off: the samples alone, as before). True: on (to
        measure it; no setting shows it).
    footprint:
        A voxel whose centre pixel carves it may read a thin feature in its footprint (module docstring, "The
        footprint read"); ``None`` (the default): ``FOOTPRINT`` (off: the centre pixel alone, as before). True: on (to
        measure it; no setting shows it).
    spill_dir:
        A folder for the bricks waiting off the card when the computer's memory cannot take more (module docstring,
        "Bricks on disk"): they go to a file there and come back from it exactly as they went. ``None`` (the default,
        and the live scan's): no file, a move without memory is refused as before. Also settable as the attribute
        before the scan. The file is made only when needed and removed with the model.
    """

    def __init__(self, K: np.ndarray, image_size: tuple[int, int], voxel_mm: float = 1.0, trunc_mm: float = 4.0,
                 depth_min_mm: float = 120.0, depth_max_mm: float = 500.0, backend: str = "auto",
                 look_px: float | None = None, initial_bricks: int = 4096, max_bricks: int | None = None,
                 hole_factor: tuple[float, float] | None = None, gap_guard_px: float | None = None,
                 back_mm: float | None = None, opposite_mm: float | None = None,
                 opposite_shares: tuple[float, float] = (OPPOSITE_FROM, OPPOSITE_FULL),
                 sigma_guard_mm: float | None = None, sigma_guard_px: float | None = None,
                 sigma_guard_angle: bool = True, block_search: bool | None = None,
                 footprint: bool | None = None, resident_bricks: int | None = None,
                 spill_dir: str | os.PathLike | None = None) -> None:
        self.spill_dir = None if spill_dir is None else str(spill_dir)
        self.block_search = bool(BLOCK_SEARCH if block_search is None else block_search)
        self.footprint = bool(FOOTPRINT if footprint is None else footprint)
        self.voxel_mm, self.trunc_mm = float(voxel_mm), float(trunc_mm)
        self.depth_min_mm, self.depth_max_mm = float(depth_min_mm), float(depth_max_mm)
        if not (self.voxel_mm > 0 and self.trunc_mm > 0 and 0 <= self.depth_min_mm < self.depth_max_mm):
            raise ValueError("voxel_mm and trunc_mm must be positive and depth_min_mm < depth_max_mm")
        if backend not in RECON_BACKENDS:
            raise ValueError(f"backend must be one of {RECON_BACKENDS}, got {backend!r}")
        self._look_px_given = None if look_px is None else float(look_px)
        if hole_factor is None:
            from ohs.vision.depth import SIGMA_MODELS

            hole_factor = (SIGMA_MODELS["gpu"].hole_amp, SIGMA_MODELS["gpu"].hole_r_px)
        self.hole_amp, self.hole_r_px = float(hole_factor[0]), float(hole_factor[1])
        if not (self.hole_amp >= 0 and self.hole_r_px > 0):
            raise ValueError("hole_factor must be (amp >= 0, radius px > 0)")
        self.back_mm = None if back_mm is None else float(back_mm)
        if self.back_mm is not None and not self.back_mm > 0:
            raise ValueError(f"back_mm must be > 0 (or None for the whole truncation), got {back_mm!r}")
        self.opposite_mm = None if opposite_mm is None else float(opposite_mm)
        if self.opposite_mm is not None and not self.opposite_mm > 0:
            raise ValueError(f"opposite_mm must be > 0 (or None), got {opposite_mm!r}")
        self.opposite_shares = (float(opposite_shares[0]), float(opposite_shares[1]))
        if not 0 <= self.opposite_shares[0] < self.opposite_shares[1]:
            raise ValueError(f"opposite_shares must be (from, full) with 0 <= from < full, got {opposite_shares!r}")
        self.opposite_prior = OPPOSITE_PRIOR
        self._channels = _FLOAT_CHANNELS + (_OPP_CHANNELS if self.opposite_mm is not None else ())
        self.sigma_guard_mm = None if sigma_guard_mm is None or float(sigma_guard_mm) == 0.0 else float(sigma_guard_mm)
        if self.sigma_guard_mm is not None and not self.sigma_guard_mm > 0:
            raise ValueError(f"sigma_guard_mm must be > 0 (or None / 0: off), got {sigma_guard_mm!r}")
        self.sigma_guard_angle = bool(sigma_guard_angle)
        self._set_camera(K, image_size, gap_guard_px, sigma_guard_px)
        self._initial = max(64, int(initial_bricks))
        self.dev: Any = None
        self.backend = "cpu"
        if backend in ("auto", "gpu"):
            from ohs import compute

            dev = compute.get_device()
            if dev is not None:
                self._init_gpu(dev)
            elif backend == "gpu":
                raise RuntimeError("ConfidenceTsdf backend \"gpu\" but no GPU is available (see ohs.compute)")
        card = None
        if self.dev is not None:
            card = card_share_bricks(self.dev.mem_mb, self.dev.max_alloc_mb, len(self._channels) + 1, self._initial)
        if max_bricks is None:
            max_bricks = 1 << 20
        self.max_bricks = int(max_bricks)
        if resident_bricks is None:
            resident_bricks = card if card is not None else self.max_bricks
        # the pool's own limit: the rest of a larger model waits in the computer's memory (X4r-14)
        self.resident_max = max(1, min(int(resident_bricks), self.max_bricks))
        L = np.stack(np.meshgrid(np.arange(BRICK), np.arange(BRICK), np.arange(BRICK), indexing="ij"), axis=-1)
        self._local = L[..., ::-1].reshape(NVOX, 3).astype(np.int64)  # (x, y, z) of voxel l = z * 64 + y * 8 + x
        self._allowed: np.ndarray | None = None  # limit_bricks: the encoded bricks it may fuse into (None: all)
        self.reset()
        log.info("confidence TSDF: %s, %.2f mm voxels, trunc %.1f mm, %.1f px per independent look",
                 self.device or "CPU (numpy)", self.voxel_mm, self.trunc_mm, self.look_px)

    def set_camera(self, K: np.ndarray, image_size: tuple[int, int], gap_guard_px: float | None = None,
                   sigma_guard_px: float | None = None) -> None:
        """Take the next depth maps from another camera (intrinsics ``K`` at ``(width, height)``),
        keeping what is fused: a merge fuses scans of different calibrations into one model this
        way. ``gap_guard_px`` and ``sigma_guard_px`` as for the constructor, for the new camera. (A
        voxel's independent looks are counted by how far its pixel moved since the last one; across
        the change the two cameras' pixels are compared as they are, as they are between two scans
        of one camera.)"""
        self._wait()
        self._set_camera(K, image_size, gap_guard_px, sigma_guard_px)

    def _set_camera(self, K: np.ndarray, image_size: tuple[int, int], gap_guard_px: float | None,
                    sigma_guard_px: float | None = None) -> None:
        """Everything that depends on the depth maps' camera."""
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        w = self.image_size[0]
        self.look_px = self._look_px_given if self._look_px_given is not None else LOOK_PX_1280 * w / 1280.0
        self.gap_near_px = GAP_NEAR_PX_1280 * w / 1280.0
        # the distance to missing depth is searched up to 3 radii of the factor (as the GPU matcher does)
        self._gap_r = int(max(np.ceil(3.0 * self.hole_r_px), np.ceil(self.gap_near_px)))
        guard = GUARD_PX_1280 * w / 1280.0 if gap_guard_px is None else float(gap_guard_px)
        if not guard >= 0:
            raise ValueError(f"gap_guard_px must be >= 0, got {gap_guard_px!r}")
        self.gap_guard_px = guard
        sg = SIGMA_GUARD_PX_1280 * w / 1280.0 if sigma_guard_px is None else float(sigma_guard_px)
        if not sg >= 0:
            raise ValueError(f"sigma_guard_px must be >= 0, got {sigma_guard_px!r}")
        self.sigma_guard_px = sg
        # brick sampling: every 4th pixel at 1280 px and 1 mm voxels; the same share of a brick at other sizes
        # (2 mm voxels at 640 px: every 4th pixel too, a quarter of the samples of every 2nd)
        self._step = max(1, int(round(4.0 * w / 1280.0 * float(self.voxel_mm))))
        self._rays: np.ndarray | None = None

    # ------------------------------------------------------------------ backends
    def _init_gpu(self, dev: Any) -> None:
        cl = dev.cl
        self.dev, self.cl = dev, cl
        self.queue = dev.new_queue()
        prg = dev.program(_SRC)
        self._kern = cl.Kernel(prg, "recon_integrate")
        self._kern.set_scalar_arg_dtypes(_ARGS)
        lim = int(self._kern.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, dev.device))
        self._wg = max(1, min(128, lim, int(dev.device.max_work_group_size)))
        self._bkern = cl.Kernel(prg, "recon_bricks")
        self._ckern = cl.Kernel(prg, "recon_copy_slots")
        self._ckern.set_scalar_arg_dtypes(_COPY_ARGS)
        ck = int(self._ckern.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, dev.device))
        self._cwg = max(1, min(self._wg, ck))  # the copy kernel's own limit too
        self._stage: Any = None  # a move's buffers (_stage_buffers), made at the first move
        self._bkern.set_scalar_arg_dtypes(_BRICK_ARGS)
        self._gkern = (cl.Kernel(prg, "recon_gap_row"), cl.Kernel(prg, "recon_gap_dist"))
        self._gkern[0].set_scalar_arg_dtypes(_GAP_ROW_ARGS)
        self._gkern[1].set_scalar_arg_dtypes(_GAP_DIST_ARGS)
        self._guard_kern = (cl.Kernel(prg, "recon_guard_seed"), cl.Kernel(prg, "recon_guard_row"),
                            cl.Kernel(prg, "recon_guard_mark"))
        self._guard_kern[0].set_scalar_arg_dtypes(_GUARD_SEED_ARGS)
        self._guard_kern[1].set_scalar_arg_dtypes(_GUARD_ROW_ARGS)
        self._guard_kern[2].set_scalar_arg_dtypes(_GUARD_MARK_ARGS)
        self._img_bufs: Any = None
        self._list_cap = 0
        self._slot_buf = self._key_buf = None
        self._lists: Any = None  # (copy events, host arrays) of the last frame's brick lists, see _integrate_gpu
        self._bsearch: Any = None  # (n_max, table, out, count, shift) of the GPU brick search
        self._warned_range = False
        # short launches (module docstring): a forced batch size and cap in bricks (tests), the pace (voxels a second)
        self.batch_bricks: int | None = None
        self.max_batch_bricks: int | None = None
        self._pace: float | None = None
        self._last_ev: Any = None  # the last fusion launch, whose end the self-check looks at
        self._canary = cl.Buffer(dev.ctx, cl.mem_flags.READ_WRITE, size=_CANARY_WORDS * 4)
        cl.enqueue_fill_buffer(self.queue, self._canary, np.uint32(_CANARY), 0, _CANARY_WORDS * 4)
        self.backend = "gpu"

    @property
    def device(self) -> str | None:
        """The GPU's name, or ``None`` on the CPU."""
        return None if self.dev is None else str(self.dev.name)

    @property
    def model_backend(self) -> str:
        return "confidence-gpu" if self.dev is not None else "confidence-cpu"

    @property
    def memory_mb(self) -> float:
        """What the pool's channels hold (MB): ``capacity`` bricks in each, unless a growth failed part way, after
        which the channels it had copied hold more."""
        return sum(getattr(self, "_sizes", {}).values()) * NVOX * 4 / 2 ** 20

    # ------------------------------------------------------------------ storage
    def _wait(self) -> None:
        """Wait for the device. ``integrate`` returns with the frame's fusion still running (the queue
        is in order, so whatever is queued next comes after it); this is for what must not overtake it,
        such as releasing a buffer."""
        if self.dev is not None:
            self.queue.finish()
            self._lists = None

    def reset(self) -> None:
        """Forget everything (the pool shrinks back to its initial size)."""
        self._wait()
        self._enc_sorted = np.zeros(0, dtype=np.int64)
        self._slot_sorted = np.zeros(0, dtype=np.int64)
        self._origin: np.ndarray | None = None  # brick the GPU search's compact keys are relative to
        self.n_bricks = 0
        self.n_integrated = 0
        self.capacity = 0
        # what a full pool refused since the reset (capacity_status; ENGINE_PLAN R2-5)
        self._warned_full = False
        self._refused_enc = np.zeros(0, dtype=np.int64)  # the encoded bricks that got no room (sorted, distinct)
        self._n_refused_requests = 0
        self._n_refused_calls = 0
        self._first_refused_call: int | None = None
        self._grow_failed = False  # a growth found no memory: the pool stays as it is until the next reset
        # the bricks waiting in the computer's memory (resident_bricks; X4r-14): the table (_host_resize) and its
        # index; per slot the integration that last reached it; _host_full: a move found no memory (until the reset)
        self._clear_host()
        self._host_full = False
        self._last = np.zeros(0, dtype=np.int64)
        self._n_spills = 0
        self._n_back = 0
        self._release_storage()
        self._alloc(self._initial)

    def _clear_host(self) -> None:
        """Forget the bricks in the computer's memory and on disk, and let their table and file go."""
        disk = getattr(self, "_disk", None)
        self._disk: _BrickFile | None = None
        if disk is not None:
            disk.close()
        self._htab: dict[str, np.ndarray] = {}
        self._hkeys = np.zeros((0, 3), dtype=np.int32)
        self._hcap = 0
        self._hfree = np.zeros(0, dtype=np.int64)
        self._h_enc = np.zeros(0, dtype=np.int64)
        self._h_row = np.zeros(0, dtype=np.int64)

    def _release_storage(self) -> None:
        if self.dev is not None:
            for b in getattr(self, "_bufs", {}).values():
                b.release()
        self._bufs: dict[str, Any] = {}
        self._sizes: dict[str, int] = {}  # bricks each channel's storage holds (memory_mb)

    def _new_channel(self, c: str, cap: int) -> Any:
        """One channel's storage for ``cap`` bricks: zeros on the CPU; on the GPU a buffer, zeroed by :meth:`_alloc`."""
        if self.dev is None:
            return np.zeros(cap * NVOX, dtype=np.uint32 if c == "luv" else np.float32)
        return self.cl.Buffer(self.dev.ctx, self.cl.mem_flags.READ_WRITE, size=cap * NVOX * 4)

    def _alloc(self, cap: int) -> None:
        """(Re)allocate the pool for ``cap`` bricks, keeping the first ``n_bricks``: one channel at a time, each
        channel's old storage released as soon as it is copied, so the old and the new pool are never held whole at
        once. On the GPU each new buffer is zeroed whole and waited for here, so that its memory is taken (drivers
        take it lazily) where a failure can be undone. When storage cannot be had the error is raised
        (:func:`_is_out_of_memory`) with the model whole at its old capacity: the channels already copied are then
        larger than it (``memory_mb`` counts them), which nothing reads beyond it."""
        n = self.n_bricks
        keys = np.zeros((cap, 3), dtype=np.int32)
        if n:
            keys[:n] = self._keys[:n]
        cl, q = (self.cl, self.queue) if self.dev is not None else (None, None)
        for c in (*self._channels, "luv"):
            old = self._bufs.get(c)
            if self.dev is None:
                b = self._new_channel(c, cap)
                if old is not None:
                    b[: n * NVOX] = old[: n * NVOX]
                self._bufs[c], self._sizes[c] = b, cap
                del old, b  # the old array goes now, before the next channel's is made
                continue
            b = self._new_channel(c, cap)
            try:
                for o, s, last in _chunks(cap * NVOX * 4):  # short commands (module docstring, "Short launches")
                    launches.note("mesh_model.pool_fill", cl.enqueue_fill_buffer(q, b, np.uint32(0), o, s), s // 4)
                    if not last:
                        q.finish()
                q.finish()  # the memory is taken here, where a failure is undone below
                if n and old is not None:
                    for o, s, last in _chunks(n * NVOX * 4):  # short commands (module docstring, "Short launches")
                        launches.note("mesh_model.pool_copy", cl.enqueue_copy(q, b, old, byte_count=s,
                                                                              src_offset=o, dst_offset=o), s // 4)
                        if not last:
                            q.finish()
                q.finish()  # the copy (and every fusion before it) is done: nothing queued reads the old buffer
            except BaseException:
                try:
                    q.finish()
                except Exception:  # noqa: BLE001 - the first error is the one to raise
                    pass
                b.release()
                raise
            self._bufs[c], self._sizes[c] = b, cap  # every launch takes its buffers from _bufs: none gets the old one
            if old is not None:
                old.release()
        self._keys = keys
        self.capacity = cap

    def _slots_for(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pool slots of brick coordinates ``keys`` (M,3), allocating the new ones: ``(slots, keys)``
        of those that have a slot (all, unless the pool is at ``max_bricks``). The index is a sorted
        array of encoded keys with their slots (``searchsorted``, no Python loop)."""
        enc = _encode(keys)
        slots = self._lookup(enc)
        new = np.flatnonzero(slots < 0)
        n_back = 0
        pre = None
        if len(new) and len(self._h_enc):  # those waiting in memory come first: they get their room before new ones
            back = self._host_rows(enc[new])[0] >= 0
            n_back = int(back.sum())
            new = np.concatenate([new[back], new[~back]])
            # those of them on disk are read now, before anything changes: a read that fails leaves the model as it was
            pre = self._disk_prefetch(enc[new[:n_back]])
        if len(new):
            need = self.n_bricks + len(new)
            if need > self.capacity and self.capacity < self.resident_max and not self._grow_failed:
                cap = self.capacity
                while cap < need:
                    cap += max(1, int(cap * POOL_GROWTH))
                cap = min(cap, self.resident_max)
                # the growth comes first and is all or nothing: the bricks, their keys and the index change only below
                try:
                    self._alloc(cap)
                except Exception as e:
                    if not _is_out_of_memory(e, self.cl if self.dev is not None else None):
                        raise
                    # the pool stays as it was: what needs the room is refused below, as a full pool refuses it
                    self._grow_failed = True
                    log.warning("confidence TSDF: no memory to grow the pool from %d to %d bricks (%s); it stays at %d",
                                self.capacity, cap, e, self.capacity)
            room = self.capacity - self.n_bricks
            if room < len(new) and self.capacity >= self.resident_max and self.resident_max < self.max_bricks \
                    and not self._grow_failed and not self._host_full:
                # the pool is at its share of the card: the coldest bricks go to the computer's memory (X4r-14)
                try:
                    self._spill(max(len(new) - room, int(self.resident_max * SPILL_SHARE)), enc)
                except Exception as e:
                    if not _is_out_of_memory(e, self.cl if self.dev is not None else None):
                        raise
                    # no memory for them (the budget, or an allocation failed): nothing moved, none will move until
                    # the next reset, and what needs the room is refused below, said as a pool without memory
                    self._host_full = True
                    log.warning("confidence TSDF: no memory to move bricks off the card (%s)", e)
                slots = self._lookup(enc)  # those that stay may have moved
                room = self.capacity - self.n_bricks
            # the whole model's limit: what waits in memory counts, what comes back from there is in it already
            room = min(room, n_back + max(0, self.max_bricks - self.n_bricks - len(self._h_enc)))
            if room < len(new):
                if not self._warned_full:
                    log.warning("confidence TSDF: the pool is full (%d bricks, %.0f MB); new surface is not fused",
                                self.capacity, self.memory_mb)
                    self._warned_full = True
                self._refused_enc = np.union1d(self._refused_enc, enc[new[room:]])
                self._n_refused_requests += len(new) - room
                self._n_refused_calls += 1
                if self._first_refused_call is None:
                    self._first_refused_call = self.n_integrated
                new = new[:room]
            se, ss = self._enc_sorted, self._slot_sorted
            s0 = self.n_bricks
            fresh = np.arange(s0, s0 + len(new), dtype=np.int64)
            slots[new] = fresh
            self._keys[s0:s0 + len(new)] = keys[new]
            self.n_bricks = s0 + len(new)
            ne = enc[new]
            order = np.argsort(ne, kind="stable")
            at = np.searchsorted(se, ne[order])
            self._enc_sorted = np.insert(se, at, ne[order])
            self._slot_sorted = np.insert(ss, at, fresh[order])
            nb = min(n_back, len(new))
            if nb:  # back from the computer's memory, as they were (the fresh slots hold zeros: a new brick's start)
                self._write_slots(fresh[:nb], self._host_take(ne[:nb]) if pre is None else self._host_take(ne[:nb], pre))
                self._n_back += nb
        keep = slots >= 0
        if self.resident_max < self.max_bricks:  # the coldest go first when the pool is at its share (_spill)
            if len(self._last) < self.capacity:
                self._last = np.concatenate([self._last, np.zeros(self.capacity - len(self._last), dtype=np.int64)])
            self._last[slots[keep]] = self.n_integrated
        return slots[keep].astype(np.int32), np.asarray(keys)[keep].astype(np.int32)

    def _lookup(self, enc: np.ndarray) -> np.ndarray:
        """Pool slots of encoded bricks ``enc`` (-1: not in the pool)."""
        se, ss = self._enc_sorted, self._slot_sorted
        slots = np.full(len(enc), -1, dtype=np.int64)
        if len(se) and len(enc):
            pos = np.minimum(np.searchsorted(se, enc), len(se) - 1)
            hit = se[pos] == enc
            slots[hit] = ss[pos[hit]]
        return slots

    # ------------------------------------------------------------------ the bricks in the computer's memory (X4r-14)
    # One table: per channel an array of rows (bricks), with the free rows listed. A move fills free rows (the table
    # grows by half when there are too few: within the budget, :meth:`_host_reserve`); a brick that comes back frees
    # its row, and a table less than half full is rebuilt smaller. ``_h_enc`` (sorted) and ``_h_row`` index the rows
    # in use.
    def _host_rows(self, enc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(position in the index, row)`` of encoded bricks ``enc`` among those waiting in memory (-1: not there)."""
        he = self._h_enc
        at = np.full(len(enc), -1, dtype=np.int64)
        row = np.full(len(enc), -1, dtype=np.int64)
        if len(he) and len(enc):
            pos = np.minimum(np.searchsorted(he, enc), len(he) - 1)
            hit = he[pos] == enc
            at[hit], row[hit] = pos[hit], self._h_row[pos[hit]]
        return at, row

    def _row_bytes(self) -> int:
        """What one row of the table holds: every channel of a brick, and its key."""
        return NVOX * 4 * (len(self._channels) + 1) + 12

    def host_bytes_held(self) -> int:
        """What the table of the bricks in the computer's memory holds (bytes), free rows included."""
        return int(sum(a.nbytes for a in self._htab.values()) + self._hkeys.nbytes)

    def _host_resize(self, cap: int) -> None:
        """Make the table ``cap`` rows. Growing keeps every row where it is, one channel at a time (a failure part way
        leaves some channels larger, which nothing reads beyond the old size); shrinking (``cap`` >= the rows in use)
        packs the rows in use to the start, made whole before anything changes (a failure leaves the table as it
        was)."""
        old = self._hcap
        dt = {c: (np.uint32 if c == "luv" else np.float32) for c in (*self._channels, "luv")}
        if cap >= old:
            for c in dt:
                a = np.empty((cap, NVOX), dtype=dt[c])
                if old:
                    a[:old] = self._htab[c][:old]
                self._htab[c] = a
            k = np.zeros((cap, 3), dtype=np.int32)
            k[:old] = self._hkeys[:old]
            self._hkeys = k
            self._hfree = np.concatenate([self._hfree, np.arange(old, cap, dtype=np.int64)])
            self._hcap = cap
            return
        mem = self._h_row < DISK_ROW0  # the rows of the file on disk stay as they are
        rows = np.sort(self._h_row[mem])  # packed in their old order
        live = len(rows)
        if cap < live:
            raise ValueError(f"the table cannot hold {live} rows in {cap}")
        tab = {}
        for c in dt:
            a = np.empty((cap, NVOX), dtype=dt[c])
            np.take(self._htab[c], rows, axis=0, out=a[:live])
            tab[c] = a
        new_row = np.empty(old, dtype=np.int64)
        new_row[rows] = np.arange(live, dtype=np.int64)
        k = np.zeros((cap, 3), dtype=np.int32)
        k[:live] = self._hkeys[rows]
        self._htab, self._hkeys = tab, k
        hr = self._h_row.copy()
        hr[mem] = new_row[hr[mem]]
        self._h_row = hr
        self._hfree = np.arange(live, cap, dtype=np.int64)
        self._hcap = cap

    def _mem_live(self) -> int:
        """The rows of the table in the computer's memory in use (not those of the file on disk)."""
        if self._disk is None:
            return len(self._h_row)
        return int(np.count_nonzero(self._h_row < DISK_ROW0))

    def _host_reserve(self, m: int) -> np.ndarray:
        """``m`` free rows of the table (ascending), growing it when there are too few. The growth is checked
        against the computer's free memory first (:func:`ohs.hostmem.available_bytes`): it must leave
        ``HOST_MARGIN_BYTES``, one more move and the grid of one part of the meshing (``MESH_MAX_PART_BRICKS``: the
        mesh is made in parts above ``MESH_WHOLE_MAX_BRICKS``) free, or :class:`MemoryError` is raised with nothing
        changed. The table grows by half of itself, but by at most ``HOST_GROW_ROWS`` rows beyond the move. With a
        ``spill_dir`` the rows the memory cannot take are rows of the file on disk instead (:meth:`_disk_reserve`)."""
        if len(self._hfree) < m:
            live = self._mem_live()
            cap = max(self._hcap, live + m + min(int(np.ceil(0.5 * (live + m))), int(HOST_GROW_ROWS)))
            free = available_bytes()
            short: MemoryError | None = None
            if free is not None:
                total = self.n_bricks + len(self._h_row)
                need = ((cap - self._hcap) * self._row_bytes() + HOST_MARGIN_BYTES + m * self._row_bytes()
                        + min(total, int(MESH_MAX_PART_BRICKS)) * (12 + 20 * NVOX))
                if free < need:
                    short = MemoryError(f"{free / 2 ** 30:.1f} GB free, {need / 2 ** 30:.1f} GB needed to move "
                                        f"{m} bricks to the computer's memory")
                    if self.spill_dir is None:
                        raise short
            if short is None:
                try:
                    self._host_resize(cap)
                except MemoryError as e:
                    if self.spill_dir is None:
                        raise
                    short = e
            if short is not None:
                return self._disk_reserve(m, short, free)
        rows = self._hfree[:m].copy()
        self._hfree = self._hfree[m:]
        return rows

    def _disk_reserve(self, m: int, short: MemoryError, free: int | None) -> np.ndarray:
        """``m`` rows when the computer's memory cannot take them all (``short`` says why): its free rows first, the
        rest rows of the file in ``spill_dir`` (made at the first such move). :class:`MemoryError` with nothing
        changed when the disk has no room either (or the file cannot be made), naming both."""
        k = min(m, len(self._hfree))
        made = self._disk is None
        if made:
            try:
                self._disk = _BrickFile(self.spill_dir, (*self._channels, "luv"))
            except OSError as e:
                raise MemoryError(f"{short}; and the file for the bricks on disk could not be made in "
                                  f"{self.spill_dir} ({e})") from e
        disk = self._disk
        try:
            drows = disk.reserve(m - k, str(short))
        except MemoryError:
            if made:  # the file holds nothing: it does not stay
                self._disk = None
                disk.close()
            raise
        rows = np.concatenate([self._hfree[:k], drows + DISK_ROW0])
        self._hfree = self._hfree[k:]
        if made:
            dfree = disk.last_free
            log.warning("confidence TSDF: the computer's memory has no room for more waiting bricks (%s free); they "
                        "now wait in a file on disk (%s free there) and come back from it exactly as they went "
                        "(nothing is left out)", "not known" if free is None else f"{free / 2 ** 30:.1f} GB",
                        "not known" if dfree is None else f"{dfree / 2 ** 30:.1f} GB")
        return rows

    def _give_back(self, rows: np.ndarray) -> None:
        """Free table ``rows`` (in memory, and of the file on disk from ``DISK_ROW0`` on)."""
        rows = np.asarray(rows, dtype=np.int64)
        if self._disk is None:
            self._hfree = np.sort(np.concatenate([self._hfree, rows]))
            return
        d = rows >= DISK_ROW0
        self._hfree = np.sort(np.concatenate([self._hfree, rows[~d]]))
        if d.any():
            self._disk.release(rows[d] - DISK_ROW0)

    def _row_keys(self, rows: np.ndarray) -> np.ndarray:
        """The keys (len(rows), 3) int32 of table ``rows`` (in memory, and of the file on disk)."""
        if self._disk is None:
            return self._hkeys[rows]
        d = rows >= DISK_ROW0
        k = np.empty((len(rows), 3), dtype=np.int32)
        k[~d] = self._hkeys[rows[~d]]
        k[d] = self._disk.keys[rows[d] - DISK_ROW0]
        return k

    def _set_row_keys(self, rows: np.ndarray, keys: np.ndarray) -> None:
        if self._disk is None:
            self._hkeys[rows] = keys
            return
        d = rows >= DISK_ROW0
        self._hkeys[rows[~d]] = keys[~d]
        self._disk.keys[rows[d] - DISK_ROW0] = keys[d]

    def _rows_channel(self, rows: np.ndarray, c: str, out: np.ndarray | None = None) -> np.ndarray:
        """Channel ``c`` (len(rows), NVOX) of table ``rows`` (any order): from memory, and the file's read run by run
        (the caller keeps ``rows`` to a piece). ``out``: filled in place."""
        dt = np.uint32 if c == "luv" else np.float32
        if not len(rows):
            return np.empty((0, NVOX), dtype=dt) if out is None else out
        if self._disk is None or int(rows.max()) < DISK_ROW0:  # all in memory: as always
            return self._htab[c][rows] if out is None else np.take(self._htab[c], rows, axis=0, out=out)
        a = np.empty((len(rows), NVOX), dtype=dt) if out is None else out
        d = rows >= DISK_ROW0
        if not d.all():
            a[~d] = self._htab[c][rows[~d]]
        a[d] = self._disk.read(rows[d] - DISK_ROW0, c, dt)
        return a

    def _disk_prefetch(self, enc: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
        """Those of the waiting bricks ``enc`` that are on disk, read now: ``(their encoded keys, sorted, {c: (n,
        NVOX)})`` for :meth:`_host_take`, or None when none is on disk. Nothing changes here, so a read that fails
        (an error, or the file ending early) is raised with the model as it was."""
        if self._disk is None or not len(enc):
            return None
        _, row = self._host_rows(enc)
        d = row >= DISK_ROW0
        if not d.any():
            return None
        e, r = enc[d], row[d]
        o = np.argsort(e, kind="stable")
        e, r = e[o], r[o] - DISK_ROW0
        return e, {c: self._disk.read(r, c, np.uint32 if c == "luv" else np.float32) for c in (*self._channels, "luv")}

    def _host_take(self, enc: np.ndarray, pre: tuple | None = None) -> dict[str, np.ndarray]:
        """The channels ``{c: (len(enc), NVOX)}`` of bricks ``enc`` (all waiting in memory or on disk), which leave it:
        their rows are freed and they leave the index by the positions found (a table less than half full is rebuilt
        smaller). ``pre``: those on disk as :meth:`_disk_prefetch` read them (else they are read here, first)."""
        at, row = self._host_rows(enc)
        d = None if pre is None else row >= DISK_ROW0
        if d is None or not d.any():
            out = {c: self._rows_channel(row, c) for c in (*self._channels, "luv")}
        else:
            pe, pch = pre
            k = np.searchsorted(pe, enc[d])
            if not np.array_equal(pe[np.minimum(k, len(pe) - 1)], enc[d]):  # fewer may be taken: the room ran out
                raise RuntimeError("the bricks taken back from the file on disk are not the ones read for them before")
            same = bool(d.all()) and len(k) == len(pe) and np.array_equal(k, np.arange(len(k)))
            out = {}
            for c in (*self._channels, "luv"):
                src = pch.pop(c)  # each channel read ahead is let go once placed: never held twice
                if same:
                    out[c] = src  # as read, in the order asked: used as it is
                    continue
                a = np.empty((len(row), NVOX), dtype=np.uint32 if c == "luv" else np.float32)
                if not d.all():
                    a[~d] = self._htab[c][row[~d]]
                a[d] = src[k]
                del src
                out[c] = a
        keep = np.ones(len(self._h_enc), dtype=bool)
        keep[at] = False
        self._h_enc, self._h_row = self._h_enc[keep], self._h_row[keep]
        self._give_back(row)
        live = self._mem_live()
        if live < self._hcap // 2:
            try:
                self._host_resize(int(np.ceil(1.5 * live)))
            except MemoryError:  # no room to rebuild it now: it stays as it is
                pass
        return out

    def _spill(self, k: int, protect: np.ndarray) -> None:
        """Move the ``k`` bricks of the pool the longest untouched (by integrations; the oldest slot first on a tie) to
        the computer's memory, none of ``protect`` (encoded: the frame's own), and close the gaps with the last slots'
        bricks, so that the pool keeps its bricks in slots ``0 .. n_bricks``; the freed slots are zeroed as a new
        pool's. Exact: the bricks' bytes are copied as they are, and :meth:`_host_take` gives them back. The rows are
        had first (:meth:`_host_reserve`): without them :class:`MemoryError` is raised with nothing changed; a write to
        the file on disk that fails is such a move too (:class:`MemoryError` saying why, nothing changed)."""
        n = self.n_bricks
        enc_r = _encode(self._keys[:n])
        cand = np.flatnonzero(~np.isin(enc_r, protect))
        if len(cand) == 0 or k <= 0:
            return
        out = np.sort(cand[np.argsort(self._last[:n][cand], kind="stable")[:k]])
        m = len(out)
        rows = self._host_reserve(m)
        try:
            self._wait()  # the last frame's fusion is done before its bricks are read
            self._copy_out(out, rows)
        except OSError as e:
            self._give_back(rows)  # the rows were not used
            if self._disk is None or int(rows.max()) < DISK_ROW0:
                raise
            raise MemoryError(f"the bricks could not be written to the file on disk ({e})") from e
        except BaseException:
            self._give_back(rows)  # the rows were not used
            raise
        self._set_row_keys(rows, self._keys[out])
        he = np.concatenate([self._h_enc, enc_r[out]])
        hr = np.concatenate([self._h_row, rows])
        o = np.argsort(he, kind="stable")
        self._h_enc, self._h_row = he[o], hr[o]
        # the gaps below the new end take the bricks that stay above it
        top = n - m
        holes = out[out < top]
        stay = np.setdiff1d(np.arange(top, n, dtype=np.int64), out, assume_unique=True)
        if len(holes):
            self._move_slots(stay, holes)
            self._keys[holes] = self._keys[stay]
            self._last[holes] = self._last[stay]
        self._zero_slots(top, n)
        self.n_bricks = top
        e = _encode(self._keys[:top])
        o = np.argsort(e, kind="stable")
        self._enc_sorted, self._slot_sorted = e[o], o.astype(np.int64)
        if self._n_spills == 0:
            log.warning("confidence TSDF: the mesh model is larger than its share of the graphics card (%d bricks); the "
                        "bricks the longest untouched now wait in the computer's memory and come back when the scan "
                        "reaches them again (nothing is left out)", self.resident_max)
        self._n_spills += 1
        log.info("confidence TSDF: %d bricks moved to the computer's memory (%d there now; the card holds %d)",
                 m, len(self._h_enc), top)
        if self._disk is not None and int(rows.max()) >= DISK_ROW0:
            log.info("confidence TSDF: %d of them went to the file on disk (%d there now, %.1f GB)",
                     int(np.count_nonzero(rows >= DISK_ROW0)), self._disk.live, self._disk.nbytes / 2 ** 30)

    def _stage_buffers(self) -> tuple[Any, Any, Any]:
        """The graphics card's buffers of a move: ``(stage, slot list a, slot list b)``, the stage one channel of
        ``MOVE_PIECE_BRICKS`` bricks. Made at the first move, outside the card's share (so that a scan that fits is
        what it was), and filled once so that the memory is taken here; when it cannot be had the error is raised
        with nothing made (:meth:`_spill` gives its rows back: a move without memory)."""
        if self._stage is None:
            cl, ctx, mf, q = self.cl, self.dev.ctx, self.cl.mem_flags, self.queue
            made: list = []
            try:
                for size in (MOVE_PIECE_BRICKS * NVOX * 4, MOVE_PIECE_BRICKS * 4, MOVE_PIECE_BRICKS * 4):
                    made.append(cl.Buffer(ctx, mf.READ_WRITE, size=size))
                    launches.note("mesh_model.pool_fill", cl.enqueue_fill_buffer(q, made[-1], np.uint32(0), 0, size),
                                  size // 4)
                q.finish()
            except BaseException:
                for bb in made:
                    bb.release()
                raise
            self._stage = tuple(made)
        return self._stage

    def _launch_copy(self, dst: Any, src: Any, dsl: Any, ssl: Any, dseq: int, sseq: int, dbase: int, sbase: int,
                     n: int) -> None:
        """One ``recon_copy_slots`` launch: ``n`` bricks (at most ``MOVE_PIECE_BRICKS``: a short launch)."""
        wg = self._cwg
        gs = (n * NVOX + wg - 1) // wg * wg
        launches.launch(self.queue, self._ckern, "mesh_model.move", (gs,), (wg,), dst, src, dsl, ssl,
                        int(dseq), int(sseq), int(dbase), int(sbase), int(n))

    def _copy_out(self, slots: np.ndarray, rows: np.ndarray) -> None:
        """Copy the bricks at pool ``slots`` into table ``rows``. On the graphics card in pieces of
        ``MOVE_PIECE_BRICKS``: the piece's slot list up, then per channel one gather into the stage and one read. Rows
        of the file on disk (``DISK_ROW0`` on) are written there, a channel of a piece at a time."""
        disk = self._disk is not None and len(rows) and int(rows.max()) >= DISK_ROW0
        if self.dev is None:
            if not disk:
                for c in (*self._channels, "luv"):
                    self._htab[c][rows] = self._bufs[c].reshape(-1, NVOX)[slots]
                return
            for p0 in range(0, len(slots), MOVE_PIECE_BRICKS):
                ps, pr = slots[p0:p0 + MOVE_PIECE_BRICKS], rows[p0:p0 + MOVE_PIECE_BRICKS]
                for c in (*self._channels, "luv"):
                    self._put_rows(pr, c, self._bufs[c].reshape(-1, NVOX)[ps])
            return
        stage, sa, _ = self._stage_buffers()
        q = self.queue
        for p0 in range(0, len(slots), MOVE_PIECE_BRICKS):
            ps = np.ascontiguousarray(slots[p0:p0 + MOVE_PIECE_BRICKS], dtype=np.int32)
            pr = rows[p0:p0 + MOVE_PIECE_BRICKS]
            self.cl.enqueue_copy(q, sa, ps, is_blocking=True)
            for c in (*self._channels, "luv"):
                self._launch_copy(stage, self._bufs[c], sa, sa, 1, 0, 0, 0, len(ps))
                tmp = np.empty((len(ps), NVOX), dtype=np.uint32 if c == "luv" else np.float32)
                for o, sz, _ in _chunks(len(ps) * NVOX * 4):
                    launches.note("mesh_model.spill", self.cl.enqueue_copy(
                        q, tmp.reshape(-1)[o // 4:(o + sz) // 4], stage, src_offset=o, is_blocking=True), sz // 4)
                if disk:
                    self._put_rows(pr, c, tmp)
                else:
                    self._htab[c][pr] = tmp

    def _put_rows(self, rows: np.ndarray, c: str, a: np.ndarray) -> None:
        """Channel ``c`` of table ``rows`` from ``a``: in memory, and written to the file on disk from ``DISK_ROW0`` on."""
        d = rows >= DISK_ROW0
        if not d.all():
            self._htab[c][rows[~d]] = a[~d]
        if d.any():
            self._disk.write(rows[d] - DISK_ROW0, c, a[d])

    def _write_slots(self, slots: np.ndarray, ch: dict[str, np.ndarray]) -> None:
        """Put the bricks ``ch`` (:meth:`_host_take`) at pool ``slots``: consecutive (fresh slots), so one copy a
        channel (in chunks) on the graphics card."""
        assert len(slots) == 0 or int(slots[-1]) - int(slots[0]) == len(slots) - 1, "fresh slots are consecutive"
        for c in (*self._channels, "luv"):
            buf, a = self._bufs[c], np.ascontiguousarray(ch[c]).reshape(-1)
            if self.dev is None:
                buf.reshape(-1, NVOX)[slots] = a.reshape(-1, NVOX)
                continue
            s = int(slots[0]) if len(slots) else 0
            for o, sz, _ in _chunks(len(slots) * NVOX * 4):
                launches.note("mesh_model.unspill", self.cl.enqueue_copy(
                    self.queue, buf, a[o // 4:(o + sz) // 4], dst_offset=s * NVOX * 4 + o, is_blocking=False), sz // 4)
            self.queue.finish()  # the channel's copies (``a`` is held until they are done)

    def _move_slots(self, src: np.ndarray, dst: np.ndarray) -> None:
        """Copy the bricks at pool slots ``src`` to slots ``dst`` (the two sets apart). On the graphics card in pieces
        of ``MOVE_PIECE_BRICKS``: both slot lists up, then one ``recon_copy_slots`` launch a channel."""
        if len(np.intersect1d(src, dst)):
            raise ValueError("a compaction's slots overlap")
        if self.dev is None:
            for c in (*self._channels, "luv"):
                copy_slots_numpy(self._bufs[c], self._bufs[c], dst, src)
            return
        _, sa, sb = self._stage_buffers()
        q = self.queue
        for p0 in range(0, len(src), MOVE_PIECE_BRICKS):
            ps = np.ascontiguousarray(src[p0:p0 + MOVE_PIECE_BRICKS], dtype=np.int32)
            pd = np.ascontiguousarray(dst[p0:p0 + MOVE_PIECE_BRICKS], dtype=np.int32)
            self.cl.enqueue_copy(q, sa, ps, is_blocking=True)
            self.cl.enqueue_copy(q, sb, pd, is_blocking=True)
            for c in (*self._channels, "luv"):
                self._launch_copy(self._bufs[c], self._bufs[c], sb, sa, 0, 0, 0, 0, len(ps))
        q.finish()

    def _zero_slots(self, s0: int, s1: int) -> None:
        """Zero pool slots ``s0 .. s1`` in every channel (as a new pool's)."""
        if s1 <= s0:
            return
        for c in (*self._channels, "luv"):
            buf = self._bufs[c]
            if self.dev is None:
                buf[s0 * NVOX:s1 * NVOX] = 0
                continue
            for o, sz, _ in _chunks((s1 - s0) * NVOX * 4):
                launches.note("mesh_model.pool_fill", self.cl.enqueue_fill_buffer(
                    self.queue, buf, np.uint32(0), s0 * NVOX * 4 + o, sz), sz // 4)
        if self.dev is not None:
            self.queue.finish()

    @property
    def pool_full(self) -> bool:
        """Whether a frame since the last :meth:`reset` had surface the pool had no room for (it was not fused)."""
        return self._first_refused_call is not None

    def capacity_status(self) -> dict:
        """The model's room and what it refused since the last :meth:`reset` (ENGINE_PLAN R2-5): ``full`` (any surface
        refused), ``bricks`` / ``mb`` (the whole model now: on the graphics card and in the computer's memory; ``mb``
        what both really hold), ``max_bricks`` / ``max_mb`` (the whole model's limit: 2^20 bricks unless given),
        ``bricks_refused`` (distinct bricks a frame reached that got no room: their surface is missing),
        ``requests_refused`` (the same, counted per frame that asked), ``calls_refused`` (integrations that lost
        surface), ``first_refused_call`` (0-based count of integrations before the first such one, or None),
        ``voxel_mm``, and ``no_memory``: the pool could not grow, or bricks could not move to the computer's memory, for
        lack of memory (ENGINE_PLAN SR8, X4r-14; then ``mb`` can be more than ``bricks`` need). The two parts (X4r-14):
        ``card_bricks`` / ``card_mb`` / ``card_max_bricks`` / ``card_max_mb`` (the pool on the graphics card, or in the
        computer's memory on the CPU, and its limit: half the card's memory, as before), ``on_host`` /
        ``host_mb`` (the bricks waiting in the computer's memory and what their table holds), ``spills`` (moves there)
        and ``brought_back`` (bricks that came back). ``bricks`` = ``card_bricks`` + ``on_host``. Of ``on_host``,
        ``on_disk`` wait in the file on disk (module docstring, "Bricks on disk"; 0 without one), whose size is
        ``disk_mb`` (not in ``mb``). A brick is 8 voxels on a side."""
        per_brick_mb = NVOX * 4 * (len(self._channels) + 1) / 2 ** 20
        on_host = int(len(self._h_enc))
        host_mb = self.host_bytes_held() / 2 ** 20
        disk = self._disk
        on_disk = 0 if disk is None else int(disk.live)
        disk_mb = 0.0 if disk is None else disk.nbytes / 2 ** 20
        return {"full": self.pool_full, "bricks": int(self.n_bricks) + on_host, "mb": round(self.memory_mb + host_mb, 1),
                "max_bricks": int(self.max_bricks), "max_mb": round(self.max_bricks * per_brick_mb, 1),
                "card_bricks": int(self.n_bricks), "card_mb": round(self.memory_mb, 1),
                "card_max_bricks": int(self.resident_max), "card_max_mb": round(self.resident_max * per_brick_mb, 1),
                "on_host": on_host, "host_mb": round(host_mb, 1), "spills": int(self._n_spills),
                "brought_back": int(self._n_back), "on_disk": on_disk, "disk_mb": round(disk_mb, 1),
                "bricks_refused": int(len(self._refused_enc)), "requests_refused": int(self._n_refused_requests),
                "calls_refused": int(self._n_refused_calls), "first_refused_call": self._first_refused_call,
                "voxel_mm": float(self.voxel_mm), "no_memory": bool(self._grow_failed or self._host_full)}

    def _frame_bricks(self, depth: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
        """Brick coordinates (M,3) int64 that the frame's depth band reaches (module docstring)."""
        h, w = depth.shape
        s = self._step
        if self._rays is None or self._rays.shape[:2] != depth[s // 2::s, s // 2::s].shape:
            K = self.K
            vs, us = np.mgrid[s // 2:h:s, s // 2:w:s].astype(np.float64)
            y = (vs - K[1, 2]) / K[1, 1]
            x = (us - K[0, 2] - K[0, 1] * y) / K[0, 0]
            self._rays = np.stack([x, y, np.ones_like(x)], axis=-1).astype(np.float32)
        z = depth[s // 2::s, s // 2::s]
        ok = (z >= self.depth_min_mm) & (z <= self.depth_max_mm)  # also on raw depth: NaN compares false
        ext = self._block_extremes(depth, ok) if self.block_search and s > 1 else None
        if not ok.any() and (ext is None or len(ext[0]) == 0):
            return np.zeros((0, 3), dtype=np.int64)
        inv = np.float32(1.0 / (BRICK * self.voxel_mm))
        R = (T_wc[:3, :3] * inv).astype(np.float32)
        D = self._rays @ R.T  # the rays (z = 1) in world bricks, on the sample grid
        zz = np.where(ok, z, np.float32(0.0)).astype(np.float32)
        P0 = D * zz[..., None] + (T_wc[:3, 3] * inv).astype(np.float32)
        tr = np.float32(self.trunc_mm)
        if ext is not None:  # the blocks' nearest and farthest pixels, the same way
            blk, ue, ve, ze, is_hi = ext
            Ke = self.K
            ye = (ve - Ke[1, 2]) / Ke[1, 1]
            xe = (ue - Ke[0, 2] - Ke[0, 1] * ye) / Ke[0, 0]
            De = np.stack([xe, ye, np.ones_like(xe)], axis=-1).astype(np.float32) @ R.T
            Pe = De * ze[:, None] + (T_wc[:3, 3] * inv).astype(np.float32)
        parts = []
        for off in (-tr, np.float32(0.0), tr):
            enc = _encode(np.floor(P0 + off * D).reshape(-1, 3).astype(np.int64)).reshape(z.shape)
            if ext is not None:
                # those in the brick of their block's sample (when it is valid), or the farthest in that of
                # the nearest, add nothing: dropped before the (sorting) unique; the set is the same
                ee = _encode(np.floor(Pe + off * De).astype(np.int64))
                same = ok.ravel()[blk] & (ee == enc.ravel()[blk])
                n_lo = len(ee) - int(is_hi.sum())
                lo_of = np.full(ok.size, -1, dtype=np.int64)
                lo_of[blk[:n_lo]] = ee[:n_lo]
                same[n_lo:] |= lo_of[blk[n_lo:]] == ee[n_lo:]
                parts.append(ee[~same])
            # neighbouring samples mostly share a brick: drop those equal to the sample left of or
            # above them (when that one is valid) before the (sorting) unique; the set is the same
            dup = np.zeros(z.shape, dtype=bool)
            dup[:, 1:] = (enc[:, 1:] == enc[:, :-1]) & ok[:, :-1]
            dup[1:, :] |= (enc[1:, :] == enc[:-1, :]) & ok[:-1, :]
            parts.append(enc[ok & ~dup])
        return _decode(np.unique(np.concatenate(parts)))

    def _block_extremes(self, depth: np.ndarray, ok_sample: np.ndarray) -> tuple[np.ndarray, ...]:
        """The block search's extra pixels (module docstring): per block of ``_step`` x ``_step`` pixels (block
        ``(j, i)``: rows from ``j * step``, columns from ``i * step``, those inside the image; ``ok_sample``, the
        samples' validity, gives the grid) whose sample has no depth, or whose valid depths span more than
        :meth:`_block_span`, the nearest valid pixel and then the farthest (the first in row-major order on a
        tie), less those that are the block's sample or (the farthest) the nearest: ``(block (flat index on the
        sample grid), u, v (float64), z (float32), is_farthest)``, the nearest ones first. What ``recon_bricks``
        reads."""
        s = self._step
        gh, gw = ok_sample.shape
        d = np.asarray(depth[:gh * s, :gw * s], dtype=np.float32)
        if d.shape != (gh * s, gw * s):  # the last block row or column runs past the image: no depth there
            p = np.full((gh * s, gw * s), np.nan, dtype=np.float32)
            p[:d.shape[0], :d.shape[1]] = d
            d = p
        dn = np.where((d >= self.depth_min_mm) & (d <= self.depth_max_mm), d, np.float32(np.nan))  # NaN: none
        inf = np.float32(np.inf)
        # the blocks' least and greatest valid depth (fmin / fmax pass over NaN): s - 1 elementwise passes along
        # the rows, then the columns (much faster in numpy than a reduction over the short block axes)
        zlo, zhi = dn[:, 0::s].copy(), dn[:, 0::s].copy()
        for k in range(1, s):
            np.fmin(zlo, dn[:, k::s], out=zlo)
            np.fmax(zhi, dn[:, k::s], out=zhi)
        zlo2, zhi2 = zlo[0::s].copy(), zhi[0::s].copy()
        for k in range(1, s):
            np.fmin(zlo2, zlo[k::s], out=zlo2)
            np.fmax(zhi2, zhi[k::s], out=zhi2)
        zlo, zhi = zlo2, zhi2
        has = ~np.isnan(zlo)  # some valid depth
        rough = has & (~ok_sample | ((zhi - zlo) > self._block_span()))  # NaN compares false
        jb, ib = np.nonzero(rough)
        dy, dx = np.divmod(np.arange(s * s), s)  # row-major in the block
        rows, cols = jb[:, None] * s + dy[None], ib[:, None] * s + dx[None]
        g = dn[rows, cols]
        okg = ~np.isnan(g)
        lo = np.where(okg, g, inf).argmin(axis=1)  # the first on a tie
        hi = np.where(okg, g, -inf).argmax(axis=1)
        c = (s // 2) * s + s // 2
        n = np.arange(len(jb))
        a, b = np.flatnonzero(lo != c), np.flatnonzero((hi != lo) & (hi != c))
        sel = np.concatenate([a, b])
        k = np.concatenate([lo[a], hi[b]])
        u = (ib[sel] * s + k % s).astype(np.float64)
        v = (jb[sel] * s + k // s).astype(np.float64)
        z = g[n[sel], k]
        is_hi = np.zeros(len(sel), dtype=bool)
        is_hi[len(a):] = True
        return jb[sel] * gw + ib[sel], u, v, z, is_hi

    def _block_span(self) -> np.float32:
        """The span of a block's valid depths above which the block search takes its nearest and farthest pixel
        (``BLOCK_SPAN`` of the truncation), as float32: the kernel's ``span``."""
        return np.float32(BLOCK_SPAN * self.trunc_mm)

    def _frame_bricks_gpu(self, dbuf: Any, T_wc: np.ndarray, shape: tuple[int, int]) -> np.ndarray | None:
        """:meth:`_frame_bricks` on the GPU, from the depth already in ``dbuf``: the same bricks, in the
        same (sorted) order. ``None`` when a brick lies more than 512 bricks from the origin brick (the
        first frame's camera; 4 m at 1 mm voxels): the caller then searches on the CPU."""
        cl, q = self.cl, self.queue
        h, w = shape
        s = self._step
        gw, gh = len(range(s // 2, w, s)), len(range(s // 2, h, s))
        wide = int(self.block_search and s > 1)
        n_max = (9 if wide else 3) * gw * gh  # inserts at most: the sample's 3, and 3 each for the block's two
        if n_max == 0:
            return np.zeros((0, 3), dtype=np.int64)
        inv = 1.0 / (BRICK * self.voxel_mm)
        if self._origin is None:
            self._origin = np.floor(T_wc[:3, 3] * inv).astype(np.int64)
        if self._bsearch is None or self._bsearch[0] != n_max:
            self._release_bsearch()
            shift = 32 - max(12, int(np.ceil(np.log2(2 * n_max))))  # table at most half full
            mf, ctx = cl.mem_flags, self.dev.ctx
            self._bsearch = (n_max, cl.Buffer(ctx, mf.READ_WRITE, size=(1 << (32 - shift)) * 4),
                             cl.Buffer(ctx, mf.READ_WRITE, size=n_max * 4), cl.Buffer(ctx, mf.READ_WRITE, size=8), shift)
        _, table, out, count, shift = self._bsearch
        launches.note("mesh_model.search_fill", cl.enqueue_fill_buffer(q, table, np.uint32(0xFFFFFFFF), 0,
                                                                       (1 << (32 - shift)) * 4), 1 << (32 - shift))
        cl.enqueue_fill_buffer(q, count, np.int32(0), 0, 8)
        K = self.K
        R = T_wc[:3, :3] * inv
        t = T_wc[:3, 3] * inv - self._origin
        launches.launch(q, self._bkern, "mesh_model.brick_search", (gw, gh), None, dbuf, w, h, s, gw, gh, wide,
                        K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1], *R.ravel(), *t, self.trunc_mm, self.depth_min_mm,
                        self.depth_max_mm, self._block_span(), table, shift, out, count)
        cnt = np.zeros(2, dtype=np.int32)
        cl.enqueue_copy(q, cnt, count, is_blocking=True)
        if cnt[1] > 0:
            if not self._warned_range:
                log.info("confidence TSDF: the scan reaches beyond the GPU brick search's range; searching on the CPU")
                self._warned_range = True
            return None
        n = int(cnt[0])
        if n == 0:
            return np.zeros((0, 3), dtype=np.int64)
        k = np.empty(n, dtype=np.uint32)
        cl.enqueue_copy(q, k, out, is_blocking=True)  # the first n keys (the host array's size)
        k = np.sort(k).astype(np.int64)
        m = (1 << _KEY_BITS) - 1
        return np.stack([(k >> 2 * _KEY_BITS) & m, (k >> _KEY_BITS) & m, k & m], axis=1) - _KEY_HALF + self._origin

    def _release_bsearch(self) -> None:
        if getattr(self, "_bsearch", None) is not None:
            for bb in self._bsearch[1:4]:
                bb.release()
        self._bsearch = None

    # ------------------------------------------------------------------ short launches and the self-check
    def _batch_bricks(self) -> int:
        """The most bricks one fusion launch takes now (module docstring, "Short launches")."""
        if self.batch_bricks is not None:
            return max(1, int(self.batch_bricks))
        cap = INTEGRATE_MAX_BRICKS if self.max_batch_bricks is None else int(self.max_batch_bricks)
        want = INTEGRATE_FIRST_BRICKS if self._pace is None else self._pace * INTEGRATE_TARGET_S / NVOX
        return int(max(1, min(want, cap)))

    def _learn_pace(self, voxels: int, seconds: float) -> None:
        if seconds > 0.003 and voxels > 0:  # shorter is too short to time well
            r = voxels / seconds
            self._pace = r if self._pace is None else 0.5 * (self._pace + r)

    def _check_event(self) -> None:
        """Raise :class:`~ohs.compute.launches.GpuResetError` when the last fusion launch ended in an error."""
        ev = self._last_ev
        if ev is None:
            return
        try:
            bad = int(ev.command_execution_status) < 0
        except Exception:  # the event cannot even be asked: the device is gone
            bad = True
        if bad:
            raise GpuResetError(launches.GPU_RESET_TEXT)

    def self_check(self) -> None:
        """Raise :class:`~ohs.compute.launches.GpuResetError` when the graphics card's work cannot be trusted: the
        last fusion launch ended in an error, or the small buffer filled with a pattern when the model was made no
        longer holds it (a driver reset loses or changes the card's memory). Nothing on the CPU."""
        if self.dev is None or getattr(self, "_canary", None) is None:
            return
        self.queue.finish()
        self._check_event()
        got = np.empty(_CANARY_WORDS, dtype=np.uint32)
        self.cl.enqueue_copy(self.queue, got, self._canary, is_blocking=True)
        if not (got == np.uint32(_CANARY)).all():
            raise GpuResetError(launches.GPU_RESET_TEXT)

    # ------------------------------------------------------------------ a model on given bricks only
    def limit_bricks(self, keys: np.ndarray | None) -> None:
        """Fuse only into the bricks ``keys`` ((M,3) in this model's brick coordinates, ``floor(x / (8 voxel_mm))``):
        no other brick is allocated, whatever a frame reaches; the frame's bricks are searched as always (on the GPU
        when there is one) and those outside left out. ``None`` (the default): every brick a frame reaches. A second,
        finer model on the thin walls alone is made this way (ENGINE_PLAN X5 step 2, :mod:`ohs.mesh.fine_walls`); the
        bricks it does fuse get exactly what a model without the limit gives them."""
        if keys is None:
            self._allowed = None
            return
        k = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
        self._allowed = np.unique(_encode(k)) if len(k) else np.zeros(0, dtype=np.int64)

    def _only_allowed(self, bricks: np.ndarray) -> np.ndarray:
        """``bricks`` (M,3) less those :meth:`limit_bricks` leaves out (the order kept)."""
        a = self._allowed
        if a is None or len(bricks) == 0:
            return bricks
        if len(a) == 0:
            return bricks[:0]
        e = _encode(bricks)
        pos = np.minimum(np.searchsorted(a, e), len(a) - 1)
        return bricks[a[pos] == e]

    # ------------------------------------------------------------------ integration
    def set_hole_factor(self, amp: float, radius_px: float) -> None:
        """Take the factor next to missing depth (``hole_factor`` of the constructor) out of the frames fused from
        now on: the matcher changed (a fallback from the GPU's to the CPU's, REVIEW F7). What was fused before stays
        as it is."""
        amp, radius_px = float(amp), float(radius_px)
        if not (amp >= 0 and radius_px > 0):
            raise ValueError("hole_factor must be (amp >= 0, radius px > 0)")
        if (amp, radius_px) == (self.hole_amp, self.hole_r_px):
            return
        self.hole_amp, self.hole_r_px = amp, radius_px
        self._gap_r = int(max(np.ceil(3.0 * self.hole_r_px), np.ceil(self.gap_near_px)))

    def integrate(self, depth_mm: np.ndarray, sigma_mm: np.ndarray | None, T_wc: np.ndarray,
                  t: float | None = None, seen: np.ndarray | None = None,
                  hole_factor: tuple[float, float] | None = None) -> None:
        """Fuse a depth map (mm, 0 = invalid) with its standard deviation (mm; ``None``: unknown,
        taken as a third of the truncation) at pose ``T_wc``. ``t`` is accepted for the
        MarkerlessTracker interface and not used. ``seen``: the depth map as the camera saw it, when
        some of it was left out on purpose before (a merge leaves out a scan's bare table): the
        distance to missing depth and the gap guard are measured on it, since depth left out on
        purpose was measured and is no patch the matcher could not match; only ``depth_mm`` is fused.
        ``None``: measured on ``depth_mm`` itself, as always. ``hole_factor``: the factor of the matcher that made
        this frame's sigma (:meth:`set_hole_factor`, kept for the frames after it); ``None``: the model's."""
        if hole_factor is not None:
            self.set_hole_factor(*hole_factor)
        depth = np.ascontiguousarray(depth_mm, dtype=np.float32)
        w, h = self.image_size
        if depth.shape != (h, w):
            raise ValueError(f"depth has shape {depth.shape}, expected {(h, w)}")
        if seen is not None:
            seen = np.ascontiguousarray(seen, dtype=np.float32)
            if seen.shape != depth.shape:
                raise ValueError(f"seen has shape {seen.shape}, expected {depth.shape}")
        T = np.asarray(T_wc, dtype=np.float64).reshape(4, 4)
        R_cw = T[:3, :3].T
        t_cw = -R_cw @ T[:3, 3]
        if self.dev is not None:
            # the kernels check the raw depth and weigh each pixel themselves (the rules of pixel_weights),
            # which saves several full-image passes on the CPU and one upload; the bricks are searched on
            # the GPU too, and only the frame's brick list comes back
            sig = None if sigma_mm is None else np.ascontiguousarray(sigma_mm, dtype=np.float32)
            if sig is not None and sig.shape != depth.shape:
                raise ValueError(f"sigma has shape {sig.shape}, expected {depth.shape}")
            self._upload_images(depth, sig)
            bricks = self._frame_bricks_gpu(self._img_bufs[1], T, depth.shape)
            self._queue_gaps(depth.shape, seen, has_sigma=sig is not None)  # after the search, whose result is waited for: these run meanwhile
            if bricks is None:
                bricks = self._frame_bricks(depth, T)
            slots, keys = self._slots_for(self._only_allowed(bricks))
            if len(slots):
                # the fusion is left running: the images are uploaded, and what reads the volume waits for it
                self._integrate_gpu(slots, keys, depth.shape, sig is not None, R_cw, t_cw)
        else:
            depth = np.where(np.isfinite(depth) & (depth >= self.depth_min_mm) & (depth <= self.depth_max_mm),
                             depth, np.float32(0.0)).astype(np.float32)
            if seen is not None:
                seen = np.where(np.isfinite(seen) & (seen >= self.depth_min_mm) & (seen <= self.depth_max_mm),
                                seen, np.float32(0.0)).astype(np.float32)
            wmap, vmap = pixel_weights(depth, sigma_mm, self.trunc_mm)
            slots, keys = self._slots_for(self._only_allowed(self._frame_bricks(depth, T)))
            if len(slots):
                self._integrate_cpu(slots, keys, depth, wmap, sigma_mm, R_cw, t_cw, seen)
        self.n_integrated += 1

    def _gap2(self, depth: np.ndarray) -> np.ndarray:
        """Squared distance (px) of every pixel to the nearest one without depth (``depth`` 0), at
        most ``(R + 1)^2``: what the two gap kernels compute, in numpy."""
        import cv2

        cap = np.float32(self._gap_r + 1)
        d = np.minimum(cv2.distanceTransform((depth > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), cap)
        return np.rint(d * d).astype(np.float32)

    @property
    def sigma_guard_on(self) -> bool:
        """Whether the guard by the matcher's doubt acts on frames fused with a sigma."""
        return self.sigma_guard_mm is not None and self.sigma_guard_px > 0

    def _guard_mask(self, depth: np.ndarray, sigma: np.ndarray | None) -> np.ndarray:
        """Both guards' drop in numpy (:func:`gap_guard_mask`) for ``depth`` (0 = none) and the
        matcher's ``sigma`` (``None``: the distance guard alone); the angle term taken out of the
        sigma first when ``sigma_guard_angle`` is off."""
        if sigma is None or not self.sigma_guard_on:
            return gap_guard_mask(depth, self.gap_guard_px)
        s = np.asarray(sigma, dtype=np.float32)
        if not self.sigma_guard_angle:
            s = sigma_without_incidence(s, self._cos_map(depth))
        return gap_guard_mask(depth, self.gap_guard_px, sigma=s, sigma_mm=self.sigma_guard_mm, sigma_px=self.sigma_guard_px)

    def _cos_map(self, depth: np.ndarray) -> np.ndarray:
        """Cosine of each pixel's ray with the depth map's normal (the kernel's rule: 1 where a
        neighbour has no depth, and on the image border); ``depth`` 0 = none."""
        z = np.asarray(depth, np.float32)
        h, w = z.shape
        K = self.K
        cos = np.ones((h, w), np.float32)
        c = z[1:-1, 1:-1]
        dl, dr, dt, db = z[1:-1, :-2], z[1:-1, 2:], z[:-2, 1:-1], z[2:, 1:-1]
        ok = (c > 0) & (dl > 0) & (dr > 0) & (dt > 0) & (db > 0)
        zu, zv = np.float32(0.5) * (dr - dl), np.float32(0.5) * (db - dt)
        pu = np.arange(1, w - 1, dtype=np.float32)[None, :] - np.float32(K[0, 2])
        pv = np.arange(1, h - 1, dtype=np.float32)[:, None] - np.float32(K[1, 2])
        fx, fy = np.float32(K[0, 0]), np.float32(K[1, 1])
        n3 = pu * zu + pv * zv + c
        nn = np.sqrt((zu * fx) ** 2 + (zv * fy) ** 2 + n3 ** 2)
        rr = np.sqrt((pu / fx) ** 2 + (pv / fy) ** 2 + np.float32(1.0))
        cos[1:-1, 1:-1] = np.where(ok, np.clip(c / np.maximum(nn * rr, np.float32(1e-6)), 0.05, 1.0), 1.0)
        return cos

    def _normal_map(self, depth: np.ndarray) -> np.ndarray:
        """The depth map's unit normal per pixel in the camera frame, away from the camera (what
        :meth:`_cos_map` takes its cosine from); NaN where a neighbour has no depth, and on the border."""
        z = np.asarray(depth, np.float32)
        h, w = z.shape
        K = self.K
        out = np.full((h, w, 3), np.nan, np.float32)
        c = z[1:-1, 1:-1]
        dl, dr, dt, db = z[1:-1, :-2], z[1:-1, 2:], z[:-2, 1:-1], z[2:, 1:-1]
        ok = (c > 0) & (dl > 0) & (dr > 0) & (dt > 0) & (db > 0)
        zu, zv = np.float32(0.5) * (dr - dl), np.float32(0.5) * (db - dt)
        pu = np.arange(1, w - 1, dtype=np.float32)[None, :] - np.float32(K[0, 2])
        pv = np.arange(1, h - 1, dtype=np.float32)[:, None] - np.float32(K[1, 2])
        gu, gv = zu * np.float32(K[0, 0]), zv * np.float32(K[1, 1])
        n3 = pu * zu + pv * zv + c
        nn = np.sqrt(gu ** 2 + gv ** 2 + n3 ** 2)
        ok &= nn > 1e-6
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.stack([-gu / nn, -gv / nn, n3 / nn], axis=-1)
        out[1:-1, 1:-1] = np.where(ok[..., None], n, np.nan)
        return out

    def _footprint_pixels(self, u: np.ndarray, v: np.ndarray, ui: np.ndarray, vi: np.ndarray, z: np.ndarray,
                          iz: np.ndarray, depth: np.ndarray, guard: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The footprint read (module docstring): per voxel (its centre's projection ``u``, ``v``, its centre pixel
        ``ui``, ``vi``, camera z ``z`` and ``1 / z``), the pixel it reads, ``(ui, vi)``. ``depth`` 0 = none,
        ``guard`` (flat) the gap guard's drop. What ``recon_integrate`` does with ``fp_px``."""
        h, w = depth.shape
        K = self.K
        R = min(int(FOOTPRINT_PX), 4)  # never more than 4 px, as the kernel
        tr = np.float32(self.trunc_mm)
        df, gf = depth.ravel(), guard.ravel()
        ui, vi = ui.copy(), vi.copy()
        pc = vi * w + ui
        dc = df[pc]
        todo = np.flatnonzero((dc <= 0) | (~gf[pc] & (dc - z > tr)))  # the centre has no depth, or carves the voxel
        if not len(todo):
            return ui, vi
        import cv2

        # only those with a depth near enough in the 5 x 5 round the centre pixel can read another (the least depth
        # the voxel may read there, minus z, is the least of the differences: the same test as below)
        near = cv2.erode(np.where((depth > 0) & ~guard.reshape(h, w), depth, np.float32(np.inf)).astype(np.float32),
                         np.ones((2 * R + 1, 2 * R + 1), np.uint8), borderType=cv2.BORDER_CONSTANT,
                         borderValue=float("inf")).ravel()
        todo = todo[near[pc[todo]] - z[todo] <= tr]
        if not len(todo):
            return ui, vi
        u0, v0, zt, iz0 = ui[todo], vi[todo], z[todo], iz[todo]
        # the window: the pixels whose centre lies within half a voxel of the projection, at most R from the centre
        # pixel, the centre pixel always, inside the image
        hu = np.float32(0.5) * np.float32(self.voxel_mm) * np.float32(K[0, 0]) * iz0
        hv = np.float32(0.5) * np.float32(self.voxel_mm) * np.float32(K[1, 1]) * iz0
        lu = np.maximum(np.minimum(np.maximum(u0 - R, np.ceil(u[todo] - hu).astype(np.int64)), u0), 0)
        hu_ = np.minimum(np.maximum(np.minimum(u0 + R, np.floor(u[todo] + hu).astype(np.int64)), u0), w - 1)
        lv = np.maximum(np.minimum(np.maximum(v0 - R, np.ceil(v[todo] - hv).astype(np.int64)), v0), 0)
        hv_ = np.minimum(np.maximum(np.minimum(v0 + R, np.floor(v[todo] + hv).astype(np.int64)), v0), h - 1)

        def far(qu: np.ndarray, qv: np.ndarray, zq: np.ndarray) -> np.ndarray:
            # a pixel that carves the voxel: inside the image, without depth or with depth beyond the voxel's band
            ins = (qu >= 0) & (qu < w) & (qv >= 0) & (qv < h)
            dq = df[np.where(ins, qv * w + qu, 0)]
            return ins & ((dq <= 0) | (dq - zq > tr))

        def band_neighbour(c: np.ndarray, cu: np.ndarray, cv: np.ndarray) -> np.ndarray:
            # a lone pixel is no feature: one of its four neighbours has depth in the voxel's band too
            zc = zt[c]
            out = np.zeros(len(c), bool)
            for qu, qv in ((cu - 1, cv), (cu + 1, cv), (cu, cv - 1), (cu, cv + 1)):
                ins = (qu >= 0) & (qu < w) & (qv >= 0) & (qv < h)
                dq = df[np.where(ins, qv * w + qu, 0)]
                sq = dq - zc
                out |= ins & (dq > 0) & (sq >= -tr) & (sq <= tr)
            return out

        def flanked(c: np.ndarray, cu: np.ndarray, cv: np.ndarray) -> np.ndarray:
            # a pixel with a carving pixel on either side along its row, or along its column, within the window and
            # one pixel round it: a proud feature narrower than the footprint (an edge, a slot: one side only)
            zc = zt[c]
            sides = []
            for lo, hi, along_u in ((lu[c] - 1, hu_[c] + 1, True), (lv[c] - 1, hv_[c] + 1, False)):
                at = cu if along_u else cv
                a_, b_ = np.zeros(len(c), bool), np.zeros(len(c), bool)
                for k in range(1, 2 * R + 3):
                    m = at - k >= lo
                    if m.any():
                        a_ |= m & (far(cu - k, cv, zc) if along_u else far(cu, cv - k, zc))
                    m = at + k <= hi
                    if m.any():
                        b_ |= m & (far(cu + k, cv, zc) if along_u else far(cu, cv + k, zc))
                sides.append(a_ & b_)
            return sides[0] | sides[1]

        best = np.full(len(todo), np.inf, np.float32)
        bu, bv = u0.copy(), v0.copy()
        for dv in range(-R, R + 1):  # row-major: the first on a tie
            cv_ = v0 + dv
            okv = (cv_ >= lv) & (cv_ <= hv_)
            for du in range(-R, R + 1):
                cu = u0 + du
                ok = okv & (cu >= lu) & (cu <= hu_)
                dp = df[np.where(ok, cv_ * w + cu, 0)]
                s = dp - zt
                ok &= (dp > 0) & ~gf[np.where(ok, cv_ * w + cu, 0)] & (s >= -tr) & (s <= tr) & (dp < best)
                c = np.flatnonzero(ok)  # the band holds the voxel, nearer than the best so far: is it a thin feature?
                if len(c):
                    c = c[band_neighbour(c, cu[c], cv_[c])]
                    c = c[flanked(c, cu[c], cv_[c])]
                    best[c], bu[c], bv[c] = dp[c], cu[c], cv_[c]
        found = np.isfinite(best)
        ui[todo[found]], vi[todo[found]] = bu[found], bv[found]
        return ui, vi

    def _integrate_cpu(self, slots: np.ndarray, keys: np.ndarray, depth: np.ndarray, wmap: np.ndarray,
                       sigma_mm: np.ndarray | None, R_cw: np.ndarray, t_cw: np.ndarray,
                       seen: np.ndarray | None = None) -> None:
        h, w = depth.shape
        gd = depth if seen is None else seen  # the gaps are those of the frame as the camera saw it (integrate)
        g2 = self._gap2(gd).ravel()
        guard = self._guard_mask(gd, sigma_mm)
        # for the count of observations next to missing depth, what the guard drops is missing too
        gg = self._gap2(np.where(guard, np.float32(0.0), gd)).ravel() if guard.any() else g2
        guard = guard.ravel()
        cmap = self._cos_map(depth).ravel()
        if sigma_mm is None:
            _, vmap = pixel_weights(depth, None, self.trunc_mm)
        else:  # the sigma without the matcher's factor next to missing depth; not finite: the truncation
            sg = np.asarray(sigma_mm, dtype=np.float32)
            f = np.float32(1.0) + np.float32(self.hole_amp) * np.exp(-g2 / np.float32(self.hole_r_px ** 2))
            with np.errstate(invalid="ignore"):
                snh = np.where(np.isfinite(sg).ravel(), sg.ravel() / f, np.float32(np.inf)).reshape(h, w)
            _, vmap = pixel_weights(depth, snh, self.trunc_mm)
        K = self.K
        P = ((keys.astype(np.int64)[:, None, :] * BRICK + self._local[None]) * self.voxel_mm).reshape(-1, 3)
        Pc = (P @ R_cw.T + t_cw).astype(np.float32)
        z = Pc[:, 2]
        ok = z > 1e-3
        iz = np.float32(1.0) / np.where(ok, z, np.float32(1.0))
        u = np.float32(K[0, 0]) * Pc[:, 0] * iz + np.float32(K[0, 1]) * Pc[:, 1] * iz + np.float32(K[0, 2])
        v = np.float32(K[1, 1]) * Pc[:, 1] * iz + np.float32(K[1, 2])
        ok &= (u >= -0.5) & (u < w - 0.5) & (v >= -0.5) & (v < h - 0.5)
        sel = np.flatnonzero(ok)
        ui = np.minimum(np.floor(u[sel] + 0.5).astype(np.int64), w - 1)
        vi = np.minimum(np.floor(v[sel] + 0.5).astype(np.int64), h - 1)
        pix = vi * w + ui
        if self.footprint:  # the pixel the voxel reads (module docstring, "The footprint read")
            ui, vi = self._footprint_pixels(u[sel], v[sel], ui, vi, z[sel], iz[sel], depth, guard)
            pix = vi * w + ui
        d = depth.ravel()[pix]
        sdf = d - z[sel]
        wt = wmap.ravel()[pix]
        if self.back_mm is not None:  # deep behind the surface, at right angles to it: a low weight
            deep = sdf * cmap[pix] < -np.float32(self.back_mm)
            wt = np.where(deep, np.float32(BACK_WEIGHT) * wt, wt).astype(np.float32)
        good = (d > 0) & (d <= self.depth_max_mm) & (sdf >= -self.trunc_mm) & (wt > 0) & ~guard[pix]
        sel, sdf, wt, ui, vi, pix = sel[good], sdf[good], wt[good], ui[good], vi[good], pix[good]
        a = (slots.astype(np.int64)[:, None] * NVOX + np.arange(NVOX)[None]).reshape(-1)[sel]
        b = self._bufs
        x = np.minimum(sdf, np.float32(self.trunc_mm))
        W0, m0 = b["wsum"][a], b["tsdf"][a]
        W1 = W0 + wt
        m1 = m0 + (wt / W1) * (x - m0)
        b["m2"][a] += wt * (x - m0) * (x - m1)
        b["snh2"][a] += wt * wt * vmap.ravel()[pix]
        xn = x * cmap[pix]
        q0 = b["xc"][a]
        q1 = q0 + (wt / W1) * (xn - q0)
        b["mxc"][a] += wt * (xn - q0) * (xn - q1)
        b["xc"][a] = q1
        b["hnear"][a] += (gg[pix] < np.float32(self.gap_near_px ** 2)).astype(np.float32)
        b["tsdf"][a] = m1
        b["wsum"][a] = W1
        b["nobs"][a] += 1.0
        if self.opposite_mm is not None:  # the second mean, with the cut at opposite_mm, and the votes "in front"
            wb = np.where(sdf * cmap[pix] < -np.float32(self.opposite_mm), np.float32(BACK_WEIGHT),
                          np.float32(1.0)).astype(np.float32)
            V1 = b["w2"][a] + wb
            b["t2"][a] += (wb / V1) * (x - b["t2"][a])
            b["w2"][a] = V1
            b["npos"][a] += (sdf >= 0).astype(np.float32)
            sg = np.where(sdf >= 0, 1.0, np.where(wb < 1.0, -1.0, 0.0)).astype(np.float32)
            rc = Pc[sel]
            nc = rc / np.linalg.norm(rc, axis=1, keepdims=True)  # without a normal: the view direction
            nm = self._normal_map(depth).reshape(-1, 3)[pix]
            has = np.isfinite(nm[:, 0])
            nc[has] = nm[has]
            rw = nc @ R_cw  # camera -> world: R_cw^T applied to rows
            for j, c in enumerate(("dx", "dy", "dz")):
                b[c][a] += sg * rw[:, j].astype(np.float32)
        uv = b["luv"][a]
        du = ui.astype(np.float32) - (uv & 0xFFFF).astype(np.float32)
        dv = vi.astype(np.float32) - (uv >> 16).astype(np.float32)
        look = (b["nlook"][a] == 0) | (du * du + dv * dv >= np.float32(self.look_px ** 2))
        al = a[look]
        b["nlook"][al] += 1.0
        b["luv"][al] = (ui[look].astype(np.uint32) | (vi[look].astype(np.uint32) << 16))

    def _upload_images(self, depth: np.ndarray, sigma: np.ndarray | None) -> tuple:
        """Upload the depth (and sigma) and wait for the copies (not holding the GIL), so the host arrays
        are the caller's again; returns them."""
        cl, q = self.cl, self.queue
        h, w = depth.shape
        if self._img_bufs is None or self._img_bufs[0] != (h, w):
            if self._img_bufs is not None:
                self._wait()
                for bb in self._img_bufs[1:]:
                    bb.release()
            # 1 depth, 2 sigma; 3 a row distance (scratch), 4 the squared distance to missing depth; the
            # gap guard: 5 its patches, then its mark (one byte a pixel), 6 the row distance to the
            # patches (scratch), 7 the squared distance to missing or dropped depth
            mf, ctx = cl.mem_flags, self.dev.ctx
            self._img_bufs = ((h, w), cl.Buffer(ctx, mf.READ_ONLY, size=h * w * 4),
                              cl.Buffer(ctx, mf.READ_ONLY, size=h * w * 4), cl.Buffer(ctx, mf.READ_WRITE, size=h * w * 4),
                              cl.Buffer(ctx, mf.READ_WRITE, size=h * w * 4), cl.Buffer(ctx, mf.READ_WRITE, size=h * w),
                              cl.Buffer(ctx, mf.READ_WRITE, size=h * w * 4), cl.Buffer(ctx, mf.READ_WRITE, size=h * w * 4))
        evs = [cl.enqueue_copy(q, self._img_bufs[1], depth, is_blocking=False)]
        if sigma is not None:
            evs.append(cl.enqueue_copy(q, self._img_bufs[2], sigma, is_blocking=False))
        cl.wait_for_events(evs)
        return depth, sigma

    def _queue_gaps(self, shape: tuple[int, int], seen: np.ndarray | None = None, has_sigma: bool = False) -> None:
        """Queue the kernels that measure, from the uploaded depth, every pixel's squared distance to
        the nearest one without depth (into ``_img_bufs[4]``; see :meth:`_gap2`) and, with the gap
        guard, to the nearest one without depth or dropped by the guard (into ``_img_bufs[7]``: 0
        at a pixel with depth says the guard dropped it, :meth:`_guard_mask`). With ``seen`` (the
        frame as the camera saw it, :meth:`integrate`) they measure that instead, uploaded first.
        ``has_sigma``: a sigma was uploaded, so the guard by the matcher's doubt acts (when on).
        Sets ``_guarded``: whether ``_img_bufs[7]`` holds the guarded distance."""
        h, w = shape
        q = self.queue
        _, dbuf, _, hx, g2, mark, hs, gg = self._img_bufs
        if seen is not None:
            cl = self.cl
            if getattr(self, "_seen_buf", None) is None or self._seen_buf[0] != (h, w):
                if getattr(self, "_seen_buf", None) is not None:
                    self._wait()
                    self._seen_buf[1].release()
                self._seen_buf = ((h, w), cl.Buffer(self.dev.ctx, cl.mem_flags.READ_ONLY, size=h * w * 4))
            cl.enqueue_copy(q, self._seen_buf[1], seen, is_blocking=True)
            dbuf = self._seen_buf[1]
        dmin, dmax, r = self.depth_min_mm, self.depth_max_mm, self._gap_r
        go = launches.launch
        go(q, self._gkern[0], "mesh_model.gap_row", (w, h), None, dbuf, hx, w, h, r, dmin, dmax, mark, 0)
        go(q, self._gkern[1], "mesh_model.gap_dist", (w, h), None, hx, g2, w, h, r)
        use_sigma = bool(has_sigma) and self.sigma_guard_on
        self._guarded = self.gap_guard_px > 0 or use_sigma
        if self._guarded:
            rg = int(np.ceil(max(self.gap_guard_px, self.sigma_guard_px if use_sigma else 0.0)))
            K = self.K
            amp, c0 = _incidence_model()
            go(q, self._guard_kern[0], "mesh_model.guard_seed", (w, h), None, dbuf, mark, w, h, dmin, dmax,
               GUARD_SEED)  # the patches
            go(q, self._guard_kern[1], "mesh_model.guard_row", (w, h), None, mark, hs, w, h, rg)
            go(q, self._guard_kern[2], "mesh_model.guard_mark", (w, h), None, hs, mark, w, h, rg,
               self.gap_guard_px ** 2, dbuf, self._img_bufs[2], int(use_sigma), self.sigma_guard_px ** 2,  # now the mark
               self.sigma_guard_mm or 0.0, int(not self.sigma_guard_angle),
               K[0, 0], K[1, 1], K[0, 2], K[1, 2], dmin, dmax, amp, c0 * c0)
            go(q, self._gkern[0], "mesh_model.gap_row", (w, h), None, dbuf, hs, w, h, r, dmin, dmax, mark, 1)
            go(q, self._gkern[1], "mesh_model.gap_dist", (w, h), None, hs, gg, w, h, r)

    def _integrate_gpu(self, slots: np.ndarray, keys: np.ndarray, shape: tuple[int, int], has_sigma: bool,
                       R_cw: np.ndarray, t_cw: np.ndarray) -> None:
        """Queue the integration of the uploaded images into bricks ``keys`` at pool ``slots``, and
        return without waiting: the device may be busy with other work (the tracker's volume shares
        it), and the caller has its own to do meanwhile. The two lists are host arrays that must
        outlive their copies, so they are kept in ``_lists`` until the next frame (or ``_wait``)."""
        cl, q = self.cl, self.queue
        h, w = shape
        mf = cl.mem_flags
        _, dbuf, sbuf, _, gbuf, _, _, ggbuf = self._img_bufs
        if not getattr(self, "_guarded", self.gap_guard_px > 0):
            ggbuf = gbuf  # no guard: the one distance serves both
        m = len(slots)
        if self._lists is not None:
            cl.wait_for_events(self._lists[0])  # done long ago, as a rule (and the GIL is not held)
            self._lists = None
        self._check_event()  # the last frame's fusion, ended as it should (it is done as a rule)
        if m > self._list_cap:
            self._wait()
            for bb in (self._slot_buf, self._key_buf):
                if bb is not None:
                    bb.release()
            self._list_cap = max(m, 2 * self._list_cap, 1024)
            self._slot_buf = cl.Buffer(self.dev.ctx, mf.READ_ONLY, size=self._list_cap * 4)
            self._key_buf = cl.Buffer(self.dev.ctx, mf.READ_ONLY, size=self._list_cap * 12)
        hold = (np.ascontiguousarray(slots, np.int32), np.ascontiguousarray(keys, np.int32))
        evs = [cl.enqueue_copy(q, self._slot_buf, hold[0], is_blocking=False),
               cl.enqueue_copy(q, self._key_buf, hold[1], is_blocking=False)]
        K = self.K
        b = self._bufs
        head = (b["tsdf"], b["wsum"], b["m2"], b["nobs"], b["nlook"], b["luv"], b["xc"], b["mxc"], b["hnear"], b["snh2"],
                self._slot_buf, self._key_buf)
        tail = (dbuf, sbuf, int(has_sigma), w, h, gbuf, ggbuf,
                K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1], *R_cw.ravel(), *t_cw,
                self.voxel_mm, self.trunc_mm, self.depth_min_mm, self.depth_max_mm, self.look_px ** 2,
                self.gap_near_px ** 2, self.hole_amp, self.hole_r_px ** 2,
                _BACK_OFF if self.back_mm is None else self.back_mm, BACK_WEIGHT,
                *((b["w2"], b["t2"], b["npos"], self.opposite_mm, b["dx"], b["dy"], b["dz"]) if self.opposite_mm is not None
                  else (b["tsdf"], b["tsdf"], b["tsdf"], 0.0, b["tsdf"], b["tsdf"], b["tsdf"])),  # off: the kernel does not touch them
                int(FOOTPRINT_PX) if self.footprint else 0)  # the footprint read: its reach (px), 0 off

        def run(b0: int, b1: int) -> Any:
            # bricks b0 .. b1 of the lists: work-items b0 * 512 on (the kernel stops at brick b1); every voxel is its
            # own work-item, written once a frame, so the order and the split change nothing
            gs = ((b1 - b0) * NVOX + self._wg - 1) // self._wg * self._wg
            return launches.launch(q, self._kern, "mesh_model.integrate", (gs,), (self._wg,), *head, b1, *tail,
                                   offset=None if b0 == 0 else (b0 * NVOX,))

        want = self._batch_bricks()
        if m <= want and self.n_integrated % INTEGRATE_PACE_EVERY:
            self._last_ev = run(0, m)  # one launch, left running (the common case: as it always was)
            q.flush()  # the device starts as soon as it is free
        else:  # batches with a wait between, each timed: the pace (and this frame's first launch alone)
            q.finish()
            b0 = 0
            while b0 < m:
                b1 = min(m, b0 + max(1, want))
                t0 = time.perf_counter()
                self._last_ev = run(b0, b1)
                q.finish()
                self._learn_pace((b1 - b0) * NVOX, time.perf_counter() - t0)
                self._check_event()
                b0, want = b1, self._batch_bricks()
        self._lists = (evs, hold)

    # ------------------------------------------------------------------ results
    def download(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """``(keys (M,3) int32, {channel: (M, 8, 8, 8)})`` of the allocated bricks, indexed ``[z, y, x]``: those in the
        pool, then those waiting in the computer's memory (X4r-14) and on disk. The whole model at once, the file's
        bricks too: for small models (the fine walls' own), never the main model of a long scan."""
        n = self.n_bricks
        self._wait()  # the last frame's fusion
        self.self_check()  # a driver reset part way must not become a mesh
        if not len(self._h_enc):
            return self._keys[:n].copy(), self._download(0, n, (*self._channels, "luv"))
        # with bricks in the computer's memory: each channel made once at its full size and filled in place (one
        # channel of the pool's part at a time on the side), so that the model is never held twice
        rows = self._host_live_rows()
        keys = np.concatenate([self._keys[:n], self._row_keys(rows)])
        ch = {}
        step = max(1, int(MESH_PIECE_BRICKS))
        for c in (*self._channels, "luv"):
            a = np.empty((n + len(rows), NVOX), dtype=np.uint32 if c == "luv" else np.float32)
            a[:n] = self._download(0, n, (c,))[c].reshape(n, NVOX)
            if self._disk is None:
                np.take(self._htab[c], rows, axis=0, out=a[n:])
            else:  # the file's in pieces
                for r0 in range(0, len(rows), step):
                    self._rows_channel(rows[r0:r0 + step], c, out=a[n + r0:n + r0 + step])
            ch[c] = a.reshape(-1, BRICK, BRICK, BRICK)
        return keys, ch

    def _host_live_rows(self) -> np.ndarray:
        """The table's rows in use, ascending: the order the bricks in the computer's memory are handed out in."""
        return np.sort(self._h_row)

    def _download(self, b0: int, b1: int, channels: tuple[str, ...]) -> dict[str, np.ndarray]:
        """``{channel: (b1 - b0, 8, 8, 8)}`` of bricks ``b0 .. b1`` (host copies; the caller waited for the device)."""
        m = b1 - b0
        out: dict[str, np.ndarray] = {}
        for c in channels:
            if self.dev is None:
                a = self._bufs[c][b0 * NVOX: b1 * NVOX].copy()
            else:
                a = np.empty(m * NVOX, dtype=np.uint32 if c == "luv" else np.float32)
                if m:
                    base = b0 * NVOX * 4
                    for o, s, _ in _chunks(m * NVOX * 4):  # short commands (module docstring, "Short launches")
                        launches.note("mesh_model.download", self.cl.enqueue_copy(
                            self.queue, a[o // 4:(o + s) // 4], self._bufs[c], src_offset=base + o, is_blocking=True),
                            s // 4)
            out[c] = a.reshape(m, BRICK, BRICK, BRICK)
        return out

    def to_open3d(self, o3d: Any, o3c: Any, sel: np.ndarray | None = None) -> Any:
        """A CPU ``VoxelBlockGrid`` (block resolution 8): ``tsdf`` / trunc, ``weight`` = observations,
        ``color`` = ``(sigma mm, independent looks, weight sum)``; ``None`` when empty. The bricks are copied and
        worked out in pieces of ``MESH_PIECE_BRICKS`` (module docstring, "Meshing"): every value is per voxel, so
        the grid is the one a single piece gives. ``sel``: only these bricks (ascending indices into the model's
        bricks: the pool's, then those in the computer's memory by row; meshing in parts), each with the values it
        has in the whole grid. Open3D without memory for the grid: :class:`MemoryError`."""
        n = self.n_bricks
        self._wait()  # the last frame's fusion
        self.self_check()  # a driver reset part way must not become a mesh
        # those waiting in the computer's memory come after the pool's, by row (X4r-14)
        rows = self._host_live_rows()
        if n == 0 and not len(rows):
            return None
        keys = np.concatenate([self._keys[:n], self._row_keys(rows)])
        if sel is not None:
            keys = keys[sel]
        need_b = len(keys) * MESH_BYTES_PER_BRICK // 2
        vbg = _o3d_memory(lambda: o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)), voxel_size=self.voxel_mm, block_resolution=BRICK,
            block_count=int(len(keys) + 64), device=o3c.Device("CPU:0")), f"the grid of {len(keys):,} blocks", need_b)
        buf, _ = _o3d_memory(lambda: vbg.hashmap().activate(o3c.Tensor(np.ascontiguousarray(keys, np.int32))),
                             f"the grid of {len(keys):,} blocks", need_b)
        idx = buf.cpu().numpy().astype(np.int64)
        tsdf, weight, color = (vbg.attribute(a).numpy() for a in ("tsdf", "weight", "color"))
        need = ("tsdf", "wsum", "m2", "nobs", "nlook", "mxc", "hnear", "snh2")
        if self.opposite_mm is not None:
            need += _OPP_CHANNELS
        step = max(1, int(MESH_PIECE_BRICKS))

        def pieces():
            for b0 in range(0, n, step):
                b1 = min(n, b0 + step)
                if sel is None:
                    yield slice(b0, b1), self._download(b0, b1, need)
                    continue
                p0, p1 = (int(p) for p in np.searchsorted(sel, (b0, b1)))
                if p1 > p0:  # the chosen ones of these (on the graphics card: the piece read, as above, then picked)
                    m = sel[p0:p1]
                    if self.dev is None:
                        yield slice(p0, p1), {c: self._bufs[c].reshape(-1, BRICK, BRICK, BRICK)[m] for c in need}
                    else:
                        yield slice(p0, p1), {c: a[m - b0] for c, a in self._download(b0, b1, need).items()}
            for r0 in range(0, len(rows), step):
                r = rows[r0:r0 + step]
                if sel is None:
                    yield slice(n + r0, n + r0 + len(r)), {c: self._rows_channel(r, c).reshape(-1, BRICK, BRICK, BRICK)
                                                           for c in need}
                    continue
                p0, p1 = (int(p) for p in np.searchsorted(sel, (n + r0, n + r0 + len(r))))
                if p1 > p0:
                    rr = rows[sel[p0:p1] - n]
                    yield slice(p0, p1), {c: self._rows_channel(rr, c).reshape(-1, BRICK, BRICK, BRICK) for c in need}

        for at, ch in pieces():
            sig = voxel_sigma(ch["wsum"], ch["m2"], ch["nobs"], ch["nlook"], ch["mxc"], ch["hnear"], ch["snh2"],
                              voxel_mm=self.voxel_mm)
            i = idx[at]
            tsdf[i] = np.clip(self.fused_tsdf(ch) / np.float32(self.trunc_mm), -1.0, 1.0)[..., None]
            weight[i] = ch["nobs"][..., None]
            color[i] = np.stack([sig, ch["nlook"], ch["wsum"]], axis=-1)
        return vbg

    def opposite_share(self, ch: dict[str, np.ndarray]) -> np.ndarray:
        """Per voxel, ``f``: the share of its observations that pair up as one that saw it in front
        of its surface and one that saw it deeper than ``opposite_mm`` behind a surface that
        faces the other way (module docstring, "Seen from opposite sides"); 0 without the rule."""
        if self.opposite_mm is None:
            return np.zeros(ch["tsdf"].shape, np.float32)
        n = ch["nobs"] + np.float32(self.opposite_prior)
        # the observations the second mean counted in full
        full2 = (ch["w2"] - np.float32(BACK_WEIGHT) * ch["nobs"]) / np.float32(1.0 - BACK_WEIGHT)
        deep = np.clip(ch["nobs"] - full2, 0.0, None)
        pairs = np.minimum(ch["npos"], deep)
        # pairs of observations of surfaces that face opposite ways: they add up in D, one surface's cancel
        D = np.sqrt(ch["dx"] ** 2 + ch["dy"] ** 2 + ch["dz"] ** 2)
        pairs = np.clip(0.5 * (D - np.abs(ch["npos"] - deep)), 0.0, pairs)
        return (pairs / np.maximum(n, np.float32(1.0))).astype(np.float32)

    def fused_tsdf(self, ch: dict[str, np.ndarray]) -> np.ndarray:
        """The value (mm) each voxel gives the mesh: ``tsdf``, or with ``opposite_mm`` its blend
        with the second mean where the voxel is seen from opposite sides."""
        if self.opposite_mm is None:
            return ch["tsdf"]
        lo, hi = self.opposite_shares
        al = np.clip((self.opposite_share(ch) - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0).astype(np.float32)
        return ch["tsdf"] + al * (ch["t2"] - ch["tsdf"])

    def _threshold(self, weight_threshold: float | None) -> float:
        thr = 3.0 if weight_threshold is None else float(weight_threshold)
        # as MarkerlessTracker: Open3D keeps voxels whose weight is strictly above the threshold
        return float(min(thr, max(self.n_integrated - 1, 0)))

    def extract_mesh(self, weight_threshold: float | None = None, with_sigma: bool = False,
                     with_looks: bool = False, ordered: bool = True) -> tuple:
        """Marching-cubes mesh ``(V (N,3) mm, F (M,3) int64, N (N,3))``, plus ``sigma`` (N,) mm per
        vertex with ``with_sigma``: the voxels' sigma and the mesh's own terms (:func:`mesh_sigma_terms`),
        plus ``looks`` (N,) float32 with ``with_looks``: each vertex's count of independent looks
        (``nlook``, interpolated by marching cubes from the voxels as the sigma is; asking for it
        changes nothing else). ``ordered`` (default): in the fixed order of
        :func:`ohs.mesh.order.order_mesh`; False: Open3D's own order, unsorted (a mesh only drawn).

        A model whose grid does not fit in the free memory is meshed in parts (module docstring, "Meshing"), which
        give the same mesh; when not even a part fits, or Open3D has no memory, :class:`MemoryError` saying what was
        needed and what was free (never an empty mesh)."""
        empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3)))
        extra = (np.zeros(0, np.float32),) * (int(with_sigma) + int(with_looks))
        raw = self._marching_cubes(self._threshold(weight_threshold), tell=ordered) if self.n_integrated else None
        if raw is None:
            return (*empty, *extra)
        V, F, N, C = raw
        del raw
        if ordered:
            from ohs.mesh.order import order_mesh

            # Open3D lists the same mesh in another order on every call: put it in one fixed order (the
            # colour channels are sort keys whether asked for or not, so asking changes nothing else)
            V, F, N, C = order_mesh(V, F, N, C)
        if not (with_sigma or with_looks):
            return V, F, N
        out: tuple = (V, F, N)
        if with_sigma:
            s = (C[:, 0] * np.float32(255.0)).astype(np.float64)
            out += (np.sqrt(s * s + mesh_sigma_terms(V, F, N, voxel_mm=self.voxel_mm)).astype(np.float32),)
        if with_looks:
            out += ((C[:, 1] * np.float32(255.0)).astype(np.float32),)
        return out

    def extract_points(self, weight_threshold: float | None = None, with_sigma: bool = False) -> tuple:
        """Zero-crossing points ``(P (N,3) mm, N (N,3))``, plus ``sigma`` (N,) mm with ``with_sigma``
        (the voxels' sigma only: points have no mesh to take curvature and border from). In parts as
        :meth:`extract_mesh` when the grid does not fit (the same points, in another order)."""
        import open3d as o3d
        import open3d.core as o3c

        empty = (np.zeros((0, 3)), np.zeros((0, 3)))
        thr = self._threshold(weight_threshold)
        budget = self._mesh_plan() if self.n_integrated else None
        if budget is None:
            try:
                vbg = self.to_open3d(o3d, o3c) if self.n_integrated else None
                pcd = None if vbg is None else _o3d_memory(lambda: vbg.extract_point_cloud(weight_threshold=thr),
                                                           "the points", self._mesh_bytes())
                if pcd is None or pcd.is_empty():
                    return (*empty, np.zeros(0, np.float32)) if with_sigma else empty
                P = pcd.point.positions.cpu().numpy().astype(np.float64)
                N = pcd.point.normals.cpu().numpy().astype(np.float64)
                S = (pcd.point.colors.cpu().numpy()[:, 0] * np.float32(255.0)).astype(np.float32) if with_sigma else None
            except MemoryError as e:
                budget = self._mesh_plan(after=e)
                vbg = pcd = None
        if budget is not None:
            parts = []
            for _, _, _, _, P_, N_, C_ in self._parts(o3d, o3c, budget, thr, points=True):
                parts.append((P_, N_, C_[:, 0].copy()))
            if not parts:
                return (*empty, np.zeros(0, np.float32)) if with_sigma else empty
            P = np.concatenate([p[0] for p in parts]).astype(np.float64)
            N = np.concatenate([p[1] for p in parts]).astype(np.float64)
            S = (np.concatenate([p[2] for p in parts]) * np.float32(255.0)).astype(np.float32) if with_sigma else None
        if not with_sigma:
            return P, N
        return P, N, S

    # ------------------------------------------------------------------ meshing in parts (module docstring, "Meshing")
    def _mesh_bytes(self, n: int | None = None) -> int:
        """What meshing ``n`` bricks at once needs (bytes; default the whole model)."""
        if n is None:
            n = self.n_bricks + len(self._h_enc)
        return int(n) * MESH_BYTES_PER_BRICK + MESH_SPARE_BYTES

    def _mesh_plan(self, after: MemoryError | None = None) -> int | None:
        """``None``: the whole model at once, as always: a model of at most ``MESH_WHOLE_MAX_BRICKS`` bricks whose own
        grid (``MESH_BYTES_PER_BRICK`` a brick) fits in the free memory, or when the free memory is not known, and a
        model without bricks (the empty mesh). Else the most bricks a part may have: of what is free beyond
        ``MESH_SPARE_BYTES`` and the joined mesh of the whole model (``MESH_JOIN_BYTES_PER_BRICK``), half for a
        part's grid and half for its mesh, at most ``MESH_MAX_PART_BRICKS`` (also the part when the free memory is
        not known). ``after``: the whole model at once just failed for lack of memory: parts in any case.
        :class:`MemoryError` when not even a part of ``MESH_MIN_PART_BRICKS`` fits, for a model at or under the line only
        after its whole grid failed (before, it is tried as always)."""
        total = self.n_bricks + len(self._h_enc)
        over = total > MESH_WHOLE_MAX_BRICKS  # never the whole grid above what it is known to work at
        free = available_bytes()
        if after is None and (total == 0 or (not over and (free is None or free >= total * MESH_BYTES_PER_BRICK))):
            return None
        # chosen by size: said at debug level (a live snapshot of a large model comes here every time); after a
        # failure of the whole grid: a warning
        say = log.debug if after is None else log.warning
        if free is None:
            say("confidence TSDF: the mesh is made in parts (%d blocks)%s", total,
                "" if after is None else f" after: {after}")
            return int(MESH_MAX_PART_BRICKS)
        joined = total * MESH_JOIN_BYTES_PER_BRICK
        budget = min(int(MESH_MAX_PART_BRICKS), int((free - MESH_SPARE_BYTES - joined) // (2 * MESH_BYTES_PER_BRICK)))
        if budget < MESH_MIN_PART_BRICKS and after is None and not over:
            # no part can be planned, but the old code would have tried the whole grid (the page file may hold it):
            # it still does; if that fails, the MemoryError below (after=...)
            return None
        if budget < MESH_MIN_PART_BRICKS:
            need = MESH_SPARE_BYTES + joined + 2 * MESH_MIN_PART_BRICKS * MESH_BYTES_PER_BRICK
            raise MemoryError(f"making the mesh needs at least {need / 2**30:.1f} GB of free memory (its model has "
                              f"{total:,} blocks, {total * MESH_BYTES_PER_BRICK / 2**30:.1f} GB at once); "
                              f"{free / 2**30:.1f} GB is free")
        say("confidence TSDF: the mesh is made in parts (%d blocks, %.1f GB at once, %.1f GB free)%s",
            total, total * MESH_BYTES_PER_BRICK / 2 ** 30, free / 2 ** 30, "" if after is None else f" after: {after}")
        return budget

    def _marching_cubes(self, thr: float, tell: bool = False) -> tuple | None:
        """``(V float64, F int64, N float64, C float32)`` of Open3D's marching cubes in its own order (C: the colour,
        ``(sigma, looks, weight sum) / 255``), or None when there is no surface: of the whole grid when it fits
        (:meth:`_mesh_plan`), else in parts (:meth:`_parts`, joined: the same mesh). ``tell``: a mesh made in parts is
        said in the log at INFO (the final mesh; a live snapshot stays silent)."""
        import open3d as o3d
        import open3d.core as o3c

        budget = self._mesh_plan()
        if budget is None:
            try:
                free = available_bytes()
                log.debug("confidence TSDF: meshing %d blocks at once (about %.1f GB; %s free)",
                         self.n_bricks + len(self._h_enc), self._mesh_bytes() / 2 ** 30,
                         "not known" if free is None else f"{free / 2 ** 30:.1f} GB")
                vbg = self.to_open3d(o3d, o3c)
                if vbg is None:
                    return None
                mesh = _o3d_memory(lambda: vbg.extract_triangle_mesh(weight_threshold=thr), "the marching cubes",
                                   self._mesh_bytes())
                del vbg  # let the grid go before the mesh is worked on
                if len(mesh.vertex.positions) == 0:
                    return None
                return (mesh.vertex.positions.cpu().numpy().astype(np.float64),
                        mesh.triangle.indices.cpu().numpy().astype(np.int64),
                        mesh.vertex.normals.cpu().numpy().astype(np.float64), mesh.vertex.colors.cpu().numpy())
            except MemoryError as e:  # the estimate was short: the grid and what was made of it are gone again
                vbg = mesh = None
                e.__traceback__ = None  # its frames would hold the failed grid while a new error is passed on
                budget = self._mesh_plan(after=e)
        parts = list(self._parts(o3d, o3c, budget, thr, tell=tell))
        if not parts:
            return None
        return _join_parts(parts)

    def _parts(self, o3d: Any, o3c: Any, budget: int, thr: float, points: bool = False, tell: bool = False):
        """Each part's surface (module docstring, "Meshing"): ``(V f32, F int64, joint, keys, P, N, C)``. Meshes:
        ``V`` / ``N`` / ``C`` of the vertices its own triangles ``F`` use (``P`` is ``V``), ``joint`` those another
        part may share and ``keys`` their identity (:func:`_part_mesh`). Points (``points``): ``P`` / ``N`` / ``C``
        of the points in its own box, the rest None."""
        n = self.n_bricks
        rows = self._host_live_rows()
        keys = np.concatenate([self._keys[:n], self._row_keys(rows)]).astype(np.int64)
        boxes = _mesh_boxes(keys, budget)
        (log.info if tell else log.debug)("confidence TSDF: meshing %d blocks in %d parts of at most %d", len(keys),
                                          len(boxes), max(len(b[2]) for b in boxes))
        del keys
        vs = float(self.voxel_mm)
        for lo, hi, sel in boxes:
            free = available_bytes()
            need = self._mesh_bytes(len(sel))
            if free is not None and free < need:
                raise MemoryError(f"making the mesh in parts: the next part ({len(sel):,} blocks) needs "
                                  f"{need / 2**30:.1f} GB of free memory; {free / 2**30:.1f} GB is free")
            vbg = self.to_open3d(o3d, o3c, sel)
            if points:
                pcd = _o3d_memory(lambda g=vbg: g.extract_point_cloud(weight_threshold=thr), "the points", need)
                del vbg
                if pcd.is_empty():
                    continue
                P = pcd.point.positions.cpu().numpy().copy()
                own = np.all((P >= lo * (BRICK * vs)) & (P < hi * (BRICK * vs)), axis=1)
                got = (None, None, None, None, P[own], pcd.point.normals.cpu().numpy()[own],
                       pcd.point.colors.cpu().numpy()[own]) if own.any() else None
                del pcd, P, own  # this part's Open3D objects and arrays go before the next part's grid is made
                if got is not None:
                    yield got
                continue
            mesh = _o3d_memory(lambda g=vbg: g.extract_triangle_mesh(weight_threshold=thr), "the marching cubes", need)
            del vbg
            if len(mesh.vertex.positions) == 0:
                continue
            V = mesh.vertex.positions.cpu().numpy().copy()
            F = mesh.triangle.indices.cpu().numpy().astype(np.int64)
            N = mesh.vertex.normals.cpu().numpy().copy()
            C = mesh.vertex.colors.cpu().numpy().copy()
            del mesh
            got = _part_mesh(V, F, N, C, lo * (BRICK * vs), hi * (BRICK * vs), vs)
            del V, F, N, C  # this part's whole mesh goes before the next part's grid is made (its own part is kept)
            if got is not None:
                yield got

    def close(self) -> None:
        """Release the GPU buffers (the volume is unusable afterwards)."""
        self._wait()
        self._release_storage()
        self._clear_host()  # and the bricks in the computer's memory
        if getattr(self, "_stage", None) is not None:
            for bb in self._stage:
                bb.release()
            self._stage = None
        if self.dev is not None and self._img_bufs is not None:
            for bb in self._img_bufs[1:]:
                bb.release()
            self._img_bufs = None
        if getattr(self, "_seen_buf", None) is not None:
            self._seen_buf[1].release()
            self._seen_buf = None
        for bb in (getattr(self, "_slot_buf", None), getattr(self, "_key_buf", None)):
            if bb is not None:
                bb.release()
        self._slot_buf = self._key_buf = None
        self._release_bsearch()
        if getattr(self, "_canary", None) is not None:
            self._canary.release()
            self._canary = None
