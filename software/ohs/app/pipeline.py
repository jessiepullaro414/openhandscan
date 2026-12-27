"""Per-frame processing: raw stereo frame -> rectified pair, depth, laser points, pose, fusion.

:class:`FramePipeline` is the one place where the vision, tracking and fusion modules are wired
together. Live scanning runs it at ``scale=0.5`` for feedback, and offline processing
(:mod:`ohs.app.process`) at ``scale=1.0``. Per frame (:meth:`FramePipeline.process`):

1. **Rectify** the raw pair (:class:`~ohs.vision.rectify.Rectifier` at ``scale``). From here on
   everything is in frame C at that scale (``K = rectifier.K``).
2. **Depth** (:class:`~ohs.vision.depth.DepthEstimator`, stereo matching on the dot pattern),
   computed when the mode needs it: always in markerless mode, and in marker mode when
   ``integrate_depth``. ``DepthParams.backend`` picks the matcher: GPU census SGM
   (:mod:`ohs.vision.depth_gpu`, OpenCL) or CPU SGBM; the default ``"auto"`` uses the GPU when
   :func:`ohs.compute.get_device` finds one.
3. **Laser lines**, extracted once per image (left and right) and triangulated on the calibrated
   planes with the right-image stereo check (:func:`~ohs.vision.laser.laser_points` with
   ``lines_left`` / ``lines_right``) and the check against the frame's dense depth and its sigma
   (:func:`~ohs.vision.laser.depth_check`; :attr:`FramePipeline.laser_rejected` counts the
   points it drops, per line). Every calibrated plane whose name is a laser line is used; with
   two planes of a family (four lasers) the extraction looks for two lines of it
   (``LaserParams.lines_per_family``, set from the planes) and ``laser_points`` decides which
   plane each point is on. A plane's family is the way its line runs in the picture, from the
   plane (:func:`~ohs.vision.laser.plane_family`), not its name. A sheet that cannot measure depth
   (it passes nearly through a camera centre: :func:`~ohs.vision.laser.measuring_planes`) is left
   out of the points, said once in the log and kept in :attr:`FramePipeline.planes_left_out` (the
   report's ``lasers.left_out``); its line still counts for how many lines the extraction looks for.
4. **Pose**.

   * ``"markerless"``: :class:`~ohs.track.markerless.MarkerlessTracker` frame-to-model ICP. The
     gyro rotation since the previous processed frame
     (:class:`~ohs.track.imu_prior.GyroPredictor`) is passed as ``R_prior`` only when the IMU
     buffer covers that interval, and the frame time ``t`` is always passed. See *tracking
     model* below.
   * ``"markers"``: :class:`~ohs.track.markers.MarkerTracker` gives the pose; on success the
     depth is fused with ``MarkerlessTracker.integrate(depth, None, T_wc, t=t)``.
5. **Laser cloud**: the validated laser points are added to the
   :class:`~ohs.track.fusion.LaserCloud` with the frame pose, only when tracking succeeded.

**Tracking model** (markerless). Stereo depth carries an error pattern that is fixed to the
*camera*: the projected dots sit at nearly the same image positions in every frame, so the
dot-scale disparity errors (SGBM: std ~0.3 px in simulation, frame-to-frame correlation ~0.4) repeat.
A TSDF built from such depth keeps the pattern, and frame-to-model ICP then locks onto it: large
flat areas (a table, a panel) pull the estimate toward the previous pose. In simulation this
drifted 20 deg / 55 mm over 36 frames on the sphere scene (ground-truth depth: 0.08 deg /
0.2 mm). The pipeline therefore tracks against a *separate* tracking TSDF fed with a filtered
depth map (:func:`tracking_depth`: edge-aware normalised Gaussian smoothing of ``sigma`` ~6 px at
1280 px width, validity eroded by 2 sigma so that no camera-fixed border artefact remains),
at ``track_voxel_mm`` (2 mm), with a gyro prior of 0.02 deg per frame (the calibrated gyro is
good to ~0.01 deg per frame). The raw depth is fused at the tracked poses into the
reconstruction TSDF (``fusion``, 1 mm at full resolution), which is what :meth:`mesh` returns.
Simulated result: 0.07 deg / 0.3 mm on the same 36 frames (VALIDATION.md).
``track_filter_px=0`` restores single-model tracking on the raw depth.

The filter runs at the *tracking resolution* ``track_size`` = ``fusion.raycast_scale`` of the
processed image (640x400 at full quality, the resolution the model is ray cast at): only its
edge test runs on the full-resolution pixels; smoothing and erosion run at ``track_size`` with
sigma and radius scaled, and the smooth result is upsampled back for the tracker, which is
unchanged (integration and ICP sampling at the processed resolution). See :func:`tracking_depth`.
With a GPU the filter runs there (:class:`ohs.track.filter_gpu.TrackingFilterGpu`, the same map).

**Detailed parts.** The filter erodes around every depth step, so a detailed part (a carburetor,
a machined bracket) loses most of its depth, and what is left (often the bench) can't hold the
scanner's sideways motion. Each ICP measures how well its input holds the weakest translation
(``info["trans_strength"]``; :mod:`ohs.track.markerless`, "Detailed parts"). During the first
``DETAIL_PROBE_FRAMES`` frames of a scan a second tracker runs on :func:`with_raw_depth`, the
filtered depth plus the raw depth wherever the filter dropped a pixel. If the filtered depth can't
hold the pose (``DETAIL_PROBE_STRENGTH``), that tracker, consistent from the first frame on, takes
over for the whole scan (``tracker.detail_mode``); otherwise it is dropped. A frame that fails a
gate tries :func:`with_raw_depth` before it is lost.

Switching later, or frame by frame, was much worse on the simulator: the part goes into the model
at poses that had already slid, and the filter's leftover fragments of it look well held once it
is there but are biased (``VALIDATION.md``, "Large and detailed parts"). Smooth parts (the sphere,
the car panel, the door trim) never switch. A scan that starts on a smooth part and only later
reaches a detailed one stays on the filtered depth. On the processor path at full resolution the second tracker
registers a frame its young model would lose once more on easier terms (:mod:`ohs.track.markerless`, "A patchy
start"): without the dot pattern the scan lives on it from its second frame.

**The scan's start** (``PipelineParams.start_frames``, ``start_sweeps``, ``start_predict``, ``start_first``,
``start_together``, ``start_detail``; ENGINE_PLAN X4b; off unless set). The first frame of a scan is registered
against a model made of one frame from a prediction of zero motion, and on the simulator it landed 1 to 8 mm off
on every scene with a table; the next frames are registered against a model that holds that error, and keep it (the
dark bracket's whole 3.9 mm). With ``start_frames`` = k > 1 the first k frames are tracked as before (their poses are what a live
view shows meanwhile) but held back: nothing of them is fused into the mesh's model and their laser points wait.
After the k-th (or a frame that fails, or when the scan is read: :meth:`FramePipeline.finish_start`) each frame is
registered again (:meth:`~ohs.track.markerless.MarkerlessTracker.register`) against a tracking model of all the
others at their poses, in ``start_sweeps`` rounds, from its own pose or (``start_predict`` "fit") from a fit in
time of the others' positions (a quadratic), its rotation held as the gyro's; with ``start_first`` the first frame
too, the world then put back at its camera. In a round the frames are registered one after the other, each against
the others' newest poses; with ``start_together`` all against the others' poses from before the round, and then
moved together. Every registration on the simulator's brackets lands about 0.2 mm off the others in the same
direction (along the table, where the translation is weakly held); one after the other, the frames registered later
take that bias on top of the earlier ones' and frames 1 to k-1 end up off frame 0 (the speckled bracket 0.45 mm,
then held by the rest of the scan); together, a bias all of them share moves them alike and is gone when the world
is put back at frame 0's camera. The tracking model is then made again from the k frames at those poses
(:meth:`~ohs.track.markerless.MarkerlessTracker.restart`, which also carries the last step into the next
prediction), the frames are fused into the mesh's model and their laser points added, and
:meth:`FramePipeline.trajectory` gives their new poses. With ``start_detail`` "window" the detail probe (above)
runs over the whole start and decides once at its end, on the median ``trans_strength`` of the filtered depth's
frames (or a frame only the raw depth held), instead of at the first weak frame, which is usually the first one,
judged on a model of one frame. :attr:`FramePipeline.start_report` says what the start did. The GPU tracking
model only: on the Open3D model (no GPU) the same start ("fit", ``start_first``) took an 8-frame test recording
108 mm off, so there the settings are not used and the results are as before.

From the CPU matcher (SGBM) the raw depth added this way leaves out every pixel within
``DETAIL_HOLE_PX_1280`` = 6 px (at 1280 px width, scaled with the width) of a pixel without depth
(:func:`without_hole_borders`). SGBM's depth next to its holes is biased (on the simulated bracket
+0.3 to +0.5 mm within 6 px, +0.19 mm farther in), and its holes lie where the projected dots leave
gaps, which move with the scanner: a camera-fixed error that pulled each frame towards the previous
pose. The tracker turned 6.5 % less than the scanner every frame and the 90-frame bracket ended
3.6 deg and 9.4 mm off; with the rule 0.58 deg and 0.95 mm (``MAINTENANCE_PLAN.md`` F13). When the CPU
matcher averages the pair with the pair upside down (``DepthParams.flip_average``, on by default on the CPU
path at full resolution since 2026-11-20, "The CPU path's defaults" below; most of
that bias was SGBM's paths coming only from above, :mod:`ohs.vision.depth`) the bias is confined to 2 px of
a hole, and ``DETAIL_HOLE_PX_FLIP_1280`` = 2 px are left out instead (``MAINTENANCE_PLAN.md`` F14). The GPU
matcher's depth has no such bias (its depth is used as it is). The mesh model fuses the whole depth.

**The CPU path's defaults** (since 2026-11-20; ``MAINTENANCE_PLAN.md`` F14, the owner's decision D7).
Without a GPU, a scan of a dark or plain part slid tens to hundreds of mm, and the matcher read 0.08 px too
far. When the depth comes from the CPU matcher and the tracking model is Open3D's (a separate tracking
model, markerless mode), three settings left ``None`` are filled in here:

* ``DepthParams.flip_average`` on (:mod:`ohs.vision.depth`, "Paths from above only"), with
  ``DETAIL_HOLE_PX_FLIP_1280`` = 2 px for detail mode;
* the velocity guard, ``FusionParams.velocity_max_accel`` = ``VELOCITY_MAX_ACCEL`` (2 m/s^2;
  :mod:`ohs.track.markerless`, "The velocity guard");
* ``FusionParams.raycast_weight_threshold`` = 8 (``CPU_RAYCAST_WEIGHT_THRESHOLD``; 3 before).

The flip average and the weight threshold apply from an effective scale of ``CPU_DEFAULTS_MIN_SCALE`` = 0.75
on (960 px wide and more, the boundary of the full-resolution SGBM settings): at 640 x 400 the matcher's
bias is 0.01 px, so the flip would double its time for nothing, and the weight threshold 8 made the 8-frame
half-resolution recording a little worse. The guard applies at every size (on that recording it never
acts). Each stays an option: ``flip_average=False``, ``velocity_max_accel=0`` and an explicit
``raycast_weight_threshold`` keep what is set. Elsewhere (the GPU path, a GPU matcher with the Open3D
model, the single-model tracking of ``track_filter_px=0``, marker mode, fusing at given poses with
``tracking=False``) the ``None`` settings become what
they were before (no flip, no guard, 3), so those results are as before. A report shows what was on in
``params.depth.flip_average`` and ``params.fusion`` (``velocity_max_accel``, ``raycast_weight_threshold``).
When the GPU matcher fails mid-scan, the scan goes on with what this table gives the combination it is then in,
for the settings left ``None``: with the Open3D tracking model the CPU path's (the flip from the failing frame on,
the 2 px rule, the guard, the threshold 8), with the GPU tracking model the GPU path's, so nothing changes; the
report's fallback entry says which (``defaults``, ``changed``; ``params`` keep what the scan started with).
On the simulated scans (true calibration, last frame) the bracket went from 0.95 to 0.20 mm, the dark
bracket from 167 to 42 mm and from 249 to 0.9 mm (two seeds), the speckled one from 23 to 5.4 mm, the
0.5 mm plates from 36 and 50 to 5.7 mm, and the laser lines from 0.06-0.14 to under 0.02 mm off the mesh.

**Model backends.** The tracking model may live on the GPU
(:class:`~ohs.track.volume_gpu.GpuTsdfVolume`, a rolling cube): it takes
``fusion.model_backend`` (default ``"auto"``: the GPU when :func:`ohs.compute.get_device` finds
one); the single model of ``track_filter_px=0`` uses Open3D. :attr:`FramePipeline.model_backend`
says which backend tracks (``"gpu"`` / ``"open3d"``), :attr:`FramePipeline.model_device` where.
On the GPU the tracking model truncates at ``TRACK_GPU_TRUNC_MULT`` = 2 voxels (4 mm), on Open3D
at ``fusion.trunc_mult`` = 4 voxels (8 mm). A TSDF writes "inside" as far as its truncation behind
every surface it sees, so with 8 mm a wall thinner than that swells once its far side is seen (a
4 mm wall by 0.8 mm a side); frames registered to the swollen model put the cameras 0.3-0.5 % too
far out, and the mesh came out about 0.3 mm too fat. The Open3D model keeps 8 mm because it
tracks worse on stereo depth with less (``VALIDATION.md``, "Where a tracked scan's shape errors
come from"). The GPU model also stops writing through thin walls and past edges once it knows a
place: a voxel that was integrated 4 times takes nothing more from views that see it more than
``TRACK_GPU_BACK_VOXELS`` = 1 voxel (2 mm) behind another surface, at right angles to it
(:mod:`ohs.track.volume_gpu`, "The band behind the surface"). On the simulated bracket that took a
tracked scan from 16 % to 13 % more than 0.3 mm off and its mean offset from +0.12 to +0.01 mm
(``VALIDATION.md``, "Thin walls with tracking"). ``fusion.gpu_back_voxels`` replaces the 1; a value
of ``gpu_trunc_mult`` or more turns the rule off.

**Reconstruction model** (``PipelineParams.recon``; it keeps the whole scan and makes the mesh).
``"auto"`` (default) is :class:`~ohs.track.recon_tsdf.ConfidenceTsdf` on the GPU when there is
one, else Open3D's TSDF; ``"confidence"`` forces the confidence TSDF (numpy without a GPU, about
0.5 s a frame); ``"open3d"`` forces Open3D. The confidence TSDF averages like Open3D (its mesh is
Open3D's, vertex for vertex) and also keeps each voxel's uncertainty: each frame's depth comes
with its sigma (:meth:`~ohs.vision.depth.DepthEstimator.compute_with_sigma`), and
:meth:`mesh_with_sigma` gives each vertex its standard deviation in mm, which the PLY carries as
``quality``. :attr:`FramePipeline.recon_status` says which model makes the mesh, in plain words.
Weighting frames by 1/sigma^2 instead of averaging made the mesh worse (VALIDATION.md "Depth
confidence"), so the sigmas only measure.

**Thin walls** (``PipelineParams.thin_walls``). A TSDF marks the space behind every surface it sees
as inside, 4 voxels deep in the mesh model, so the two sides of a wall thinner than that write
through it and the wall swells, and so do faces next to a convex edge. With the short band behind
the surface (:mod:`ohs.track.recon_tsdf`, "The band behind the surface") the mesh model takes an
observation in full only 2 voxels deep, and 1 voxel deep where it is seen from opposite sides
("Seen from opposite sides" there; :attr:`FramePipeline.opposite_mm`). ``"auto"`` (the default) turns it on in a markerless scan
and leaves marker mode as it was: there the frames disagree by about 0.9 mm, and the whole band is
what averages them. ``"on"`` and ``"off"`` force it. Only the confidence TSDF has the rule, so a
mesh made by Open3D's model (no GPU, or ``recon="open3d"``) is as before whatever is set;
:attr:`FramePipeline.thin_walls_mm` says what the mesh model uses. On the simulated bracket the
share of a tracked scan more than 0.3 mm off fell from 20 % to 16.5 % and a 2 mm flange read 3.0
instead of 3.4 mm, with 11-29 % more pinholes in the raw mesh (``VALIDATION.md``, "A band that is
short only behind the surface"); seen from opposite sides, a tracked 2 mm flange then read
2.26-2.61 instead of 2.72-2.98 mm, with the same pinholes (``VALIDATION.md``, "Thin walls seen
from opposite sides").

**Frames in turn** (:mod:`ohs.app.process`, "Frames in turn"). In a recording whose dots and laser lines are lit
in turn, a frame with the dots only goes through :meth:`FramePipeline.process` with ``lasers=False``: no laser line
is looked for (it has none, and could only find false ones), everything else is as always. A frame with the laser
lines only goes through :meth:`FramePipeline.laser_frame`: its lines are found and triangulated as in ``process``,
with the stereo check but without the depth check (it has no depth of its own), and nothing is tracked or fused; the
caller places its pose between the dot frames beside it and adds its points with
:meth:`FramePipeline.add_laser_frame`. Neither changes anything for a frame that holds both lights.

**The live picture start** (:meth:`FramePipeline.enable_picture_start`; :mod:`ohs.track.picture_start`; a live
session with ``[live] picture_start``, off by default; Make mesh never). As soon as a frame's left picture is rectified,
a step on one worker thread follows corners from the last picture the scan's tracker accepted into it, while the
matcher makes the depth; just before the tracker runs it is collected (at most ``wait_ms`` waited) and, when it passed
its gates, its pose replaces the tracker's prediction as the start (``info["start"]`` ``"picture"``; else
``"prediction"`` and ``info["picture_start_why"]``); the frame's wait for it is ``timings_ms["picture_start_wait"]``
(part of ``track``). The reference's depth is the matcher's map of the accepted frame.
Only the scan's tracker gets it (not the detail probe); gates and rules are as without it. Off, nothing runs.

**Near depth** (``PipelineParams.near_depth``; :mod:`ohs.vision.near_depth`; owner's scan 14, 2026-12-16). The matcher
searches ``DepthParams.min_depth_mm`` (150 mm) and beyond. A quarter-size check on every frame (a few ms on the
processor) finds the share of the view nearer than that; on a frame where it is real (with a small hysteresis from the
frame before, forgotten at :meth:`FramePipeline.reset`, :meth:`~FramePipeline.mark_lost`,
:meth:`~FramePipeline.forget_near` and after an untracked frame, which a pass at given poses never sees: it forgets after
a selected frame without a pose, so both passes switch each frame alike) the frame's depth comes from the same matcher searching down to the near limit
``2 f B / W`` (104 mm on the owner's scanner; the check counts textured pixels only, so a plain wall or a laser line
on it never switches it on): a second estimator with only ``min_depth_mm`` changed, made at the first such frame (on the graphics card about ``W H (2 ND + 64)`` bytes more, 1.1 GB at 1280x800 with 512 disparities); its
sigma and hole factor are its own. Both models take depth down to the near limit; the tracking models' ray cast starts
there on such frames only (and while the scan's start, if one of its frames was, is registered again), on every other
frame where it starts without this, and the GPU volume is centred as without it: a scan the check never switches on is
tracked and fused exactly as with ``"off"`` (near6). The check searches out to the matcher's far end, so a part
farther than twice the cut has its true match in range. Every other frame's depth is made exactly as without this.
Nothing is merged. When the wide matcher cannot be made or fails on the graphics card, the frames keep the ordinary
depth (logged once; :meth:`near_report`); :meth:`~FramePipeline.free_near` gives its
memory back after a pass's last frame. With a depth begun ahead the check runs before the
job starts, on the next frame, so that the job runs on the matcher that frame needs. A depth kept between passes is
kept under a key that names the wide search. ``"auto"`` is on in a markerless pipeline (tracked or fused at given
poses) whose near limit is the default; positioning on targets (``ohs.app.process`` mode ``"dots"``) turns it off.
``FrameResult.extra["near"]`` (share, wide or not) and ``timings_ms["near_check"]`` say what it did and cost. On scan
14 the part came nearer than 150 mm, dropped out of the depth, and the tracker slid along the cloth and lost the scan
for good; with the matcher searching from about 100 mm the same replay tracked every frame.

**Feature odometry** (ENGINE_PLAN X4i; :mod:`ohs.track.feature_odometry`; ``PipelineParams.feature_odometry``,
off by default: off, none of this runs, not even the dormant checks). Without the dot pattern, in a dim room,
the filtered depth can cover so little of the picture that ICP loses the scan for good. The pictures' own detail
can then follow the scanner. The odometry is dormant on a scan ICP holds: it is not even made, a frame pays two
comparisons, and nothing of the scan changes. It wakes on a frame ICP accepted on the tracker's small border
(``info["sparse_model"]``) or on a frame ICP failed whose depth covers less than ``FEATURES_WAKE_VALID`` of the
picture, as did the last tracked frame's (one frame without depth on a dense scan is no sparse scan; and the dots
move with the scanner: on a dotted scan the odometry would follow them). "Depth" is always the map the tracker
tracks on in its current mode: the filtered depth, or in detail mode the raw-depth map (:func:`with_raw_depth`, its
line ``FEATURES_WAKE_VALID_DETAIL``). It
starts at that frame or, when ICP failed, at the last tracked frame (kept while dormant: the rectified pair, its
laser lines and its pose). Awake, every frame goes through it with the gyro increment the tracker gets and the
frame's laser lines as its laser mask (the frame waits for its left lines). ICP stays in charge: a frame ICP tracked
corrects the odometry (``set_pose``, only when the two are more than ``FEATURES_RESYNC_MM`` or
``FEATURES_RESYNC_DEG`` apart). On a frame ICP failed, the odometry's pose is taken, ``info["source"] =
"features"``, when its quality is at least ``FEATURES_MIN_QUALITY``, for a tracked step (not a relocalisation), on a
frame whose own depth is under that line (depth ICP rejected is evidence against the pose) and within
``FEATURES_RUN_FRAMES`` frames and ``FEATURES_RUN_MM`` of path since the last ICP pose; otherwise the frame is lost
as before. The hook never registers or fuses: a "features" pose is fused nowhere (not here, not by the session's
rewind, not by a later stage: ``features_frames.csv``, :mod:`ohs.app.process`); the tracker keeps its model and its
own last pose (with its widening search), and goes on from there when the odometry gives up; only the frame's laser
points are added at that pose (``features_laser_points``; the report warns). Every other tracked markerless frame is
``"icp"``; :attr:`FramePipeline.pose_sources` counts them. After ``FEATURES_SLEEP_AFTER`` frames in a row that ICP
tracked on the full border it is dormant again. An error of one of the odometry's own calls switches it off for the
scan, ICP's result unchanged. Not while the scan's start (``start_frames``) or the detail probe is open, not in
marker mode or with poses given (replay). The wake frame does the odometry's first-frame work twice (a one-frame
spike of 100 to 200 ms).

Open before it can be on by default: (1) the later stages must not fuse a "features" frame's depth. Only
``features_frames.csv`` marks those frames today; :func:`ohs.app.process.process_recording` at given poses needs a
laser-only set (its points added at the pose, its depth not fused); the processing studio needs to read that file
where it builds poses from ``trajectory.csv`` and copy it with every stage; Straighten
(:mod:`ohs.track.posegraph`) needs to keep those frames out of depth or loop edges and weigh their poses less;
Refine (:mod:`ohs.app.fine_walls`), ``ohs.measure.frame_depth``, ``ohs.mesh.check``, ``ohs.align.merge`` and
``ohs.align.tags`` need to leave them out wherever they use depth at a pose. (2) The cost while awake: about 35 ms
a frame on the graphics card (the odometry's own work), also on the frames ICP holds; the proposal is to run it
only on demand: nothing while ICP holds, at an ICP failure start from the last ICP frame (the wake path, a spike
of about 70 ms) and stop after the run cap until ICP is back (on 220726 about 230 frames x 35 ms fewer). (3) The
detail-mode line ``FEATURES_WAKE_VALID_DETAIL`` (0.06) has a thin margin: the last tracked frame before the dim
stretch of 220744 had 0.054 of the raw-depth map.

Graceful degradation: without calibrated laser planes (or ``use_lasers=False``) the laser stage
is skipped; without an IMU calibration (or ``use_imu=False``) there is no rotation prior; a
frame that fails to track is not fused and adds no laser points (its result carries the last
good pose and ``track.ok = False``). Stage timings (ms) are in ``FrameResult.timings_ms``.

Defaults that depend on the resolution (used when the corresponding ``PipelineParams`` field is
``None``) are keyed on the *effective scale* ``s = processed width / 1280`` (the nominal camera),
which equals ``scale`` for the 1280x800 ELP module: depth ``DepthParams(block_size=7,
speckle_window_size=200)`` at s >= 0.75 (the vision module's full-resolution recommendation),
else ``DepthParams()`` (tuned for 640x400); lasers ``LaserParams().scaled(s)``; fusion
``FusionParams(voxel_mm=1.0, gyro_sigma_deg=0.02)`` at s >= 1 and ``1 / s`` mm voxels below
(2.0 mm at 0.5); tracking filter 6 px at s >= 0.75, else ``8 s`` px (4 px at 0.5); tracking
voxel ``max(2, fusion voxel)`` mm. So a 640x400 recording processed at ``scale=1`` gets the
half-resolution settings its pixels need.

``markerless`` world frame: the camera frame of the first successfully tracked frame. ``markers``
world frame: the frame that initialised the tag map. :meth:`FramePipeline.mesh` and the laser
cloud are in that world frame (mm).

A pipeline is meant for single-threaded use: it is not thread-safe (OpenCV matchers and the
Open3D voxel grids keep internal state). Use one instance per processing thread.

Depth one frame ahead (ENGINE_PLAN X4q-5, 2026-12-15; the live scan's ``[live] depth_ahead``, off by
default): :meth:`FramePipeline.process` with ``ahead`` (a function that gives the next frame, or None)
asks for the next frame once this frame's depth is made and its tracking filter is done, just before
it is tracked; that frame is rectified and its depth begun (``DepthEstimator.start``: one worker
thread on the CPU, queued on the GPU) while this one is tracked, fused and its laser points made. The
next ``process`` of that same frame object collects it instead of matching again; any other frame,
:meth:`~FramePipeline.drop_ahead`, :meth:`~FramePipeline.mark_lost`, :meth:`~FramePipeline.reset`,
:meth:`~FramePipeline.close` and an error in ``process`` collect it and drop it. A depth depends on
the pair and the matcher only, nothing tracking changes, so the frames give the same depth, poses
and model as without it. The tracking filter is collected before the next depth is begun: on the
GPU it may read the matcher's depth buffer (``DepthEstimator.device_depth``), which that overwrites.

Depth kept between passes (FEATURE_PLAN X4q-6, 2026-12-15; ``ProcessParams.depth_cache_dir``, off by
default): with :attr:`FramePipeline.depth_cache` set (``ohs.app.process.DepthCache``), a frame whose
depth an earlier pass kept under the same key (:func:`depth_cache_key`: its index and raw pictures, the
matcher's settings, backend and device, sigma or not, the rectification and the stereo calibration)
is not matched again: the kept depth, sigma and sigma profile are used as the matcher's own (the
matcher's device buffer is then not offered to the tracking filter). A tracked frame's depth that was
matched is handed to the cache (its writer thread keeps it), unless the matcher's settings changed
while it ran (a fallback to the processor). The digest of a frame's pictures is made once when the frame
was given to :func:`digest_once` (``process_recording`` does, in the thread that reads the frames).

A frame prepared before its turn (:meth:`FramePipeline.prepare`; 2026-12-27; ``process_recording`` asks for it as each
frame is read, nothing else does). What the raw pictures and the settings alone decide is made in helper threads
(``ohs-prepare``): the rectified pair, what the near check measures (share, picture, agree; not its switch, which needs
the frame before) and the laser lines of both pictures. :meth:`~FramePipeline.process`, :meth:`~FramePipeline.laser_frame`
and the depth begun ahead take it for that same frame object: work that is running is waited for, work that has not
begun is made in the frame's own turn, and so is work that failed (an error then surfaces there, as without this) or
that was made under other settings or of other pictures. The results are the same to the last bit; ``timings_ms``'
``rectify`` and ``near_check`` are then what the frame's own thread still spent on them, ``laser_extract_cpu`` stays
the work's own time.

A re-lock on probation (``PipelineParams.relock_probation``; 2026-12-18; Make mesh only: ``process_recording`` turns
the default None on for a tracked markerless scan, every other pipeline, the live one too, keeps it off). A re-lock
(a frame tracked after lost frames) that the IMU judge did not confirm ("agrees"; no vote for whatever reason, or no
judge) is accepted by the tracker as before, but its frames and their laser points do not count for the mesh until it
has :data:`RELOCK_PROBATION_S` of continuous tracking (the time between consecutive tracked frames, no interval longer
than the judge's break, 0.75 s, counted: a pause or a cut proves nothing): they are held out of the mesh model and
the laser cloud, then fused in order exactly as they would have been (proven). A run lost again first is held until
the next re-lock: when the judge agrees with that one and its miss (``mismatch_mm``, from the held run's last poses)
is at most :data:`RELOCK_JOIN_MAX_MISS_MM` (3 mm; the judge's own 15 mm says only that nothing jumped, too loose to
vouch for the held run at mesh accuracy), it joins the same chain and the tracked time adds up across the loss (each
join and its miss are reported). An "agrees" that misses by more leaves the held run out and counts as an ordinary
confirmed re-lock (fused at once); one without a miss leaves it out and goes on probation itself. A re-lock without a
vote (or a refusal, or a loss longer than the judge's gap, 1 s) leaves the chain out: not fused, no laser points, not
tracked in the trajectory (``ok`` False) and counted (:attr:`FramePipeline.relock_probation`,
:attr:`FramePipeline.probation_dropped`); a re-lock without a vote then begins a chain of its own. A chain still held
when the scan ends is left out too. At most :data:`RELOCK_PROBATION_MAX_FRAMES` frames are held: at the bound they are
left out and the run goes on held from its next frame, a new chain of the same stretch (one place in the report,
kind "cap"). An "agrees" right after a chain that was left out confirms nothing (the judge's base poses are that
chain's): it goes on probation. The tracking model
is not touched (it tracks as before, so a run that proves itself gives today's result). Off with single-model tracking
(``track_filter_px`` 0: the mesh model is the tracking model) and during the scan's start (it holds its frames itself).
On the owner's scan 161108 every unconfirmed re-lock from 80.95 s on was wrong and each of its runs ended in a new
loss within 0.16-0.73 s; right unconfirmed re-locks on two other scans went on for many seconds.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from typing import Any, Callable

import cv2
import numpy as np

from ohs.track.feature_odometry import FeatureOdometry
from ohs.track.filter_gpu import TrackingFilterGpu
from ohs.track.fusion import LaserCloud
from ohs.track.accel_judge import AccelJudge, AccelJudgeParams
from ohs.track.imu_prior import GyroPredictor
from ohs.track.markerless import RAYCAST_WEIGHT_THRESHOLD, VELOCITY_MAX_ACCEL, FusionParams, MarkerlessTracker
from ohs.track.markers import MarkerParams, MarkerTracker
from ohs.track.recon_tsdf import (BACK_VOXELS, GUARD_PX_1280, OPPOSITE_VOXELS, SIGMA_GUARD_PX_1280, ConfidenceTsdf,
                                  gap_guard_mask)
from ohs.types import ImuSample, LaserPlane, ScannerCalibration, StereoFrame, TrackResult
from ohs.vision.depth import SIGMA_MODELS, DepthEstimator, DepthParams
from ohs.vision.laser import (LEVER_CANNOT_MM, LaserLines, LaserParams, compiled_link_rows, extract_laser_lines,
                              is_line_name, laser_points, lines_per_family, measuring_planes, native, LEFT_OUT_COUNTS)
from ohs.vision.near_depth import NEAR_VERSION, NearCheck, NearDepth, near_limit_mm
from ohs.vision.rectify import Rectifier

__all__ = [
    "MODES",
    "THIN_WALLS",
    "PipelineParams",
    "FrameResult",
    "FramePipeline",
    "LaserFrameResult",
    "default_depth_params",
    "default_fusion_params",
    "default_laser_params",
    "default_track_filter_px",
    "effective_scale",
    "tracking_depth",
]

log = logging.getLogger(__name__)

#: "dots": positioning on round reflective targets in the laser frames of a recording in turn (ENGINE_PLAN X23); a
#: whole-recording pass (ohs.app.process, ohs.app.dot_pass): FramePipeline itself refuses it
MODES = ("markerless", "markers", "dots")
RECON_MODELS = ("auto", "confidence", "open3d")
THIN_WALLS = ("auto", "on", "off")  # PipelineParams.thin_walls
START_PREDICT = ("pose", "fit")  # PipelineParams.start_predict (module docstring, "The scan's start")
START_DETAIL = ("frame", "window")  # PipelineParams.start_detail
IMU_JUDGE = ("off", "relocks")  # PipelineParams.imu_judge
# how long (s of recording time) an unconfirmed re-lock must last without a new loss before its frames count for the
# mesh (module docstring, "A re-lock on probation"): above the longest wrong run of scan 161108 (0.73 s)
RELOCK_PROBATION_S = 1.0
# ... and the most frames a chain on probation holds (each one's depth and sigma: about 8 MB at 1280x800, so at most
# about 740 MB); a chain proves itself in about 31 frames at Standard and 61 at 60 a second, unless its tracking is cut
# by breaks or short runs: at the bound it is left out (said), and the run goes on held from its next frame
RELOCK_PROBATION_MAX_FRAMES = 90
# PipelineParams.relock_search: the tracking model's search after a long loss runs on every this many lost frames
# with depth (FusionParams.relock_search_every; a third of a second at Make mesh's 30 frames a second)
RELOCK_SEARCH_EVERY = 10
# ... and the most an "agrees" may miss (the judge's mismatch_mm from the held run's last poses) to vouch for the held
# run before it (a join): the judge's own limit, 15 mm, is too loose at mesh accuracy (the wrong runs of 161108 were
# 2-6 mm off; the good re-locks of the real scans missed by 0.5-1.7 mm). Above it the held run is left out and the
# re-lock counts as an ordinary confirmed one
RELOCK_JOIN_MAX_MISS_MM = 3.0
# ... and how many joins the report lists one by one (a flicker can join thousands; the count and the largest miss
# cover them all)
RELOCK_JOINS_LISTED = 20
#: helper threads that prepare the next frames (FramePipeline.prepare); fewer on a processor with under four cores
PREPARE_THREADS = 2
NOMINAL_WIDTH = 1280  # px per camera of the ELP module; pixel-based defaults are tuned for it
GYRO_SIGMA_DEG = 0.02  # gyro rotation prior per frame used by the default fusion parameters
# truncation of the tracking model on the GPU, in voxels (4 mm at its 2 mm voxels; module docstring, "Model backends")
TRACK_GPU_TRUNC_MULT = 2.0
TRACK_GPU_BACK_VOXELS = 1.0  # the GPU tracking model's band behind the surface for established voxels (module docstring)
# with thin walls on, the mesh model's second mean for voxels seen from opposite sides: its cut in voxels
# (ohs.track.recon_tsdf, "Seen from opposite sides"); None turns it off
THIN_WALLS_OPPOSITE_VOXELS: float | None = OPPOSITE_VOXELS
DETAIL_PROBE_FRAMES = 10  # frames at the start of a scan that also track on with_raw_depth ("Detailed parts")
# during them, a frame whose filtered depth holds its weakest translation less than this is a
# detailed part. On the simulator smooth parts hold >= 1.1e-3 there; detailed ones 1e-5 to 4e-5
# once the model has grown, but a young model flatters them (the carburetor's first frames: 3e-4,
# 2e-4, then 1e-4 and falling), so the threshold sits between
DETAIL_PROBE_STRENGTH = 5e-4
# detail mode on the CPU matcher's depth: its raw depth within this many px (at 1280 px width, scaled with the
# width) of a pixel without depth is left out (module docstring, "Detailed parts"; MAINTENANCE_PLAN.md F13)
DETAIL_HOLE_PX_1280 = 6.0
# ... when the CPU matcher averages the pair with the pair upside down (DepthParams.flip_average): the bias
# next to a hole is then confined to 2 px (ohs.vision.depth, "Paths from above only"; MAINTENANCE_PLAN.md F14)
DETAIL_HOLE_PX_FLIP_1280 = 2.0
# the CPU path's defaults (module docstring, "The CPU path's defaults"): the flip average and the weight
# threshold 8 from this effective scale on (960 px wide and more: the full-resolution SGBM settings' boundary)
CPU_DEFAULTS_MIN_SCALE = 0.75
CPU_RAYCAST_WEIGHT_THRESHOLD = 8.0
# the feature odometry (module docstring, "Feature odometry"): it wakes on a frame ICP failed whose filtered depth
# covers less than this share of the picture (the scans without dots: 0.14 % and 1.2 %; bright scenes 9 to 33 %) ...
FEATURES_WAKE_VALID = 0.03
# ... and, in detail mode (the tracker tracks on the raw-depth map), less than this share of that map: the owner's
# no-dots recordings of 2026-12-13 on the processor path, raw-depth share: frames ICP tracked 5th percentile 0.17
# and 0.055 (1 of 404 tracked frames under 0.05), frames lost in the dim stretch median 0.027, 95th 0.045; the
# last tracked frame before that stretch 0.054 (a line at 0.05 never wakes there)
FEATURES_WAKE_VALID_DETAIL = 0.06
# ... goes dormant again after this many frames in a row that ICP tracked on the full border ...
FEATURES_SLEEP_AFTER = 30
# ... and its pose is taken on its own (ICP failed even from it) only from this quality on (FeatureOdometry's
# OdometryResult.quality: min(1, inliers / 100) * inlier share)
FEATURES_MIN_QUALITY = 0.3
# ... a failed frame wakes it only this many frames after the last tracked frame (it starts there) ...
FEATURES_WAKE_MAX_AGE = 2
# ... its pose alone is taken for at most this many frames in a row and this path length (mm) since the last ICP pose
# (the two real dotless recordings, every 2nd frame: runs of 46 frames / 393 mm and 51 / 217 mm, the odometry's pose
# 2 to 6 mm off ICP's a frame on the ICP frames between: the cap keeps a run to about 1 s of scanning and 15 cm)
FEATURES_RUN_FRAMES = 30
FEATURES_RUN_MM = 150.0
# ... and after an ICP frame it is put on ICP's pose only when it is this far off (mm, degrees) or lost
FEATURES_RESYNC_MM = 1.0
FEATURES_RESYNC_DEG = 0.3


class _OdometryFailed(Exception):
    """One of the feature odometry's own calls raised (the cause): the odometry goes off for the scan."""


def _pose_gap_exceeds(Ta: np.ndarray, Tb: np.ndarray, mm: float, deg: float) -> bool:
    """True when two poses differ by more than ``mm`` in translation or ``deg`` in rotation."""
    d = np.linalg.inv(np.asarray(Ta, dtype=np.float64)) @ np.asarray(Tb, dtype=np.float64)
    c = float(np.clip((np.trace(d[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
    return bool(np.linalg.norm(d[:3, 3]) > mm or np.degrees(np.arccos(c)) > deg)


def _holds(res: TrackResult | None) -> bool:
    """Whether a frame's registration held on the tracking model's full border. A frame registered only on the
    tracker's small border (``info["sparse_model"]``; ``ohs.track.markerless``, "A sparse first model") was a lost
    frame before that rule (FEATURE_PLAN X4g)."""
    return bool(res is not None and res.ok and not res.info.get("sparse_model"))


def _hands_over(res: TrackResult | None, res_p: TrackResult | None) -> bool:
    """The detail probe's question for one frame: does the raw-depth tracker (``res_p``) hold a frame the filtered
    depth (``res``) cannot? As before the tracker's small border wherever the full border decided:

    - the filtered depth lost the frame and the raw-depth tracker has it: yes. With the small border that includes
      a scan without the dot pattern, where the filtered depth shows too little to register at all and the raw
      depth registers on the small border (the owner's recordings of 2026-12-13: without this the scan is lost
      from its second frame);
    - the filtered depth has the frame only on the small border (lost before) and the raw-depth tracker has it on
      the full border: yes, as before (the scorecard's hard-speck: 2 mm worse at its worst pose otherwise);
    - both only on the small border, or the raw-depth tracker without the frame: no (both lost before)."""
    if res_p is None or not res_p.ok:
        return False
    if res is None or not res.ok:
        return True
    return not _holds(res) and _holds(res_p)


def effective_scale(image_width: int) -> float:
    """Processed image width relative to the nominal 1280 px (pixel density the defaults assume)."""
    return float(image_width) / NOMINAL_WIDTH


def default_depth_params(scale: float) -> DepthParams:
    """Depth settings for images at (effective) ``scale`` (the SGBM full-resolution recommendation at
    >= 0.75; the GPU matcher scales its own pixel quantities with the image width)."""
    if float(scale) >= 0.75:
        return DepthParams(block_size=7, speckle_window_size=200)
    return DepthParams()


def default_laser_params(scale: float) -> LaserParams:
    """Laser extraction settings for images at ``scale`` (pixel quantities scaled)."""
    return LaserParams() if float(scale) == 1.0 else LaserParams().scaled(float(scale))


def default_fusion_params(scale: float) -> FusionParams:
    """TSDF settings: 1 mm voxels at full resolution, ``1 / scale`` mm below (2 mm at 0.5), and a
    0.02 deg gyro prior (the module default of 0.1 deg lets camera-fixed depth errors win)."""
    s = float(scale)
    voxel = 1.0 if s >= 1.0 else round(1.0 / s, 1)
    return FusionParams(voxel_mm=voxel, gyro_sigma_deg=GYRO_SIGMA_DEG)


def default_track_filter_px(scale: float) -> float:
    """Gaussian sigma (px of the processed image) of :func:`tracking_depth`: 6 px at full resolution."""
    s = float(scale)
    return 6.0 if s >= 0.75 else max(1.0, 8.0 * s)


def tracking_depth(depth: np.ndarray, sigma_px: float, erode_mult: float = 2.0, max_change: float = 0.01,
                   edge_slope: float | None = None, work_size: tuple[int, int] | None = None) -> np.ndarray:
    """Depth map for ICP with the camera-fixed dot-scale error pattern suppressed (0 = invalid).

    1. Pixels on depth steps (``|grad z| > edge_slope * z`` per pixel; default 0.5 % at 1280 px
       width, scaled with the image width) are treated as invalid, so smoothing never mixes
       surfaces across occlusion edges. On full-resolution SGBM depth this also catches the small
       steps of the dot-scale error pattern (2-3 % of the pixels, in clusters), whose
       surroundings the erosion below then removes.
    2. Normalised Gaussian convolution with ``sigma_px`` over the valid pixels.
    3. The validity mask is eroded by ``erode_mult * sigma_px`` (the image border counts as
       invalid), and pixels the smoothing moved by more than ``max_change * z`` are dropped:
       near any boundary the normalised average is biased, and such biases are fixed to the
       camera too.

    ``work_size = (w, h)``, smaller than the input (the pipeline passes its tracking resolution,
    half the width at full quality), gives the same map at a fraction of the cost: step 1 still
    runs on the input pixels (a block average hides the steps of the error pattern, and keeping
    their surroundings measurably worsened tracking), then depth and validity are block-averaged
    to ``work_size`` (a pixel valid only where its whole block is; pixel-centre convention), steps
    2-3 run there with ``sigma_px`` and the erosion radius scaled by the same factor, and the
    smooth result is upsampled bilinearly back to the input resolution (valid where all four
    neighbours are). On the simulator this keeps the same pixels as the full-resolution filter
    to ~1 % of the image, with values within
    0.005 mm (std), and tracks as well (SGBM, Open3D model, the three validation scans: max
    errors 0.29 / 0.90 / 0.45 mm and 0.063 / 0.061 / 0.069 deg against 0.29 / 0.97 / 0.50 mm and
    0.077 / 0.063 / 0.085 deg) at 40 % of the cost (15 ms instead of 37 ms at 1280x800).

    ``sigma_px <= 0`` returns the input unchanged.
    """
    d = np.ascontiguousarray(depth, dtype=np.float32)
    if sigma_px <= 0:
        return d
    h0, w0 = d.shape
    slope = (0.005 * NOMINAL_WIDTH / w0) if edge_slope is None else float(edge_slope)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    s = float(sigma_px)
    if work_size is not None and (int(work_size[0]), int(work_size[1])) != (w0, h0):
        return _tracking_depth_small(d, gx, gy, slope, s, erode_mult, max_change, (int(work_size[0]), int(work_size[1])))
    valid = (d > 0) & (np.sqrt(gx * gx + gy * gy) <= slope * d)
    vf = valid.astype(np.float32)
    # np.where, not d * vf: a NaN pixel (no depth) would make the whole blur radius around it NaN
    num = cv2.GaussianBlur(np.where(valid, d, np.float32(0.0)), (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(vf, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    out = num / np.maximum(den, 1e-6)
    # erosion by a disc of radius erode_mult * sigma, with the image border as invalid
    h, w = h0, w0
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = valid
    dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    keep = (dist > erode_mult * s) & (np.abs(out - d) <= max_change * d)
    return np.where(keep, out, np.float32(0.0)).astype(np.float32)


def with_raw_depth(filtered: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """``filtered`` (a :func:`tracking_depth` map) with the ``raw`` depth wherever the filter
    dropped a pixel that has depth: the tracker's input for detailed parts (module docstring)."""
    f = np.asarray(filtered, dtype=np.float32)
    r = np.asarray(raw, dtype=np.float32)
    nat = native()  # the compiled module (software/native): one pass instead of five, the same pixels
    if nat is not None and f.ndim == 2 and f.shape == r.shape and f.flags.c_contiguous and r.flags.c_contiguous:
        out = nat.with_raw_depth(f, r)
        return f if out is None else out
    m = (f <= 0) & np.isfinite(r) & (r > 0)
    if not m.any():
        return f
    out = f.copy()
    out[m] = r[m]
    return out


#: the version of what a kept depth's key covers (module docstring, "Depth kept between passes"): a change to what makes
#: a depth that the key does not see raises it, so nothing kept before is used again
DEPTH_KEY_VERSION = 1


def _digest_pictures(left: np.ndarray, right: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for img in (left, right):
        a = np.ascontiguousarray(img)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(memoryview(a).cast("B"))
    return h.digest()


class _DigestOnce:
    """The digest of one frame's raw pictures, made by the first thread that asks for it (another one asking meanwhile
    waits for it). It holds for the very arrays it was made for, and only while they cannot be written."""

    __slots__ = ("left", "right", "_lock", "_digest")

    def __init__(self, left: np.ndarray, right: np.ndarray) -> None:
        self.left, self.right = left, right
        self._lock = threading.Lock()
        self._digest: bytes | None = None

    def holds(self, frame: Any) -> bool:
        return (frame.left is self.left and frame.right is self.right
                and not self.left.flags.writeable and not self.right.flags.writeable)

    def get(self) -> bytes:
        with self._lock:
            if self._digest is None:
                self._digest = _digest_pictures(self.left, self.right)
            return self._digest


def digest_once(frame: Any) -> None:
    """Have the digest of ``frame``'s raw pictures (:func:`_frame_digest`) made once, by whichever thread asks first,
    and kept with the frame. For the one who has just made the frame (nobody else writes its pictures): the two arrays
    are made read-only, so that a digest never stands for other pixels (a write in place fails; other arrays put in
    the frame, or a copy of it with others, are digested on their own). Arrays that show another array's memory are
    left as they are and digested each time."""
    left, right = frame.left, frame.right
    if not (left.flags.owndata and right.flags.owndata):
        return
    left.flags.writeable = right.flags.writeable = False
    frame._digest_once = _DigestOnce(left, right)


def _frame_digest(frame: Any) -> bytes:
    """The frame's raw pictures, digested: a kept depth is never used for other pictures under the same index."""
    once = getattr(frame, "_digest_once", None)
    if once is not None and once.holds(frame):
        return once.get()
    return _digest_pictures(frame.left, frame.right)


def _cache_key(index: int, frame_digest: bytes, settings: bytes) -> str:
    h = hashlib.blake2b(digest_size=20)
    h.update(f"v{DEPTH_KEY_VERSION}:{int(index)}:".encode())
    h.update(frame_digest)
    h.update(settings)
    return h.hexdigest()


def near_search_wanted(p: "PipelineParams", min_depth_mm: float) -> bool:
    """Whether a pipeline with ``p`` (its matcher's near limit ``min_depth_mm``) searches nearer than that on the frames
    that need it (module docstring, "Near depth"): "on", or "auto" in markerless mode with the default near limit; and
    only where depth is fused (markerless, or ``integrate_depth``)."""
    on = p.near_depth == "on" or (p.near_depth == "auto" and p.mode == "markerless"
                                  and float(min_depth_mm) == DepthParams().min_depth_mm)
    return on and (p.mode == "markerless" or bool(p.integrate_depth))


def _open3d_empty(exc: BaseException) -> bool:
    """Whether ``exc`` is Open3D's refusal of a grid without blocks (it raises where an empty mesh is meant), not a
    failure (2026-12-21: its "CPU malloc failed" had been taken for an empty model and saved as an empty mesh)."""
    return "number of keys should > 0" in str(exc)


def depth_cache_key(pipe: "FramePipeline", frame: Any, wide: bool = False) -> str:
    """The key a frame's depth is kept under by ``pipe`` now: the frame's index and pictures, the matcher's settings, its
    backend and device, whether it makes a sigma, the rectification (maps) and the stereo calibration. ``wide``: the
    key of the frame searched down to the near limit (module docstring, "Near depth"; without making that matcher)."""
    if wide and (pipe.near is None or pipe._wide_why is not None):
        raise ValueError(f"this pipeline has no near search ({pipe.near_report().get('why_not')})")
    return _cache_key(int(frame.index), _frame_digest(frame), pipe._depth_settings_digest(wide=wide))


def without_hole_borders(depth: np.ndarray, radius_px: int) -> np.ndarray:
    """``depth`` without its pixels within ``radius_px`` (in x and in y: a square) of a pixel without depth
    (0 or not finite); the image border is no hole. The CPU matcher's raw depth for detail mode (module
    docstring, "Detailed parts"). ``radius_px <= 0`` returns the input itself."""
    d = np.asarray(depth, dtype=np.float32)
    r = int(radius_px)
    if r <= 0:
        return d
    valid = (np.isfinite(d) & (d > 0)).astype(np.uint8)
    keep = cv2.erode(valid, np.ones((2 * r + 1, 2 * r + 1), np.uint8))  # outside the image counts as depth
    return np.where(keep > 0, d, np.float32(0.0)).astype(np.float32)


def _tracking_depth_small(d: np.ndarray, gx: np.ndarray, gy: np.ndarray, slope: float, sigma_px: float,
                          erode_mult: float, max_change: float, size: tuple[int, int]) -> np.ndarray:
    """:func:`tracking_depth` with ``work_size``: steps 2-3 at ``size``, the result back at the input size."""
    h0, w0 = d.shape
    w, h = size
    # step 1 on the input pixels (uint8 masks, 255 = valid)
    v8 = cv2.bitwise_and(cv2.compare(cv2.magnitude(gx, gy), d * np.float32(slope), cv2.CMP_LE),
                         cv2.compare(d, 0.0, cv2.CMP_GT))
    # block average where the whole block is valid (other blocks are dropped, so d needs no masking)
    valid = cv2.resize(v8, (w, h), interpolation=cv2.INTER_AREA) == 255
    dd = np.where(valid, cv2.resize(d, (w, h), interpolation=cv2.INTER_AREA), np.float32(0.0)).astype(np.float32)
    s = sigma_px * w / w0
    num = cv2.GaussianBlur(dd, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    out = num / np.maximum(den, 1e-6)
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = valid
    dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    keep = (dist > erode_mult * s) & (np.abs(out - dd) <= max_change * dd)
    res = np.where(keep, out, np.float32(0.0)).astype(np.float32)
    # back to the input size: bilinear, valid where all four neighbours are kept (their weights sum to 1)
    up = cv2.resize(res, (w0, h0), interpolation=cv2.INTER_LINEAR)
    ok = cv2.resize(keep.view(np.uint8) * np.uint8(255), (w0, h0), interpolation=cv2.INTER_LINEAR) == 255
    return cv2.bitwise_and(up, up, mask=ok.view(np.uint8))


@dataclass
class PipelineParams:
    """What :class:`FramePipeline` runs. ``None`` sub-parameters mean defaults for ``scale``."""

    mode: str = "markerless"  # "markerless" | "markers" | "dots" (process_recording only: ohs.app.dot_pass)
    scale: float = 1.0  # 1.0 offline, 0.5 live
    use_imu: bool = True
    use_lasers: bool = True
    integrate_depth: bool = True  # markers mode: fuse depth at the marker poses (markerless always fuses)
    depth: DepthParams | None = None  # None -> sensible defaults for this scale
    laser: LaserParams | None = None  # None -> LaserParams().scaled(scale)
    fusion: FusionParams | None = None  # None -> voxel 1.0 mm at scale >= 1, 2.0 mm at 0.5
    markers: MarkerParams | None = None
    # markerless tracking model (see the module docstring); None -> defaults for this scale
    track_filter_px: float | None = None  # 0 -> track on the raw depth in the reconstruction TSDF
    track_voxel_mm: float | None = None
    # the Open3D tracking model's truncation (voxels; ENGINE_PLAN X0a, the pull along a table); None: fusion.trunc_mult,
    # as the mesh's model. The GPU tracking model has its own (FusionParams.gpu_trunc_mult) and ignores it.
    track_trunc_mult: float | None = None
    # detail mode on the CPU matcher's depth (module docstring, "Detailed parts"): the raw depth it adds leaves out
    # this many px (at 1280 px wide) along the image's border, where that matcher reads 0.13 mm off (ENGINE_PLAN
    # X0a); None or 0: off. The GPU matcher's raw depth is used as it is.
    detail_border_px: float | None = None
    # reconstruction model (module docstring, "Reconstruction model"): "auto" = the confidence TSDF
    # on a GPU, else Open3D; "confidence" also without a GPU (numpy, slow); "open3d" = no confidence
    recon: str = "auto"
    # the gap guard of the reconstruction (ohs.track.recon_tsdf, "The gap guard"): depth within this
    # many px of a patch without depth is not fused, which keeps holes open (VALIDATION.md, "The gap
    # guard in the engine"); None -> 8 px at 1280 px width (the default); 0 -> off
    gap_guard_px: float | None = None
    # the guard by the matcher's own doubt (ohs.track.recon_tsdf, "The guard by the matcher's own doubt";
    # ENGINE_PLAN X1): depth within gap_guard_sigma_px of a patch without depth whose matcher sigma is above
    # gap_guard_sigma_mm is not fused either. None or 0: off. gap_guard_sigma_px None -> 16 px at 1280 px
    # width; gap_guard_sigma_angle False: the matcher's factor for a steep view taken out of the sigma first.
    # Only the confidence TSDF has the sigma: the Open3D reconstruction (the no-GPU path, or recon "open3d")
    # ignores these three, and its results do not change with them.
    gap_guard_sigma_mm: float | None = None
    gap_guard_sigma_px: float | None = None
    gap_guard_sigma_angle: bool = True
    # the mesh model's short band behind the surface (module docstring, "Thin walls"): "auto" = on
    # in a markerless scan and off in marker mode; "on" and "off" force it
    thin_walls: str = "auto"
    # False: every frame comes with its pose (process(frame, pose)), so no tracking model is built
    tracking: bool = True
    # The scan's start (module docstring, "The scan's start"; ENGINE_PLAN X4b (a), (b)). start_frames > 1: the first
    # that many frames are tracked as before but held back (not fused into the mesh's model, their laser points kept
    # back), registered again against a model of the others in start_sweeps rounds (each from its pose, or with
    # start_predict "fit" from a fit in time of the others' positions), the tracking model is made again from them,
    # and only then are they fused. 0 or 1: off (every frame fused as it is tracked, as before).
    start_frames: int = 0
    start_sweeps: int = 2
    start_predict: str = "pose"
    # ... the first frame registered too in those rounds (against the others), the world then put back at its camera
    start_first: bool = False
    # ... in a round every frame registered against the others' poses from before the round, then all moved together
    # (False: one after the other, each against the others' newest poses, as before)
    start_together: bool = False
    # ... only in a scan that tracks in detail mode (the filtered depth does not hold its translation); a smooth
    # part's start is then fused as it was tracked
    start_detail_only: bool = False
    # when the tracker's detail mode is decided: "frame" (as before: at the first weak frame of the first
    # DETAIL_PROBE_FRAMES) or "window" (once, at the end of the start_frames, on their median trans_strength)
    start_detail: str = "frame"
    # markerless: the scanner followed by the pictures' own detail where the depth is too sparse for ICP (module
    # docstring, "Feature odometry"). Off by default (a developer switch: what is open before it can be on is in
    # the module docstring); off, the hook is not entered at all and the scan is as without it
    feature_odometry: bool = False
    # depth nearer than the matcher's cut on frames a quick check finds near (module docstring, "Near depth";
    # ohs.vision.near_depth): "auto" = on in markerless mode while the depth's near limit is the default (a limit a
    # person set keeps its meaning; marker mode and positioning on targets stay as they were), "on", "off"
    near_depth: str = "auto"
    # markerless: the accelerometer's vote (ohs.track.accel_judge): "relocks" = a re-lock that does not lie where the
    # IMU carries the last two accepted poses is refused ("imu_disagrees"; no vote past 1 s, after a break, without
    # accelerometer samples or gravity yet, over a knock: then as before); "off" = as before. Needs the gyro prior on.
    imu_judge: str = "relocks"
    # markerless: a re-lock no judge confirmed counts for the mesh only once it has lasted RELOCK_PROBATION_S (module
    # docstring, "A re-lock on probation"). None: on in Make mesh (process_recording, a tracked markerless scan), off
    # in every other pipeline (live); True: on; False: off, exactly as before.
    relock_probation: bool | None = None
    # markerless: after a long loss the tracking model searches for the place every RELOCK_SEARCH_EVERY lost frames
    # with depth (ohs.track.markerless, "A search after a long loss"; FusionParams.relock_search_every, unless set
    # there). None and False: off, exactly as before (Make mesh too, unless ``[process] relock_search``:
    # ProcessParams.relock_search); True: on.
    relock_search: bool | None = None

    def __post_init__(self) -> None:
        if self.relock_probation is not None and not isinstance(self.relock_probation, bool):
            raise ValueError(f"relock_probation must be True, False or None, got {self.relock_probation!r}")
        if self.relock_search is not None and not isinstance(self.relock_search, bool):
            raise ValueError(f"relock_search must be True, False or None, got {self.relock_search!r}")
        if self.near_depth not in ("auto", "on", "off"):
            raise ValueError(f"near_depth must be 'auto', 'on' or 'off', got {self.near_depth!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not (np.isfinite(self.scale) and 0.0 < float(self.scale) <= 1.0):
            raise ValueError(f"scale must be in (0, 1], got {self.scale!r}")
        if self.recon not in RECON_MODELS:
            raise ValueError(f"recon must be one of {RECON_MODELS}, got {self.recon!r}")
        if self.gap_guard_px is not None and not float(self.gap_guard_px) >= 0:
            raise ValueError(f"gap_guard_px must be >= 0, got {self.gap_guard_px!r}")
        if self.gap_guard_sigma_mm is not None and not float(self.gap_guard_sigma_mm) >= 0:
            raise ValueError(f"gap_guard_sigma_mm must be >= 0 (0 or None: off), got {self.gap_guard_sigma_mm!r}")
        if self.gap_guard_sigma_px is not None and not float(self.gap_guard_sigma_px) >= 0:
            raise ValueError(f"gap_guard_sigma_px must be >= 0, got {self.gap_guard_sigma_px!r}")
        if self.thin_walls not in THIN_WALLS:
            raise ValueError(f"thin_walls must be one of {THIN_WALLS}, got {self.thin_walls!r}")
        if self.track_trunc_mult is not None and not float(self.track_trunc_mult) >= 1.0:
            raise ValueError(f"track_trunc_mult must be at least 1 (voxel), got {self.track_trunc_mult!r}")
        if self.detail_border_px is not None and not float(self.detail_border_px) >= 0:
            raise ValueError(f"detail_border_px must be >= 0, got {self.detail_border_px!r}")
        if int(self.start_frames) < 0 or int(self.start_sweeps) < 0:
            raise ValueError(f"start_frames and start_sweeps must be >= 0, got {self.start_frames!r}, {self.start_sweeps!r}")
        if self.start_predict not in START_PREDICT:
            raise ValueError(f"start_predict must be one of {START_PREDICT}, got {self.start_predict!r}")
        if self.start_detail not in START_DETAIL:
            raise ValueError(f"start_detail must be one of {START_DETAIL}, got {self.start_detail!r}")
        if self.imu_judge not in IMU_JUDGE:
            raise ValueError(f"imu_judge must be one of {IMU_JUDGE}, got {self.imu_judge!r}")


@dataclass
class FrameResult:
    """Everything one processed frame produced (images and depth are at the pipeline scale)."""

    index: int
    t: float
    left_r: np.ndarray
    right_r: np.ndarray
    depth: np.ndarray | None  # raw stereo depth (mm, 0 = invalid), the one that is fused
    lines: LaserLines | None  # left rectified image
    laser_points: dict[str, np.ndarray]  # frame C, mm, validated
    track: TrackResult
    timings_ms: dict[str, float]
    lines_right: LaserLines | None = None
    extra: dict = field(default_factory=dict)
    sigma: np.ndarray | None = None  # the depth's standard deviation (mm, 0 = no depth), confidence TSDF only


@dataclass
class LaserFrameResult:
    """The laser points of a frame that holds the laser lines only (:meth:`FramePipeline.laser_frame`)."""

    index: int
    t: float
    laser_points: dict[str, np.ndarray]  # frame C, mm, stereo-checked (no depth check: the frame has no depth)
    lines: LaserLines | None  # left rectified image
    lines_right: LaserLines | None
    timings_ms: dict[str, float]
    # the rectified pair (pipeline scale), only with laser_frame(keep_images=True): positioning on targets
    # (ohs.app.dot_pass) reads the targets in them
    left_r: np.ndarray | None = None
    right_r: np.ndarray | None = None


@dataclass(eq=False)
class _Ahead:
    """The next frame, its depth begun while the frame before is tracked (module docstring, "Depth one frame
    ahead")."""

    frame: Any  # the frame object: only a process() of this same object uses the depth
    left_r: np.ndarray
    right_r: np.ndarray
    job: Any  # ohs.vision.depth.DepthJob
    rectify_ms: float
    est: Any = None  # the estimator the job runs on (the ordinary one, or the near search's: "Near depth")
    near: Any = None  # the near check of that frame (ohs.vision.near_depth.NearCheck), made before the job began


@dataclass(eq=False)
class _Prepared:
    """What the helpers make of a frame before its turn (module docstring, "A frame prepared before its turn"), kept
    with the frame, and what it was made of."""

    pictures: _DigestOnce  # the frame's raw pictures, which cannot be written meanwhile
    rectifier: Rectifier
    laser: LaserParams  # a copy: the settings the lines are looked for with
    limits: tuple | None  # NearDepth.limits
    pair: Future  # ((left_r, right_r), ms)
    near: Future | None = None  # the near check's measurement, or None: an earlier pass kept it
    lines: tuple[Future | None, Future | None] = (None, None)  # each picture's (LaserLines, ms)


def _taken(fut: Future | None) -> Any:
    """What a helper made, waited for when it is at it; None when it has not begun (it then never does) or failed:
    the caller makes it, and meets the error if it is one."""
    if fut is None or fut.cancel():
        return None
    try:
        return fut.result()
    except Exception as exc:  # noqa: BLE001
        log.debug("a frame's work ahead failed (%s): it is made in the frame's turn", exc)
        return None


def _lines_ahead(fut: Future | None, img: np.ndarray, p: LaserParams) -> tuple[LaserLines, float]:
    """In a laser thread: a picture's lines and their time, from the helper that looked for them or found now."""
    got = _taken(fut)
    return got if got is not None else _timed(extract_laser_lines, img, p)


@dataclass
class _Held:
    """A frame of the scan's start, held back until the start is over (module docstring, "The scan's start")."""

    pos: int  # its place in the pipeline's trajectory
    t: float
    d_track: np.ndarray  # the tracking model's input (filtered depth)
    alt: np.ndarray  # ... with the raw depth where the filter dropped it (detail mode's input)
    depth: np.ndarray  # what the mesh's model fuses
    sigma: np.ndarray | None
    gyro: bool  # it came with a gyro rotation
    res: list = field(default_factory=list)  # [(tracker, its TrackResult)] for every tracker that tracked it
    pts: dict[str, np.ndarray] = field(default_factory=dict)  # its laser points (camera frame)
    took: dict[str, int] = field(default_factory=dict)  # ... and how many the level bound took (laser_capped)
    hole: tuple[float, float] | None = None  # the hole factor of the matcher that made its sigma (REVIEW F7)

    def of(self, tracker: Any) -> TrackResult | None:
        """The result of ``tracker`` for this frame (None: it did not track it)."""
        return next((r for tr, r in self.res if tr is tracker), None)


@dataclass(eq=False)
class _OnProbation:
    """A tracked frame of a re-lock on probation, held out of the mesh model and the laser cloud (module docstring,
    "A re-lock on probation")."""

    pos: int  # its place in the pipeline's trajectory
    t: float
    T_wc: np.ndarray
    depth: np.ndarray | None  # what the mesh model fuses
    sigma: np.ndarray | None
    hole: tuple[float, float] | None  # the hole factor of the matcher that made its sigma (REVIEW F7)
    fuse: bool  # False: a pose placed by the pictures' detail alone, which is fused nowhere ("Feature odometry")
    pts: dict[str, np.ndarray] | None = None  # its laser points (camera frame); None: no laser points were made
    took: dict[str, int] = field(default_factory=dict)  # ... and how many the level bound took (laser_capped)


def _fit_start(P: list[np.ndarray], times: list[float], j: int) -> np.ndarray:
    """``P[j]``'s rotation at the position a fit in time of the other poses' positions gives for ``times[j]``: a
    quadratic with three or more others, else a line (``PipelineParams.start_predict`` "fit")."""
    others = [i for i in range(len(P)) if i != j]
    t = np.array([times[i] - times[j] for i in others], dtype=np.float64)
    C = np.array([P[i][:3, 3] for i in others], dtype=np.float64)
    deg = 2 if len(others) >= 3 else 1
    A = np.vander(t, deg + 1, increasing=True)
    coef = np.linalg.lstsq(A, C, rcond=None)[0]
    T = np.asarray(P[j], dtype=np.float64).copy()
    T[:3, 3] = coef[0]
    return T


def _timed(fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    """``(fn(*args), ms)`` (for work run in a thread)."""
    t0 = time.perf_counter()
    out = fn(*args)
    return out, _ms(t0)


def _lines_then_points(futs: tuple, points: Callable[..., dict]) -> tuple:
    """In a laser thread: collect the two extractions ``futs`` (each ``(lines, ms)``; the right one
    may be None), then ``points(lines_left=..., lines_right=...)``. Returns ``(lines, lines_right,
    points, ms of both extractions, ms of the points, when the lines were there)``."""
    lines, ms_l = futs[0].result()
    lines_r, ms_r = futs[1].result() if futs[1] is not None else (None, 0.0)
    t_lines = time.perf_counter()
    pts = points(lines_left=lines, lines_right=lines_r)
    return lines, lines_r, pts, ms_l + ms_r, _ms(t_lines), t_lines


def _ms(t0: float) -> float:
    return 1e3 * (time.perf_counter() - t0)


class FramePipeline:
    """Rectify -> depth -> lasers -> pose -> fusion for a stream of raw stereo frames.

    Single-threaded use; not thread-safe. See the module docstring for the stages and defaults.
    """

    def __init__(self, calib: ScannerCalibration, params: PipelineParams | None = None,
                 model: MarkerlessTracker | ConfidenceTsdf | None = None) -> None:
        """``model``: a reconstruction model to fuse into instead of a new one, taken from another
        pipeline with :meth:`release_model` and switched to this pipeline's camera; the frames are
        then fused at poses given (``params.tracking`` must be off). A merge of scans of different
        calibrations passes one model on from scan to scan this way. The model should have been
        made with the same fusion settings (``params.fusion``)."""
        self.calib = calib
        self.params = p = params if params is not None else PipelineParams()
        if p.mode not in MODES:  # PipelineParams validates too, but fields may have been reassigned
            raise ValueError(f"mode must be one of {MODES}, got {p.mode!r}")
        if p.mode == "dots":
            raise ValueError("mode \"dots\" positions a whole recording at once (its laser frames on the targets, then "
                             "the dot frames between them): use ohs.app.process.process_recording")
        if model is not None and p.tracking:
            raise ValueError("a model passed on from another pipeline only fuses: set PipelineParams.tracking=False")
        self.rectifier = Rectifier(calib.stereo, p.scale)
        self.K = self.rectifier.K
        self.baseline = self.rectifier.baseline
        self.image_size = self.rectifier.image_size
        s_eff = effective_scale(self.image_size[0])
        self.depth_params = p.depth if p.depth is not None else default_depth_params(s_eff)
        self.laser_params = p.laser if p.laser is not None else default_laser_params(s_eff)
        fusion = p.fusion if p.fusion is not None else default_fusion_params(s_eff)
        # depth nearer than the matcher's cut, on demand (module docstring, "Near depth"): with it both models take
        # depth down to its limit; without it (off, or a near limit a person set) everything is as before
        self.near: NearDepth | None = None
        self._wide: DepthEstimator | None = None  # the matcher searching down to the near limit, made when first needed
        self._wide_why: str | None = None  # why it cannot be used (then near frames keep the ordinary depth)
        self._wide_info: dict | None = None  # where it ran (near_report)
        self._near_on = False  # the previous frame's switch (the hysteresis; forget_near)
        self._near_frames = [0, 0]  # frames checked, frames searched down to the near limit
        self._ray_start: float | None = None  # where the tracking models' ray cast starts now (_near_ray_start)
        self._start_wide = False  # a frame of the scan's start was searched wide (finish_start)
        if near_search_wanted(p, self.depth_params.min_depth_mm):
            z_near = near_limit_mm(self.K[0, 0], self.baseline, self.image_size[0])
            if z_near < self.depth_params.min_depth_mm:
                self.near = NearDepth(self.K, self.baseline, self.image_size, self.depth_params.min_depth_mm, z_near,
                                      far_mm=self.depth_params.max_depth_mm)
                # the models take depth down to the near limit; the tracking models' ray cast starts there on frames
                # searched wide only, on every other frame where it starts without the near depth (_near_ray_start)
                self._ray_start_ordinary = float(fusion.depth_min_mm)
                fusion = replace(fusion, depth_min_mm=min(float(fusion.depth_min_mm), self.near.z_min))
        # the reconstruction model keeps the whole scan and makes the mesh: always Open3D
        self.fusion_params = replace(fusion, model_backend="open3d")
        self.marker_params = p.markers if p.markers is not None else MarkerParams()
        self.track_filter_px = float(p.track_filter_px if p.track_filter_px is not None else default_track_filter_px(s_eff))
        tv = p.track_voxel_mm if p.track_voxel_mm is not None else max(2.0, self.fusion_params.voxel_mm)
        # the tracking model keeps fusion.model_backend (default "auto": the GPU volume when there is a GPU)
        # and, there, the short truncation (an explicit fusion.gpu_trunc_mult wins)
        self.track_fusion_params = replace(
            fusion, voxel_mm=float(tv),
            gpu_trunc_mult=TRACK_GPU_TRUNC_MULT if fusion.gpu_trunc_mult is None else fusion.gpu_trunc_mult,
            gpu_back_voxels=TRACK_GPU_BACK_VOXELS if fusion.gpu_back_voxels is None else fusion.gpu_back_voxels)
        if p.relock_search and self.track_fusion_params.relock_search_every is None:
            # the search after a long loss (PipelineParams.relock_search): the tracking model only
            self.track_fusion_params = replace(self.track_fusion_params, relock_search_every=RELOCK_SEARCH_EVERY)
        # the tracking filter works at the model's ray-cast resolution (module docstring)
        w, h = self.image_size
        rs = float(fusion.raycast_scale)
        self.track_size = (max(1, int(round(w * rs))), max(1, int(round(h * rs))))

        self._need_depth = p.mode == "markerless" or bool(p.integrate_depth)
        if p.mode == "markerless" and not p.integrate_depth:
            log.info("integrate_depth=False has no effect in markerless mode (the fused model is the tracking reference)")
        self.depth_estimator = DepthEstimator(self.K, self.baseline, self.depth_params) if self._need_depth else None
        self._depth_maker = self.depth_estimator  # the estimator that made the current frame's depth ("Near depth")
        self.cpu_defaults_full = s_eff >= CPU_DEFAULTS_MIN_SCALE  # "The CPU path's defaults" (module docstring)

        planes: dict[str, LaserPlane] = {}
        if p.use_lasers:
            planes = {n: pl for n, pl in (calib.lasers or {}).items() if is_line_name(n)}
            if not planes:
                log.info("no calibrated laser planes: laser triangulation is skipped")
        # a sheet that cannot measure depth (it passes nearly through a camera centre: ohs.vision.laser.LEVER_CANNOT_MM)
        # gives no laser points; it is told once here and in the report (process: report["lasers"]["left_out"]). Its line is still in
        # the picture, so the extraction below still looks for it: nothing of another laser's line may be lost to it,
        # and its plane still takes part in deciding which plane each point is on (laser_points' exclude): its line's
        # pixels must not be put on another sheet of its family. The lever is the one of the camera that measures (the
        # right image is used with the stereo check on).
        self.planes, self.planes_left_out = measuring_planes(planes, self.baseline, self.laser_params,
                                                             right_image=bool(self.laser_params.stereo_check))
        self._laser_planes = planes  # every laser plane: the labelling's (self.planes: those that give points)
        self._laser_skip = frozenset(self.planes_left_out)
        for name, why in self.planes_left_out.items():
            why.update(dict.fromkeys(LEFT_OUT_COUNTS, 0))  # what the rules for it dropped, over the scan (laser_points)
            log.warning("the %s laser cannot measure depth: its sheet passes %.1f mm from the camera that would measure "
                        "it (under %.0f mm); its line is left out of the laser points", name, why["lever_mm"],
                        LEVER_CANNOT_MM)
        # as many lines of a family in the image as the calibration has planes of it (four lasers: 2), each in the
        # family its line runs in (ohs.vision.laser.plane_family)
        per_family = lines_per_family(planes)
        if per_family != self.laser_params.lines_per_family:
            self.laser_params = replace(self.laser_params, lines_per_family=per_family)
        if per_family > 1:
            compiled_link_rows()  # numba's start (about a second; the first time ever it compiles) is paid here, not by a frame

        # reconstruction TSDF (raw depth) and, in markerless mode, the tracking TSDF (filtered depth).
        # The confidence TSDF only reconstructs: with track_filter_px=0 the model also tracks, so Open3D.
        self.markerless: MarkerlessTracker | ConfidenceTsdf | None = None
        self.has_confidence = False
        # the gap guard of the reconstruction, in px of the processed image
        self.gap_guard_px = (GUARD_PX_1280 * self.image_size[0] / 1280.0 if p.gap_guard_px is None
                             else float(p.gap_guard_px))
        # the guard by the matcher's doubt (the confidence TSDF only); None: off
        self.gap_guard_sigma_mm = (float(p.gap_guard_sigma_mm) if p.gap_guard_sigma_mm is not None
                                   and float(p.gap_guard_sigma_mm) > 0 else None)
        self.gap_guard_sigma_px = (SIGMA_GUARD_PX_1280 * self.image_size[0] / 1280.0 if p.gap_guard_sigma_px is None
                                   else float(p.gap_guard_sigma_px))
        self._guard_in_fuse = False  # True: the Open3D reconstruction, which gets its depth guarded here
        # how deep behind a surface the mesh model takes an observation in full (mm); None: the whole truncation
        self.thin_walls_mm: float | None = None
        # the mesh model's cut where a voxel is seen from opposite sides (mm); None: not used
        self.opposite_mm: float | None = None
        # fine mesh detail on thin walls (ENGINE_PLAN X5 step 2, ohs.app.fine_walls): when set, every frame the
        # confidence model fuses is also handed to it (its depth, sigma, pose), for a second, finer pass; None: off
        self.fused_spool: Any = None
        if model is not None and not self._need_depth:
            raise ValueError("this pipeline fuses no depth (marker mode without integrate_depth): it takes no model")
        if self._need_depth:
            single = p.mode == "markerless" and p.tracking and self.track_filter_px <= 0
            if model is None:
                self.markerless = self._make_recon(p.recon, single_model=single)
            elif isinstance(model, ConfidenceTsdf):
                model.set_camera(self.K, self.image_size, gap_guard_px=self.gap_guard_px,
                                 sigma_guard_px=self.gap_guard_sigma_px)
                self.markerless = model
            else:
                model.set_camera(self.K, self.image_size)
                self.markerless = model
            # the confidence TSDF guards inside; a model that also tracks keeps every pixel (dropping
            # them for the tracker moved the trajectory)
            self._guard_in_fuse = (self.gap_guard_px > 0 and not single
                                   and not isinstance(self.markerless, ConfidenceTsdf))
            self.has_confidence = isinstance(self.markerless, ConfidenceTsdf)
            self.thin_walls_mm = self.markerless.back_mm if self.has_confidence else None
            self.opposite_mm = self.markerless.opposite_mm if self.has_confidence else None
            if self.gap_guard_sigma_mm is not None and not self.has_confidence:
                log.info("gap_guard_sigma_mm is set, but this mesh is made by Open3D's model (no GPU, or recon "
                         "\"open3d\"), which fuses no sigma: the guard by the matcher's doubt is not used")
            if p.thin_walls == "on" and self.thin_walls_mm is None:
                log.warning("thin_walls is \"on\", but this mesh is made by Open3D's model (no GPU, or recon "
                            "\"open3d\"), which has no short band: the mesh is as with \"off\"")
        self.tracker: MarkerlessTracker | None = None
        if p.mode == "markerless" and p.tracking:
            if self.track_filter_px > 0:
                self.tracker = MarkerlessTracker(self.K, self.image_size, self.track_fusion_params)
            else:
                self.tracker = self.markerless
        self._resolve_tracking_defaults()
        self.markers: MarkerTracker | None = None
        if p.mode == "markers":
            self.markers = MarkerTracker(self.K, self.baseline, self.marker_params)

        self.gyro: GyroPredictor | None = None
        if p.mode == "markerless" and p.use_imu:
            if calib.imu is None:
                log.info("no IMU calibration: markerless tracking runs without a gyro prior")
            else:
                self.gyro = GyroPredictor(calib.imu)
        self.imu_judge: AccelJudge | None = None  # the accelerometer's vote on re-locks (PipelineParams.imu_judge)
        if self.gyro is not None and self.tracker is not None and p.imu_judge != "off":
            self.imu_judge = AccelJudge(calib.imu)
            self._attach_judge()

        self.cloud = LaserCloud()
        self._laser_pool: ThreadPoolExecutor | None = None  # made at the first frame with lasers
        self._prep_pool: ThreadPoolExecutor | None = None  # the helpers of prepare, made when first asked
        self._prep_lock = threading.Lock()
        self._prep_own = threading.local()  # each helper's own near check (its matcher keeps buffers)
        self._clip_rays: tuple[np.ndarray, np.ndarray] | None = None  # per-pixel ray grid of a clip plane, on first use
        self._track_filter_gpu: TrackingFilterGpu | None | bool = None  # None: not tried yet; False: CPU
        self.gpu_fallbacks: dict[str, str] = {}  # GPU stages that failed during the run (now on the CPU): stage -> reason
        self._hole_now: tuple[float, float] | None = None  # the hole factor of the frame's matcher (None: the model's)
        self._filter_pending: tuple | None = None  # (depth, the filter started for it), see _start_tracking_input
        self._ahead: _Ahead | None = None  # the next frame, its depth begun (process(ahead=...))
        # the depth kept between passes (module docstring; ohs.app.process.DepthCache), set by its pass; None: off
        self.depth_cache: Any = None
        self._calib_digest: bytes | None = None  # the rectification and calibration's part of the key, made once
        # the start of a scan tracks a second time on with_raw_depth (module docstring, "Detailed parts")
        self._probe: MarkerlessTracker | None = None
        self._probe_left = DETAIL_PROBE_FRAMES
        self._probe_res: TrackResult | None = None  # the detail probe's result for the frame just tracked
        # the scan's start (module docstring, "The scan's start"): the frames held back, None once it is over
        # (the GPU tracking model only: on the Open3D model the start (fit, first frame too) took an 8-frame test
        # recording 108 mm off, so without a GPU the setting is not used and the results are as before)
        self.start_frames = int(p.start_frames) if (p.mode == "markerless" and p.tracking and int(p.start_frames) > 1
                                                    and self.dual_model and self.model_backend == "gpu") else 0
        if int(p.start_frames) > 1 and not self.start_frames and self.dual_model:
            log.info("start_frames is set, but the tracking model is Open3D's (no GPU): the scan's start is not used")
        self._start: list[_Held] | None = [] if self.start_frames else None
        self._start_due = False
        self._held_now: _Held | None = None  # the frame being processed, when it is held back
        #: what the scan's start did (None: it was off or has not ended yet)
        self.start_report: dict | None = None
        # a re-lock on probation (module docstring, "A re-lock on probation"): on only with the separate tracking model
        self._probation_on = bool(p.relock_probation) and p.mode == "markerless" and p.tracking and self.dual_model
        if p.relock_probation and not self._probation_on:
            log.info("relock_probation is set, but this pipeline %s: no re-lock is put on probation",
                     "tracks on the mesh model itself (track_filter_px 0)" if p.mode == "markerless" and p.tracking
                     else "does not track markerless")
        self._probation_reset()
        #: detail mode on the CPU matcher's depth leaves its raw depth out this close (px) to a hole ("Detailed parts")
        hole = DETAIL_HOLE_PX_FLIP_1280 if self.depth_params.flip_average else DETAIL_HOLE_PX_1280
        self.detail_hole_px = int(round(hole * self.image_size[0] / NOMINAL_WIDTH))
        #: ... and this close (px) to the image border (PipelineParams.detail_border_px; 0: off)
        self.detail_border_px = int(round(float(p.detail_border_px or 0.0) * self.image_size[0] / NOMINAL_WIDTH))
        #: laser points dropped because they disagree with the frame's dense depth, per line
        self.laser_rejected: dict[str, int] = {}
        #: the points missing from the laser cloud for the bound of a level line's depth check, per line: they would be
        #: in it without the bound (LaserParams.depth_check_level_mm; laser_points' ``capped``). Counted when their frame's
        #: points are added, so not for a frame that adds none (not tracked), while laser_rejected has every frame's
        self.laser_capped: dict[str, int] = {}
        #: when a dict (set by the caller; None: not measured), each frame appends per line the signed
        #: distance of its laser points to the dense depth before the depth check (``laser_points``'s
        #: ``depth_gaps``, :func:`~ohs.vision.laser.depth_gap`): calibration health, FEATURE_PLAN H1
        self.laser_depth_gaps: dict[str, list[np.ndarray]] | None = None
        self._trajectory: list[tuple[float, np.ndarray, bool]] = []
        self._t_prev: float | None = None
        self._n_frames = 0
        self._n_ok = 0
        # the feature odometry (module docstring, "Feature odometry"): made when a scan first wakes it
        self.features: FeatureOdometry | None = None
        self._fo_awake = False
        self._fo_icp_run = 0  # frames in a row ICP tracked on the full border while awake
        self._fo_frame: tuple | None = None  # (left_r, right_r, laser futures) of the frame being processed
        # (left_r, right_r, lines, T_wc, t, valid share, frame number) of the last tracked frame
        self._fo_prev: tuple | None = None
        self._fo_run: tuple | None = None  # (position, frames, mm) since the last ICP pose, while awake
        self._fo_broken = False  # the odometry raised: off for the rest of the scan
        self._fo_valid = 1.0  # this frame's valid share of the depth the tracker tracks on (detail mode: raw)
        #: poses of this scan by where they came from: "icp" or "features" (markerless)
        self.pose_sources: dict[str, int] = {}
        #: laser points added at "features" poses, and the longest run of "features" frames
        self.features_laser_points = 0
        self.features_longest_run = 0
        self._fo_feat_run = 0
        #: the live picture start (enable_picture_start; ohs.track.picture_start): None, off (always in Make mesh)
        self._ps: Any = None
        self._closed = False
        log.info(
            "FramePipeline: %s, scale %.2f (%dx%d), depth %s, lasers %s, gyro prior %s, voxel %.1f mm, tracking %s",
            p.mode, p.scale, *self.image_size, "on" if self._need_depth else "off",
            "+".join(sorted(self.planes)) or "off", "on" if self.gyro is not None else "off",
            self.fusion_params.voxel_mm,
            (f"filtered depth (sigma {self.track_filter_px:.1f} px, filtered at {self.track_size[0]}x{self.track_size[1]}), "
             f"{self.track_fusion_params.voxel_mm:.1f} mm model, {self.model_status}"
             if self.dual_model else "raw depth" if p.mode == "markerless" else "markers"),
        )

    # ------------------------------------------------------------------ properties
    @property
    def mode(self) -> str:
        return self.params.mode

    @property
    def lasers_enabled(self) -> bool:
        return bool(self.planes)

    @property
    def gyro_enabled(self) -> bool:
        return self.gyro is not None

    @property
    def dual_model(self) -> bool:
        """True when markerless tracking uses its own (filtered-depth) TSDF."""
        return self.tracker is not None and self.tracker is not self.markerless

    @property
    def model_backend(self) -> str | None:
        """Backend of the markerless tracking model: ``"gpu"`` or ``"open3d"`` (``None`` in marker mode)."""
        return self.tracker.model_backend if self.tracker is not None else None

    @property
    def model_device(self) -> str | None:
        """Where the tracking model lives (GPU name or Open3D device); ``None`` in marker mode."""
        return self.tracker.model_device if self.tracker is not None else None

    @property
    def model_status(self) -> str:
        """Plain-language tracking-model choice, e.g. ``"GPU model on gfx1035 (384^3 voxels, 768 mm cube)"``."""
        if self.tracker is None:
            return ("no tracking model (frames come with poses)" if self.params.mode == "markerless"
                    else "no markerless tracking model (marker mode)")
        if not self.dual_model:
            return "Open3D model (single-model tracking makes the mesh)"
        return self.tracker.model_status

    def tracking_input(self, depth: np.ndarray) -> np.ndarray:
        """The tracking model's input: :func:`tracking_depth` of ``depth`` (sigma
        ``track_filter_px``), filtered at :attr:`track_size`, at the pipeline resolution. With a GPU
        (:func:`ohs.compute.get_device`) the filter runs there (:class:`ohs.track.filter_gpu.TrackingFilterGpu`,
        the same map to float rounding)."""
        pending, self._filter_pending = self._filter_pending, None
        f = self._track_filter_gpu
        if f is None:
            f = self._track_filter_gpu = self._make_track_filter_gpu(depth.shape)
        if f:
            try:
                if pending is not None and pending[0] is depth:
                    # collected already (_settle_filter, before the next frame's depth was begun)
                    return pending[1] if isinstance(pending[1], np.ndarray) else f.finish(pending[1])
                del pending  # for another map: waited for and dropped
                return f(depth)
            except Exception as exc:  # noqa: BLE001 - a GPU failure must not stop the scan
                log.warning("tracking filter on the GPU failed (%s); filtering on the CPU", exc)
                self._track_filter_gpu = False
                self.gpu_fallbacks.setdefault("track_filter", str(exc))
        return tracking_depth(depth, self.track_filter_px, work_size=self.track_size)

    def warm_up(self) -> None:
        """Make ready what the first frame needs on the graphics card, so that a live scan does not stand still at its
        start: the matcher and the tracking filter build their programs (about 1 s where the driver has not kept them,
        as after an update; the camera moves on meanwhile and the scan could lose its place). The near search's
        program is built too, without its memory: its matcher is made at the first near frame. Changes no result."""
        est = self.depth_estimator
        if est is None:
            return
        w, h = self.image_size
        est.warm_up(w, h)
        if self._track_filter_gpu is None and self.dual_model and self.params.mode == "markerless":
            self._track_filter_gpu = self._make_track_filter_gpu((h, w))
        if self.near is not None and est.backend == "gpu":
            twin = DepthEstimator(self.K, self.baseline, self._wide_params())
            try:
                twin.warm_up(w, h, buffers=False)
            finally:
                twin.close()

    def _start_tracking_input(self, depth: np.ndarray) -> None:
        """Start the GPU tracking filter of ``depth``, the map the depth estimator just returned,
        without waiting for it: :meth:`tracking_input` of the same array then only collects it, and
        the device filters while the frame goes on on the host. Where the matcher left the map on
        the same device, the filter reads it there and nothing is uploaded. Does nothing without
        the GPU filter; a failure here is left to :meth:`tracking_input`, which filters again."""
        self._filter_pending = None
        f = self._track_filter_gpu
        if f is None:
            f = self._track_filter_gpu = self._make_track_filter_gpu(depth.shape)
        if not f:
            return
        try:
            maker = self._depth_maker  # the frame's own matcher: its device buffer holds this frame's depth
            on_dev = maker.device_depth() if maker is not None else None
            src = on_dev[1] if on_dev is not None and on_dev[0] is f.dev else depth
            self._filter_pending = (depth, f.start(src))
        except Exception as exc:  # noqa: BLE001
            log.debug("the tracking filter could not be started ahead (%s)", exc)

    def depth_same_at_given_poses(self) -> bool:
        """Whether a pass with these settings at given poses (tracking off: ``ohs.app.process`` with ``poses``, the
        fuses of Straighten and Build the surface) makes the same depth of a frame as this pipeline, so that it can use
        the depth this one keeps (module docstring, "Depth kept between passes"). They differ in one setting today:
        ``DepthParams.flip_average`` left None is resolved on for a tracked pass on the processor's path only
        (:meth:`_resolve_tracking_defaults`: a pass at given poses has no tracking model, so it resolves it off)."""
        if self.depth_estimator is None:
            return False
        given = self.params.depth.flip_average if self.params.depth is not None else None
        later = bool(given) if given is not None else False
        return bool(self.depth_estimator.params.flip_average) == later

    def _depth_settings_digest(self, est: DepthEstimator | None = None, wide: bool = False) -> bytes:
        """What makes a frame's depth besides its pictures (module docstring, "Depth kept between passes"), digested:
        the matcher's settings, backend and device now, sigma or not; the rectification's maps and the stereo
        calibration (made once). ``est``: the matcher that makes the frame (None: the ordinary one), ``wide``: the near
        search's, described from the ordinary one without making it (a pass that finds every frame kept never makes
        it). The near search ("Near depth") adds its own entry, so that no depth kept under another key (an ordinary search, the first form
        of the near depth) is used for a frame searched down to the near limit, and an ordinary frame's key is the same
        as without the near depth."""
        # taken once, at the first frame: the rectifier and the calibration do not change in a pass. Code that changed
        # them in place would have to set self._calib_digest = None, or a kept depth could be used for the old ones
        if self._calib_digest is None:
            h = hashlib.blake2b(digest_size=16)
            r = self.rectifier
            for a in (*r._map_l, *r._map_r):
                a = np.ascontiguousarray(a)
                h.update(repr((a.shape, a.dtype.str)).encode())
                h.update(memoryview(a).cast("B"))
            h.update(repr((int(r._interp), tuple(self.image_size), float(self.baseline))).encode())
            h.update(np.asarray(self.K, dtype=np.float64).tobytes())
            st = self.calib.stereo
            for name in ("K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q"):
                h.update(np.asarray(getattr(st, name), dtype=np.float64).tobytes())
            self._calib_digest = h.digest()
        wide = wide or (est is not None and est is not self.depth_estimator)
        main = self.depth_estimator
        params = self._wide_params() if wide else main.params  # the near search: the ordinary one's, its near end
        what = {"params": asdict(params), "backend": main.backend, "device": main.device,
                "sigma": bool(self.has_confidence), "type": type(main).__name__}
        if wide:  # searched down to the near limit ("Near depth"); an ordinary frame: the key as before
            what["near"] = ["wide", self.near.cut, self.near.z_min, NEAR_VERSION]
        what = json.dumps(what, sort_keys=True, default=str)
        return self._calib_digest + hashlib.blake2b(what.encode(), digest_size=16).digest()

    def kept_depth_keys(self, frame: Any) -> list[str]:
        """The keys ``frame``'s depth may be looked up under in :attr:`depth_cache` with the settings as they are now
        (module docstring, "Depth kept between passes"): the ordinary matcher's, and the near search's when there is
        one (which of the two a frame needs is known only in its turn). May be called from another thread while a
        frame is processed: a setting that changes meanwhile only gives a key that is not asked for."""
        digest = _frame_digest(frame)
        wide = (False,) if self.near is None or self._wide_why is not None else (False, True)
        return [_cache_key(int(frame.index), digest, self._depth_settings_digest(wide=w)) for w in wide]

    def _settle_filter(self) -> None:
        """Wait for a started tracking filter now (:meth:`tracking_input` then takes its map as it is): before the
        next frame's depth is begun, which overwrites the matcher's depth buffer the filter may read. A failure is
        left to :meth:`tracking_input`, which filters again."""
        pending = self._filter_pending
        f = self._track_filter_gpu
        if pending is None or isinstance(pending[1], np.ndarray) or not f:
            return
        try:
            self._filter_pending = (pending[0], f.finish(pending[1]))
        except Exception as exc:  # noqa: BLE001
            self._filter_pending = None
            log.debug("the tracking filter started ahead failed (%s)", exc)

    # ------------------------------------------------------------------ depth one frame ahead (module docstring)
    @property
    def ahead_frame(self) -> Any:
        """The frame whose depth was begun ahead (``process(..., ahead=...)``) and not used yet, or None."""
        return None if self._ahead is None else self._ahead.frame

    def drop_ahead(self) -> None:
        """Collect the depth begun ahead and drop it (it is used for no frame)."""
        a, self._ahead = self._ahead, None
        if a is not None:
            est = a.est if a.est is not None else self.depth_estimator
            if est is not None:
                est.drop()

    def _start_ahead(self, ahead: Callable[[], Any], tim: dict[str, float]) -> None:
        """Ask ``ahead`` for the next frame and begin its depth. Whatever goes wrong here leaves the next frame to
        be made in its own ``process`` (where it fails, if it does, on its own), never this frame. The near check of
        that frame runs first ("Near depth"; the switch's memory is this frame's, as in that frame's own ``process``),
        so that the job runs on the matcher the frame needs."""
        t0 = time.perf_counter()
        try:
            nxt = ahead()
            if nxt is None:
                return
            t0 = time.perf_counter()
            self._settle_filter()
            left_r, right_r = self._rectified(nxt)
            rect_ms = _ms(t0)
            nc = None
            if self.near is not None:  # kept beside the depth like a check made in the frame's own turn
                nc = self._near_check(left_r, right_r, nxt, _frame_digest(nxt) if self.depth_cache is not None else None)
            est = self._estimator_for(nc)
            job = est.start(left_r, right_r, sigma=self.has_confidence)
        except Exception as exc:  # noqa: BLE001
            log.debug("the next frame's depth could not be begun ahead (%s)", exc)
            return
        self._ahead = _Ahead(nxt, left_r, right_r, job, rect_ms, est, nc)
        tim["depth_ahead_start"] = _ms(t0)

    # ------------------------------------------------------------------ a frame prepared before its turn
    def prepare(self, frame: Any, lasers: bool = True, near: bool = True) -> None:
        """Have what ``frame``'s pictures and the settings alone decide made by helper threads, for the ``process`` or
        :meth:`laser_frame` of this same frame object to come (module docstring, "A frame prepared before its turn").
        It never waits and may be called from the thread that reads the frames. ``lasers``: its lines are looked for;
        ``near``: its near check is wanted. The results stay with the frame: as many are held as the caller holds
        frames. The pictures are made read-only (:func:`digest_once`); a frame whose pictures are parts of another
        array is left alone. On a closed pipeline nothing is done."""
        once = getattr(frame, "_digest_once", None)
        if once is None or not once.holds(frame):
            digest_once(frame)
            once = getattr(frame, "_digest_once", None)
            if once is None or not once.holds(frame):
                return
        lp = replace(self.laser_params)
        with self._prep_lock:
            if self._closed:
                return
            if self._prep_pool is None:
                n = max(1, min(PREPARE_THREADS, (os.cpu_count() or 1) - 2))
                self._prep_pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="ohs-prepare")
            pool, near_of = self._prep_pool, self.near
            # the pair first: the helpers take the work in order, so what waits for the pair never holds it up
            pair = pool.submit(_timed, self.rectifier.rectify, frame.left, frame.right)
            job = _Prepared(once, self.rectifier, lp, None if near_of is None else near_of.limits, pair)
            if near and near_of is not None and self.depth_estimator is not None:
                job.near = pool.submit(self._measure_near, near_of, pair, frame)
            if lasers and self.planes:
                def find(side: int) -> tuple[LaserLines, float]:
                    img = pair.result()[0][side]
                    return _timed(extract_laser_lines, img, lp)

                job.lines = (pool.submit(find, 0), pool.submit(find, 1) if lp.stereo_check else None)
        frame._prepared = job

    def _measure_near(self, near: NearDepth, pair: Future, frame: Any) -> NearCheck | None:
        """In a helper thread: the near check of a frame, its switch not to be used; None when an earlier pass kept it."""
        left_r, right_r = pair.result()[0]
        cache = self.depth_cache
        if cache is not None and cache.has_near(self._near_key(frame, _frame_digest(frame))):
            return None
        own = getattr(self._prep_own, "near", None)
        if own is None or own.limits != near.limits:
            own = self._prep_own.near = near.twin()
        return own.check(left_r, right_r)

    def _prepared(self, frame: Any) -> _Prepared | None:
        """What was prepared of this very frame, when its pictures are still those it was made of."""
        job = getattr(frame, "_prepared", None)
        return job if job is not None and job.rectifier is self.rectifier and job.pictures.holds(frame) else None

    def _rectified(self, frame: Any) -> tuple[np.ndarray, np.ndarray]:
        """A frame's rectified pair, prepared or made now."""
        job = self._prepared(frame)
        got = _taken(job.pair) if job is not None else None
        return got[0] if got is not None else self.rectifier.rectify(frame.left, frame.right)

    def _begin_lines(self, frame: Any, left_r: np.ndarray, right_r: np.ndarray) -> tuple[Future, Future | None]:
        """The laser lines of a frame's two pictures, looked for in the laser threads (which take what was prepared)."""
        if self._laser_pool is None:
            self._laser_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ohs-laser")
        job = self._prepared(frame)
        ahead = job.lines if job is not None and job.laser == self.laser_params else (None, None)
        return (self._laser_pool.submit(_lines_ahead, ahead[0], left_r, self.laser_params),
                self._laser_pool.submit(_lines_ahead, ahead[1], right_r, self.laser_params)
                if self.laser_params.stereo_check else None)

    # ------------------------------------------------------------------ near depth (module docstring)
    def _match(self, est: DepthEstimator, mine: _Ahead | None, left_r: np.ndarray, right_r: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray | None]:
        """A frame's depth (and sigma with the confidence model, else None) from ``est``: the job begun ahead
        (``mine``), or matched now."""
        if mine is not None:
            return est.collect(mine.job)
        if self.has_confidence:
            return est.compute_with_sigma(left_r, right_r)
        return est.compute(left_r, right_r), None

    def _near_check(self, left_r: np.ndarray, right_r: np.ndarray, frame: Any, frame_digest: bytes | None) -> Any:
        """A frame's near check with the switch's memory as it is now. With the depth kept between passes
        (``frame_digest``: the frame's, None without) the check an earlier pass made of the same pictures is read
        instead of made again, and a check made here is kept: what it measures (share, picture, agree) depends on the
        pictures, the rectification and the near search's limits only; the switch is taken from the memory each time."""
        cache = self.depth_cache
        if cache is None or frame_digest is None:
            return self._near_measured(left_r, right_r, frame)
        t0 = time.perf_counter()
        key = self._near_key(frame, frame_digest)
        got = cache.get_near(key)
        if got is not None:
            return NearCheck(got[0], got[1], NearDepth.wanted(got[0], got[1], self._near_on), _ms(t0), got[2])
        nc = self._near_measured(left_r, right_r, frame)
        cache.put_near(key, nc.share, nc.picture, nc.agree)
        return nc

    def _near_measured(self, left_r: np.ndarray, right_r: np.ndarray, frame: Any) -> Any:
        """A near check measured ahead (:meth:`prepare`), its switch from the memory as it is now, or made now."""
        job = self._prepared(frame)
        if job is not None and job.near is not None and job.limits == self.near.limits:
            t0 = time.perf_counter()
            nc = _taken(job.near)
            if nc is not None:
                return replace(nc, on=NearDepth.wanted(nc.share, nc.picture, self._near_on), ms=_ms(t0))
        return self.near.check(left_r, right_r, self._near_on)

    def _near_key(self, frame: Any, frame_digest: bytes) -> str:
        """The key a frame's near check is kept under (``DepthCache.put_near``)."""
        self._depth_settings_digest()  # makes the rectification and calibration's digest
        h = hashlib.blake2b(digest_size=20)
        h.update(f"near{NEAR_VERSION}:{int(frame.index)}:".encode())
        h.update(frame_digest)
        h.update(self._calib_digest)
        h.update(repr(self.near.limits).encode())
        return h.hexdigest()

    def _estimator_for(self, nc: Any) -> DepthEstimator:
        """The matcher for a frame whose near check is ``nc``: the near search when it is switched on and can be had,
        else the ordinary one."""
        if nc is not None and nc.on:
            wide = self._wide_matcher()
            if wide is not None:
                return wide
        return self.depth_estimator

    def _wide_matcher(self) -> DepthEstimator | None:
        """The ordinary matcher's twin searching down to the near limit, made at the first frame that needs it, on
        the ordinary one's processor or graphics card (never the processor when that one is on the card); None when
        it cannot be had (logged once, :meth:`near_report`)."""
        if self._wide is not None or self._wide_why is not None:
            return self._wide
        main = self.depth_estimator
        if self.near is None or main is None:
            return None
        try:
            est = DepthEstimator(self.K, self.baseline, self._wide_params())
        except Exception as exc:  # noqa: BLE001
            return self._no_wide(f"it could not be made ({exc})")
        if est.backend != main.backend:
            est.close()
            return self._no_wide(f"it cannot run on the graphics card ({est.backend_note})")
        est.cpu_fallback = main.backend == "cpu"
        self._wide = est
        self._wide_info = {"backend": est.backend, "device": est.device, "disparities": int(est.num_disparities)}
        return est

    def _wide_params(self) -> DepthParams:
        """The near search's settings: the ordinary matcher's, searching down to the near limit, on its backend."""
        main = self.depth_estimator
        return replace(main.params, min_depth_mm=float(self.near.z_min), backend=main.backend)

    def _no_wide(self, why: str, est: DepthEstimator | None = None) -> None:
        """The near search cannot be used: near frames keep the ordinary depth from now on (logged once)."""
        if est is not None:
            try:
                est.close()
            except Exception:  # noqa: BLE001 - it failed already; nothing of it is used again
                pass
        self._wide, self._wide_why = None, str(why)
        log.warning("depth nearer than %.0f mm: the matcher's search down to %.0f mm %s; frames seen that near keep "
                    "the ordinary depth", self.near.cut, self.near.z_min, why)
        return None

    def forget_near(self) -> None:
        """Forget the previous frame's near switch (module docstring, "Near depth"): the next frame is no ordinary
        successor of the last one (a rewind, a cut in the recording; :meth:`reset` and :meth:`mark_lost` do it too)."""
        self._near_on = False

    def free_near(self) -> None:
        """Give back the near search's matcher (its memory on the graphics card) when no frame follows; a frame that
        needs it later makes it again."""
        self.drop_ahead()
        if self._wide is not None:
            self._wide.close()
            self._wide = None
        self._depth_maker = self.depth_estimator

    @property
    def near_end_mm(self) -> float:
        """The nearest depth this pipeline's frames reach (mm): the near search's limit while it can be had ("Near
        depth"), else the matcher's own near limit (near search off, marker mode, a limit a person set, or the near
        search's matcher could not be had: ``near_report()["why_not"]``). The live gauge's "too close" follows it."""
        if self.near is not None and self._wide_why is None:
            return float(self.near.z_min)
        return float(self.depth_params.min_depth_mm)

    def near_report(self) -> dict:
        """What the near depth did in this scan: on or off, the cut and the effective near limit (mm), frames checked
        and searched down to it, where that search ran, and why it could not, if so."""
        if self.near is None:
            return {"on": False, "near_limit_mm": self.near_end_mm}
        out = {"on": True, "cut_mm": self.near.cut, "near_limit_mm": round(self.near_end_mm, 2),
               "frames_checked": self._near_frames[0], "frames_wide": self._near_frames[1]}
        if self._wide_info is not None:
            out["wide_matcher"] = dict(self._wide_info)
        if self._wide_why is not None:
            out["why_not"] = self._wide_why  # near_limit_mm is then the matcher's own: what the frames reached
        return out

    def _near_ray_start(self, wide: bool | None = None) -> None:
        """Where the tracking models' ray cast starts (module docstring, "Near depth"; near6): at the near limit on a
        frame searched down to it (``wide``), else where it starts without the near depth, so that a frame with
        ordinary depth is tracked exactly as with the near depth off. ``None``: the current start again, for a tracker
        made during the frame. The models' other depth limits stay the near limit's: they mask depth values, and an
        ordinary frame has none nearer than the matcher's cut. The GPU volume is centred as without the near depth."""
        if self.near is None:
            return
        if wide is not None:
            self._ray_start = float(self.near.z_min) if wide else self._ray_start_ordinary
        z = self._ray_start
        if z is None:
            return
        for trk in (self.tracker, self._probe):
            p = getattr(trk, "params", None)
            if p is None or not hasattr(p, "depth_min_mm"):
                continue
            if float(p.depth_min_mm) != z:
                trk.params = replace(p, depth_min_mm=z)  # the Open3D ray cast's start (and its depth mask)
            g = getattr(trk, "_gpu", None)
            if g is not None:  # our own GPU volume: only the limit its ray cast is given changes
                g.depth_min_mm = z
                g.center_depth_mm = 0.5 * (self._ray_start_ordinary + float(g.depth_max_mm))

    def _make_track_filter_gpu(self, shape: tuple[int, ...]) -> TrackingFilterGpu | bool:
        """The GPU tracking filter for depth maps of ``shape``, or ``False`` (no GPU, or sizes it can't do)."""
        from ohs import compute  # noqa: PLC0415

        in_size = (int(shape[1]), int(shape[0]))
        if self.track_filter_px <= 0 or not TrackingFilterGpu.supports(in_size, self.track_size):
            return False
        dev = compute.get_device()
        if dev is None:
            return False
        try:
            return TrackingFilterGpu(dev, in_size, self.track_size, self.track_filter_px)
        except Exception as exc:  # noqa: BLE001
            log.warning("no tracking filter on the GPU (%s); filtering on the CPU", exc)
            return False

    @property
    def n_frames(self) -> int:
        """Frames processed since construction or the last :meth:`reset`."""
        return self._n_frames

    @property
    def n_tracked(self) -> int:
        """Frames whose pose was found (and which were fused)."""
        return self._n_ok

    # ------------------------------------------------------------------ input
    def add_imu(self, samples: list[ImuSample]) -> None:
        """Buffer IMU samples (``t_host`` in the IMU host clock, raw gyro in the IMU frame).

        Ignored when the gyro prior is off (no IMU calibration, ``use_imu=False`` or marker mode).
        Samples must arrive before the frames they cover (the buffer keeps the last 10 s).
        """
        if self.gyro is not None and samples:
            self.gyro.add(samples)
        if self.imu_judge is not None and samples:
            self.imu_judge.add(samples)

    def _attach_judge(self, handover: bool = False) -> None:
        """The IMU's judge goes with the tracker that tracks (made, or swapped in by the hand-over to the raw depth or
        the start's window rule); ``handover``: the other tracker's poses are not carried over."""
        judge = getattr(self, "imu_judge", None)
        if judge is None or not isinstance(self.tracker, MarkerlessTracker):
            return
        if handover:
            judge.handover()
        self.tracker.imu_judge = judge

    def add_imu_arrays(self, t_host: np.ndarray, gyro: np.ndarray, accel: np.ndarray | None = None) -> None:
        """Like :meth:`add_imu` with arrays (``RecordingReader.imu_arrays()`` style); ``accel`` for the IMU's vote."""
        if self.gyro is not None and len(t_host):
            self.gyro.add_arrays(t_host, gyro)
        if self.imu_judge is not None and accel is not None and len(t_host):
            self.imu_judge.add_arrays(t_host, gyro, accel)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("FramePipeline is closed")

    # ------------------------------------------------------------------ processing
    def process(self, frame: StereoFrame, pose: np.ndarray | None = None,
                clip_plane: tuple[np.ndarray, float] | None = None, lasers: bool = True,
                ahead: Callable[[], Any] | None = None) -> FrameResult:
        """Process one raw stereo frame (``t_host`` = camera timestamp).

        ``ahead`` (optional): a function that gives the next frame (or None), asked once just before this
        frame is tracked; that frame's depth is begun meanwhile and used by the next ``process`` of the same
        frame object (module docstring, "Depth one frame ahead"). An error here drops it."""
        try:
            return self._process(frame, pose, clip_plane, lasers, ahead)
        except BaseException:
            self.drop_ahead()
            raise

    def _process(self, frame: StereoFrame, pose: np.ndarray | None, clip_plane: tuple[np.ndarray, float] | None,
                 lasers: bool, ahead: Callable[[], Any] | None) -> FrameResult:
        """:meth:`process`.

        ``pose`` (optional, 4x4 ``T_wc``) skips tracking and fuses the frame at that pose, e.g. to
        reprocess with poses known from elsewhere. ``clip_plane`` (optional, ``(n, d)`` in this
        frame's camera frame C, mm): only what lies in the half-space ``n . X + d > 0`` is kept;
        the depth elsewhere is set to 0 (no measurement) before anything is fused, and laser
        points elsewhere are dropped. It may instead be anything with a ``keep(P)`` method that
        says which camera-frame points ``P`` (..., 3) are kept (a scan's table map seen from this
        frame, :meth:`ohs.mesh.support.SupportMap.in_camera`). A merge uses it to leave out the
        table a part lay on. ``lasers=False``: no laser line is looked for in this frame (a frame
        that holds the dots only, frames in turn: it has no lines, so it could only find false
        ones); everything else is as with the lasers.
        Raises ``ValueError`` if the raw image size does not match the calibration.
        """
        self._check_open()
        p = self.params
        t = float(frame.t_host)
        tim: dict[str, float] = {}
        extra: dict = {}
        n_fallbacks = len(self.gpu_fallbacks)
        t_start = time.perf_counter()
        self._held_now = None
        self._prob_now = None
        mine = self._ahead  # this frame's depth begun ahead: used only for this same frame object
        if mine is not None and mine.frame is not frame:
            self.drop_ahead()
            mine = None
        mine_near = mine.near if mine is not None else None  # its near check, made before its job began
        mine_est = (mine.est or self.depth_estimator) if mine is not None else None
        if mine is not None and (mine_est is None or mine_est.pending is not mine.job):
            # its depth was dropped meanwhile (another call on the estimator, e.g. the live preview's ViewTools, drops
            # a pending job): the frame is made now, as if nothing had been begun
            mine = None
        self._ahead = None

        if mine is not None:
            left_r, right_r = mine.left_r, mine.right_r
            tim["rectify"] = mine.rectify_ms
            extra["depth_ahead"] = True
        else:
            t0 = time.perf_counter()
            left_r, right_r = self._rectified(frame)
            tim["rectify"] = _ms(t0)
        if self._ps is not None and pose is None and p.mode == "markerless" and self.tracker is not None:
            self._ps_begin(left_r, t)  # the picture start runs beside the depth, collected when the tracker runs

        # the laser lines are extracted in two CPU threads while the depth runs (on the GPU, or in
        # SGBM's own threads) and, when they take longer than it, while the frame is tracked
        futs = None
        if self.planes and lasers:
            futs = self._begin_lines(frame, left_r, right_r)

        depth = sigma = seen = None
        cache_key = kept = kept_put = None
        cache = self.depth_cache
        frame_digest = _frame_digest(frame) if cache is not None and self.depth_estimator is not None else None
        near_wide: bool | None = None  # this frame searched down to the near limit (None: no near search)
        if self.depth_estimator is not None:
            nc = None
            if self.near is not None:  # which search this frame gets (module docstring, "Near depth")
                if mine_near is not None:  # checked ahead; the switch from the memory as it is now (an untracked frame
                    # since then has cleared it), so that the frame switches as in its own turn
                    nc = replace(mine_near, on=NearDepth.wanted(mine_near.share, mine_near.picture, self._near_on))
                else:
                    nc = self._near_check(left_r, right_r, frame, frame_digest)
                tim["near_check"] = nc.ms  # with a depth begun ahead it was paid while the frame before was tracked
                self._near_on = nc.on
                self._near_frames[0] += 1
            # the near search wanted (and not known to fail): a depth kept for the frame is looked up without making
            # its matcher, so a pass at given poses that finds every frame kept never makes it
            want_wide = nc is not None and nc.on and self._wide_why is None
            if mine is not None and (mine_est is not self.depth_estimator) != want_wide:  # begun on the other matcher
                mine_est.drop()
                mine = None
            t0 = time.perf_counter()
            if cache is not None:  # the depth kept by an earlier pass (module docstring)
                settings = self._depth_settings_digest(wide=want_wide)
                cache_key = _cache_key(int(frame.index), frame_digest, settings)
                if mine is None:  # a depth begun ahead is collected, and kept below like any other
                    kept = cache.get(cache_key, int(frame.index))
            if kept is not None:
                depth, sigma = kept[0], kept[1]
                est = self.depth_estimator  # its device buffer is not this frame's: the filter uploads the map
                est.forget_device_depth()
            else:  # with a depth begun ahead, tim["depth"] is what is left to wait for
                est = self._estimator_for(nc)
                if mine is not None and mine_est is not est:  # its matcher could not be had after all
                    mine_est.drop()
                    mine = None
                try:
                    depth, sigma = self._match(est, mine, left_r, right_r)
                except Exception as exc:  # noqa: BLE001 - only the near search's own failure is caught here
                    if est is self.depth_estimator:
                        raise
                    self._no_wide(f"failed ({exc})", est)
                    est, cache_key = self.depth_estimator, None
                    depth, sigma = self._match(est, None, left_r, right_r)
            self._depth_maker = est
            if self.has_confidence:
                # the frame is fused with the hole factor of the matcher that made its sigma (REVIEW F7)
                prof = (kept[2] if kept is not None else est.sigma_profile) or "cpu"
                extra["depth_profile"] = prof
                sm = SIGMA_MODELS[prof]
                self._hole_now = (sm.hole_amp, sm.hole_r_px)
            tim["depth"] = _ms(t0)
            if nc is not None:
                wide = want_wide if kept is not None else est is not self.depth_estimator
                near_wide = bool(wide)
                self._near_frames[1] += int(wide)
                if wide or nc.share > 0:
                    extra["near"] = {"share": round(nc.share, 4), "wide": wide}
                    if nc.on and not wide:
                        extra["near"]["why_not"] = self._wide_why
            if cache_key is not None and kept is None:
                # kept below if the frame is tracked (the later passes fuse tracked frames only); not if the matcher's
                # settings changed while it ran (a fallback to the processor): the key then names other settings
                if self._depth_settings_digest(est, wide=est is not self.depth_estimator) != settings:
                    cache_key = None
                else:
                    kept_put = (depth, sigma, est.sigma_profile if self.has_confidence else None)
            if self.depth_estimator.gpu_failure is not None and "depth" not in self.gpu_fallbacks:
                self.gpu_fallbacks["depth"] = self.depth_estimator.gpu_failure
                self._matcher_fell_back()
                if self._wide is not None and self._wide.backend != self.depth_estimator.backend:
                    # the near search is made again on the processor, with the settings the ordinary one now has
                    self._wide.close()
                    self._wide = None
                    self._depth_maker = self.depth_estimator  # (no device buffer now: the filter uploads the map)
            if clip_plane is not None:
                # the depth as the camera saw it stays for what judges the frame's depth as a whole: the
                # fusion's gap guard (_fuse) and the laser points' depth check. What the clip leaves out
                # was measured, and is no patch the matcher could not match
                seen = depth
                depth = self._clip_depth(depth, clip_plane)
            # the tracking filter starts now and is collected when the frame is tracked
            # (tracking_input): track_filter is how long the frame then still waits for it.
            # (Not with a clip plane: the filter would start from the matcher's own, unclipped map.)
            elif self.dual_model and (pose is not None or p.mode == "markerless"):
                self._start_tracking_input(depth)

        # The lines are needed only for the laser points, and those need the depth but not the
        # pose. So the frame does not wait for the lines here (with four lasers their extraction
        # outlasts the depth): a laser thread collects them and triangulates the points while the
        # frame is tracked and fused. After tracking the frame waits for what is left of that:
        # laser_extract is the part of the wait until the lines are there, laser_triangulate the
        # rest (the points, and adding them to the cloud); laser_extract_cpu and
        # laser_triangulate_cpu are the work's own times
        fut_pts = None
        rejected: dict[str, int] = {}
        capped: dict[str, np.ndarray] = {}  # the points the bound of a level line's depth check took (laser_points)
        dropped: dict[str, dict[str, int]] = {}  # what the rules for a sheet left out dropped (laser_points)
        gaps: dict[str, list[np.ndarray]] | None = {} if self.laser_depth_gaps is not None else None
        if futs is not None:
            fut_pts = self._laser_pool.submit(_lines_then_points, futs, partial(
                laser_points, left_r, right_r, self.K, self.baseline, self._laser_planes, self.laser_params,
                depth=depth if seen is None else seen, depth_sigma=sigma, rejected=rejected, depth_gaps=gaps,
                exclude=self._laser_skip, left_out_counts=dropped, capped=capped))

        ahead_at_ray = False
        if ahead is not None and self.depth_estimator is not None:  # the next frame's depth, while this one is tracked
            if pose is None and p.mode == "markerless" and getattr(self.tracker, "_gpu", None) is not None:
                # behind this frame's ray cast on the graphics card, not before it: the tracker begins it when its
                # ray cast is queued (MarkerlessTracker.after_ray_start), and it is begun below if it queued none
                self.tracker.after_ray_start = partial(self._start_ahead, ahead, tim)
                ahead_at_ray = True
            else:
                self._start_ahead(ahead, tim)

        if near_wide is not None:  # the tracking models' ray cast starts as this frame's depth reaches ("Near depth")
            self._near_ray_start(near_wide)
            if self._start is not None:
                self._start_wide |= near_wide
        t0 = time.perf_counter()
        if pose is not None:
            T = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            track = TrackResult(T.copy(), True, {"method": "external"})
            if self.dual_model and depth is not None:
                self.tracker.integrate(self.tracking_input(depth), None, T)
            self._fuse(depth, T, t, tim, sigma, seen=seen)
        elif p.mode == "markerless":
            if self.tracker is None:
                raise ValueError("this pipeline does not track (PipelineParams.tracking=False): pass the frame's pose")
            if p.feature_odometry:  # the odometry's pictures of this frame (only with the option on)
                self._fo_frame = (left_r, right_r, futs)
            try:
                track = self._track_markerless(depth, t, tim, extra, sigma)
            finally:
                late = None
                if ahead_at_ray and self.tracker is not None:
                    late, self.tracker.after_ray_start = self.tracker.after_ray_start, None
            if late is not None:  # no ray cast was queued (a first frame, a lost one): begun now
                late()
            self._fo_frame = None
            if self._ps is not None:
                w = self._ps.take_wait()
                if w is not None:  # what the frame waited for the step (inside "track")
                    tim["picture_start_wait"] = w
                why = self._ps.after_frame(self.tracker, track, depth, t)
                if why is not None and isinstance(track.info, dict):
                    track.info.setdefault("start", "prediction")
                    track.info["picture_start_why"] = why
        else:
            track = self.markers.track(left_r, right_r, t)
            if track.ok:
                self._fuse(depth, track.T_wc, t, tim, sigma, seen=seen)
        tim["track"] = _ms(t0)
        self._t_prev = t
        if not track.ok:  # the near switch's memory is that of tracked frames only: a pass at given poses never sees
            self._near_on = False  # this frame, and forgets it after the gap ("Near depth"; ohs.app.process)
        if kept_put is not None and cache_key is not None and track.ok:  # handed to the cache's writer thread
            self.depth_cache.put(cache_key, int(frame.index), *kept_put)

        pts: dict[str, np.ndarray] = {}
        lines = lines_r = None
        if fut_pts is not None:
            t0 = time.perf_counter()
            lines, lines_r, pts, tim["laser_extract_cpu"], tim["laser_triangulate_cpu"], t_lines = fut_pts.result()
            for name, n in rejected.items():
                self.laser_rejected[name] = self.laser_rejected.get(name, 0) + n
            self._add_left_out_counts(dropped)
            if gaps and self.laser_depth_gaps is not None:
                for name, arrs in gaps.items():
                    self.laser_depth_gaps.setdefault(name, []).append(np.concatenate(arrs))
            if clip_plane is not None:
                pts = {name: self._clip_points(P, clip_plane) for name, P in pts.items()}
                capped = {name: self._clip_points(P, clip_plane) for name, P in capped.items()}
            took = {name: len(P) for name, P in capped.items() if len(P)}
            if self._held_now is not None:  # the scan's start: added at the frame's pose when the start is over
                self._held_now.pts, self._held_now.took = pts, took
            elif self._prob_now is not None:  # a re-lock on probation: added when it has proven itself
                self._prob_now.pts, self._prob_now.took = pts, took
            elif track.ok:
                self._add_points(pts, track.T_wc, t, took)  # all lines at once: the frame counts once
            wait = _ms(t0)
            tim["laser_extract"] = min(wait, max(0.0, 1e3 * (t_lines - t0)))
            tim["laser_triangulate"] = wait - tim["laser_extract"]
            tim["laser"] = tim["laser_extract"] + tim["laser_triangulate"]
        tim["total"] = _ms(t_start)
        if len(self.gpu_fallbacks) > n_fallbacks:  # a GPU stage failed on this frame: the rest runs on the CPU
            extra["gpu_fallback"] = dict(list(self.gpu_fallbacks.items())[n_fallbacks:])
            if "depth" in extra["gpu_fallback"] and self._fallback_profile is not None:  # the defaults now in use
                extra["gpu_fallback_profile"] = {"defaults": self._fallback_profile["defaults"],
                                                 "changed": dict(self._fallback_profile["changed"])}

        if p.feature_odometry and pose is None and p.mode == "markerless" and track.ok:
            src = str(track.info.get("source", "icp"))
            self.pose_sources[src] = self.pose_sources.get(src, 0) + 1
            if src == "features":
                self.features_laser_points += int(sum(len(P) for P in pts.values()))
                self._fo_feat_run += 1
                self.features_longest_run = max(self.features_longest_run, self._fo_feat_run)
            else:
                self._fo_feat_run = 0
            if not self._fo_awake and self._start is None:
                # dormant: the last tracked frame is kept (references only) for the odometry to start from
                self._fo_prev = (left_r, right_r, lines, np.asarray(track.T_wc, dtype=np.float64), t,
                                 float(self._fo_valid), self._n_frames)
        self._n_frames += 1
        self._n_ok += int(track.ok)
        self._trajectory.append((t, np.asarray(track.T_wc, dtype=np.float64).copy(), bool(track.ok)))
        self._held_now = None
        if self._probation_on:
            self._probation_step(track, t)
        if self._start_due:
            self.finish_start()
        return FrameResult(int(frame.index), t, left_r, right_r, depth, lines, pts, track, tim, lines_r, extra, sigma)

    def laser_frame(self, frame: StereoFrame, keep_images: bool = False) -> LaserFrameResult:
        """The laser points of a frame that holds the laser lines only (frames in turn; module docstring, "Frames
        in turn"): rectified, its lines found in both images and triangulated on the planes with the stereo check,
        as in :meth:`process`, but with no dense depth (the frame has none) and so without the depth check. Nothing
        is tracked, fused or added to the laser cloud, and the frame is not counted: the caller places the frame's
        pose and adds its points with :meth:`add_laser_frame`. Without laser planes the points are empty.
        ``keep_images``: the result also holds the rectified pair (positioning on targets, :mod:`ohs.app.dot_pass`)."""
        self._check_open()
        tim: dict[str, float] = {}
        t_start = time.perf_counter()
        t0 = time.perf_counter()
        left_r, right_r = self._rectified(frame)
        tim["rectify"] = _ms(t0)
        pts: dict[str, np.ndarray] = {}
        lines = lines_r = None
        if self.planes:
            futs = self._begin_lines(frame, left_r, right_r)
            dropped: dict[str, dict[str, int]] = {}
            lines, lines_r, pts, tim["laser_extract_cpu"], tim["laser_triangulate_cpu"], _ = _lines_then_points(
                futs, partial(laser_points, left_r, right_r, self.K, self.baseline, self._laser_planes, self.laser_params,
                              exclude=self._laser_skip, left_out_counts=dropped))
            self._add_left_out_counts(dropped)
        tim["total"] = _ms(t_start)
        if keep_images:
            return LaserFrameResult(int(frame.index), float(frame.t_host), pts, lines, lines_r, tim, left_r, right_r)
        return LaserFrameResult(int(frame.index), float(frame.t_host), pts, lines, lines_r, tim)

    def _add_points(self, pts: dict[str, np.ndarray], T_wc: np.ndarray, t: float, took: dict[str, int]) -> None:
        """Add a frame's laser points to the cloud, and what the level bound took from them to :attr:`laser_capped`."""
        self.cloud.add_frame(pts, T_wc, t=t)
        for name, n in took.items():
            self.laser_capped[name] = self.laser_capped.get(name, 0) + n

    def _add_left_out_counts(self, dropped: dict[str, dict[str, int]]) -> None:
        """Add a frame's counts of what the rules for sheets left out dropped to :attr:`planes_left_out`."""
        for name, c in dropped.items():
            entry = self.planes_left_out.get(name)
            if entry is not None:
                for key, n in c.items():
                    entry[key] = entry.get(key, 0) + int(n)

    def add_laser_frame(self, pts: dict[str, np.ndarray], T_wc: np.ndarray, t: float | None = None) -> int:
        """Add a laser frame's points (camera frame C, :meth:`laser_frame`) to the laser cloud at the pose placed for
        it (``T_wc``; ``t``: the frame's time, s): the frame counts once. Returns the number of points added."""
        if not self._closed:
            self.finish_start()
        return self.cloud.add_frame(pts, np.asarray(T_wc, dtype=np.float64).reshape(4, 4), t=t)

    def _clip_depth(self, depth: np.ndarray, plane: Any) -> np.ndarray:
        """``depth`` with 0 (no measurement) wherever the pixel's point is not in the half-space
        ``n . X + d > 0`` (camera frame C), or, for a ``clip_plane`` with a ``keep`` method, wherever
        it is not kept."""
        if self._clip_rays is None:
            w, h = self.image_size
            v, u = np.mgrid[0:h, 0:w].astype(np.float32)
            y = (v - self.K[1, 2]) / self.K[1, 1]
            x = (u - self.K[0, 2] - self.K[0, 1] * y) / self.K[0, 0]
            self._clip_rays = (x, y)  # the point of a pixel is depth * (x, y, 1)
        x, y = self._clip_rays
        if callable(getattr(plane, "keep", None)):  # a map: what to keep, point by point
            d = depth.astype(np.float32, copy=False)
            keep = plane.keep(np.stack([d * x, d * y, d], axis=-1))
            return np.where(keep, depth, np.float32(0.0)).astype(depth.dtype, copy=False)
        n = np.asarray(plane[0], dtype=np.float32).reshape(3)
        keep = depth * (n[0] * x + n[1] * y + n[2]) + np.float32(plane[1]) > 0
        return np.where(keep, depth, np.float32(0.0)).astype(depth.dtype, copy=False)

    @staticmethod
    def _clip_points(P: np.ndarray, clip: Any) -> np.ndarray:
        """The laser points ``P`` (camera frame C) that ``clip`` keeps: as :meth:`_clip_depth` does."""
        if callable(getattr(clip, "keep", None)):
            return P[np.asarray(clip.keep(P), dtype=bool).reshape(len(P))]
        cn, cd = np.asarray(clip[0], dtype=np.float64).reshape(3), float(clip[1])
        return P[P @ cn + cd > 0]

    def _make_recon(self, recon: str, single_model: bool) -> MarkerlessTracker | ConfidenceTsdf:
        """The reconstruction model for ``PipelineParams.recon`` (module docstring, "Reconstruction model")."""
        fp = self.fusion_params
        want = recon
        if single_model and recon != "open3d":
            if recon == "confidence":
                log.info("recon \"confidence\" needs the separate tracking model (track_filter_px > 0): using Open3D")
            want = "open3d"
        if want in ("auto", "confidence"):
            try:
                # the matcher's sigma factor next to missing depth, which the model takes out again
                de = self.depth_estimator
                sm = SIGMA_MODELS["gpu" if de is not None and de.backend == "gpu" else "cpu"]
                tw = self.params.thin_walls
                short = tw == "on" or (tw == "auto" and self.params.mode == "markerless")
                return ConfidenceTsdf(self.K, self.image_size, voxel_mm=fp.voxel_mm, trunc_mm=fp.trunc_mm,
                                    depth_min_mm=fp.depth_min_mm, depth_max_mm=fp.depth_max_mm,
                                    backend="gpu" if want == "auto" else "auto",
                                    hole_factor=(sm.hole_amp, sm.hole_r_px), gap_guard_px=self.gap_guard_px,
                                    sigma_guard_mm=self.gap_guard_sigma_mm, sigma_guard_px=self.gap_guard_sigma_px,
                                    sigma_guard_angle=bool(self.params.gap_guard_sigma_angle),
                                    back_mm=BACK_VOXELS * fp.voxel_mm if short else None,
                                    opposite_mm=(THIN_WALLS_OPPOSITE_VOXELS * fp.voxel_mm
                                                 if short and THIN_WALLS_OPPOSITE_VOXELS else None))
            except RuntimeError as e:  # "auto" without a GPU
                log.info("reconstruction with Open3D on the CPU: %s", e)
        return MarkerlessTracker(self.K, self.image_size, self.fusion_params)

    @property
    def recon_status(self) -> str:
        """What makes the mesh, in plain words."""
        m = self.markerless
        if m is None:
            return "none"
        if isinstance(m, ConfidenceTsdf):
            where = f"on the GPU ({m.device})" if m.device else "on the CPU"
            return f"TSDF with per-vertex confidence, {where}"
        return "Open3D TSDF (every frame weighs the same)"

    def _fuse(self, depth: np.ndarray | None, T_wc: np.ndarray, t: float, tim: dict[str, float],
              sigma: np.ndarray | None = None, seen: np.ndarray | None = None, pos: int | None = None,
              hole: tuple[float, float] | None = None) -> None:
        """Integrate the raw depth (and its sigma, for the confidence TSDF) into the reconstruction TSDF at ``T_wc``.
        ``seen``: the depth before a ``clip_plane`` left some of it out (:meth:`process`): the gap guard is
        worked out on it, since what the clip left out was measured, and is no patch without depth. ``pos``: the
        frame's place in the trajectory (None: the frame being processed), for :attr:`fused_spool`."""
        if self.markerless is None or depth is None:
            return
        ti = time.perf_counter()
        if self._guard_in_fuse:
            fp = self.fusion_params
            g = depth if seen is None else seen
            ok = (g >= fp.depth_min_mm) & (g <= fp.depth_max_mm)  # the fused range; NaN compares false
            drop = gap_guard_mask(np.where(ok, g, np.float32(0.0)), self.gap_guard_px)
            if drop.any():
                depth = np.where(drop, np.float32(0.0), depth)
        # the frame's own matcher's hole factor (REVIEW F7); none known (a stand-in pipeline): the model's, as before
        hole = getattr(self, "_hole_now", None) if hole is None else hole
        kw = {"hole_factor": hole} if hole is not None and self.has_confidence else {}
        if seen is not None and self.has_confidence:
            self.markerless.integrate(depth, sigma, T_wc, t=t, seen=seen, **kw)
        elif self.has_confidence:
            self.markerless.integrate(depth, sigma, T_wc, t=t, **kw)
        else:
            self.markerless.integrate(depth, sigma if self.has_confidence else None, T_wc, t=t)
        tim["integrate"] = _ms(ti)
        if self.fused_spool is not None and self.has_confidence:
            ts = time.perf_counter()
            # with the frame's own matcher's factor, which the finer model on thin walls fuses it with (R2-7)
            self.fused_spool.add(len(self._trajectory) if pos is None else int(pos), depth, sigma, seen, T_wc,
                                 hole=kw.get("hole_factor"))
            tim["keep_depth"] = _ms(ts)

    def _track_markerless(self, depth: np.ndarray, t: float, tim: dict[str, float], extra: dict,
                          sigma: np.ndarray | None = None) -> TrackResult:
        R_prior = None
        if self.gyro is not None and self._t_prev is not None and self.gyro.covers(self._t_prev, t):
            R_prior = self.gyro.relative_rotation(self._t_prev, t)
        if not self.dual_model:
            res = self._track_main(depth, None, t, R_prior)
        else:
            tf = time.perf_counter()
            d_track = self.tracking_input(depth)
            tim["track_filter"] = _ms(tf)
            # counted on the comparison: numpy counts a bool array several times faster than floats
            extra["track_valid_fraction"] = float(np.count_nonzero(d_track != 0)) / d_track.size
            # where the filtered depth can't hold the pose (a detailed part: the filter erodes it
            # away), the tracker uses it with the raw depth wherever the filter dropped a pixel
            fo_on = self.params.feature_odometry
            if fo_on:  # the option (module docstring, "Feature odometry"): the raw-depth map made once, shared
                alt_c: list[np.ndarray] = []

                def alt_depth() -> np.ndarray:
                    if not alt_c:
                        alt_c.append(with_raw_depth(d_track, self._detail_raw(depth)))
                    return alt_c[0]

                def fo_valid() -> float:  # the odometry judges the depth the tracker tracks on in its mode
                    if not self.tracker.detail_mode:
                        return extra["track_valid_fraction"]
                    a = alt_depth()  # detail mode: the raw-depth map
                    return float(np.count_nonzero(a != 0)) / a.size

            if self._start is not None:  # the scan's start: tracked, held back (module docstring)
                res = self._start_track(d_track, depth, t, R_prior, sigma)
            elif self._probe_left > 0:
                res = self._probe_track(d_track, depth, t, R_prior)
                if fo_on:
                    self._fo_valid = fo_valid()
            elif not fo_on:
                res = self._track_main(d_track, None, t, R_prior,
                                       alt_depth=lambda: with_raw_depth(d_track, self._detail_raw(depth)))
            else:
                res = self._track_main(d_track, None, t, R_prior, alt_depth=alt_depth)
                if not self._fo_broken:
                    self._fo_valid = fo_valid()
                    res = self._features_step(res, t, R_prior, extra, tim)
            if fo_on and res.ok:
                res.info.setdefault("source", "icp")
            # a pose placed by the pictures' detail alone is fused nowhere (module docstring, "Feature odometry")
            fuse = res.info.get("source") != "features"
            if res.ok and self._held_now is None and self._on_probation(res, t):
                # held out of the mesh model until the re-lock has proven itself (module docstring, "A re-lock on
                # probation"): _probation_step at the end of the frame, once its laser points are in
                self._prob_now = _OnProbation(len(self._trajectory), float(t),
                                              np.asarray(res.T_wc, dtype=np.float64).copy(), depth, sigma,
                                              self._hole_now, fuse)
            elif res.ok and self._held_now is None and fuse:
                self._fuse(depth, res.T_wc, t, tim, sigma)
        for k, v in res.info.get("timings_ms", {}).items():
            if k == "total":
                continue
            tim["track_integrate" if (k == "integrate" and self.dual_model) else k] = float(v)
        return res

    # ------------------------------------------------------------------ the live picture start
    @property
    def picture_start(self) -> Any:
        """The picture start's runner (:class:`ohs.track.picture_start.PictureStartRunner`; its ``stats()``), None
        while it is off."""
        return self._ps

    def enable_picture_start(self, params: Any = None) -> bool:
        """Switch the picture start on for this pipeline (a live session with ``[live] picture_start``;
        :mod:`ohs.track.picture_start`): from the next frame its step runs on one worker thread beside the depth and
        gives the scan's tracker its start pose when it is ready in time. ``params``: a
        :class:`~ohs.track.picture_start.PictureStartParams` (None: the defaults). False (and nothing changes) for a
        pipeline that does not track markerless. Make mesh never calls it: off, nothing runs and nothing is copied."""
        if self._ps is not None:
            return True
        if self.params.mode != "markerless" or self.tracker is None:
            return False
        from ohs.track.picture_start import PictureStartRunner

        self._ps = PictureStartRunner(self.K, self.image_size, params)
        return True

    def _ps_begin(self, left_r: np.ndarray, t: float) -> None:
        """Start this frame's step (its gyro rotation as the tracker will get it). Never fails the frame."""
        try:
            R_prior = None
            if self.gyro is not None and self._t_prev is not None and self.gyro.covers(self._t_prev, t):
                R_prior = self.gyro.relative_rotation(self._t_prev, t)
        except Exception as e:  # noqa: BLE001 - the tracker finds the same failure in its own turn
            self._ps.begin_failed(self.tracker, e)
            return
        self._ps.begin(self.tracker, left_r, t, R_prior)

    def _track_main(self, *args: Any, **kw: Any) -> TrackResult:
        """The scan's tracker's ``track`` for this frame, with the picture start's pose when there is one."""
        if self._ps is not None:
            T = self._ps.collect(self.tracker)
            if T is not None:
                kw["T_start"] = T
                kw["start_strong"] = self._ps.last_start_strong  # trusted on a weak view only when strong
        return self.tracker.track(*args, **kw)

    # ------------------------------------------------------------------ feature odometry (module docstring)
    def _laser_mask(self, lines: LaserLines | None) -> np.ndarray | None:
        """The laser lines' pixels of the left picture (the odometry grows them), None without lines."""
        if lines is None:
            return None
        w, h = self.image_size
        m = np.zeros((h, w), np.uint8)
        for P in (lines.vertical, lines.horizontal):
            P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
            if len(P):
                u = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
                v = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
                m[v, u] = 1
        return m

    def _frame_laser_mask(self, futs: tuple | None) -> np.ndarray | None:
        """The laser mask of the frame being processed: waits for its left lines (only while the odometry is awake)."""
        if futs is None or futs[0] is None:
            return None
        return self._laser_mask(futs[0].result()[0])

    def reset_features(self) -> None:
        """Put the feature odometry back to dormant and forget its frames and counts (a session's rewind; also part
        of :meth:`reset`). A broken odometry stays off for the scan."""
        if self.features is not None:
            self.features.reset()
        self._fo_awake = False
        self._fo_icp_run = 0
        self._fo_frame = self._fo_prev = None
        self._fo_run = None
        self._fo_valid = 1.0  # this frame's valid share of the depth the tracker tracks on
        self.pose_sources = {}
        self.features_laser_points = 0
        self.features_longest_run = 0
        self._fo_feat_run = 0

    def _features_step(self, res: TrackResult, t: float, R_prior: np.ndarray | None, extra: dict,
                       tim: dict[str, float]) -> TrackResult:
        """The feature odometry's part of a frame (module docstring, "Feature odometry"): ``res`` as ICP left it, or
        the odometry's pose ("features"). Dormant, a frame pays two comparisons. An error of one of the odometry's
        own calls switches it off for the scan and leaves ``res`` as it was; nothing here registers or fuses."""
        valid, line = self._fo_valid, self._fo_line()
        if not self._fo_awake:
            # a sparse scan: ICP needed the small border, or it failed on a frame with little depth right after a
            # tracked frame with little depth too (one frame without depth on a dense scan, a dark camera, is no
            # sparse scan: ICP takes the next frame up again, and on a dotted scan the odometry would follow the dots)
            prev = self._fo_prev
            woke = bool(res.ok and res.info.get("sparse_model")) or (
                not res.ok and valid < line and prev is not None and prev[5] < line
                and self._n_frames - prev[6] <= FEATURES_WAKE_MAX_AGE)
            if not woke:
                return res
        tf = time.perf_counter()
        try:
            out = self._features_awake(res, t, R_prior, valid, extra)
        except _OdometryFailed as f:  # an extra: never the reason a scan stops (ICP's result goes on unchanged)
            e = f.__cause__
            log.warning("the feature odometry failed (%s: %s): off for the rest of this scan", type(e).__name__, e)
            self._fo_broken = True
            self._fo_awake = False
            extra["features_failed"] = f"{type(e).__name__}: {e}"
            out = res
        tim["features"] = _ms(tf)
        return out

    def _fo_line(self) -> float:
        """The sparse-depth line of the depth the tracker tracks on in its mode (module docstring)."""
        return FEATURES_WAKE_VALID_DETAIL if self.tracker.detail_mode else FEATURES_WAKE_VALID

    def _fo(self, name: str, *args, **kw):
        """One call of the odometry's own (the guard of :meth:`_features_step` wraps these and nothing else)."""
        try:
            if self.features is None:
                self.features = FeatureOdometry(self.K, self.baseline, self.image_size)
            return getattr(self.features, name)(*args, **kw)
        except Exception as e:
            raise _OdometryFailed from e

    def _features_awake(self, res: TrackResult, t: float, R_prior: np.ndarray | None, valid: float,
                        extra: dict) -> TrackResult:
        L, R, futs = self._fo_frame
        mask = self._frame_laser_mask(futs)
        if not self._fo_awake:
            if res.ok:  # accepted on the small border: the odometry starts at this frame
                self._fo("start", res.T_wc)
                r = self._fo("process", L, R, t=t, laser_mask=mask)
            else:  # ICP failed: it starts at the tracked frame just before (at most FEATURES_WAKE_MAX_AGE back)
                Lp, Rp, lines_p, Tp, tp, _, _ = self._fo_prev
                self._fo("start", Tp)
                r = self._fo("process", Lp, Rp, t=tp, laser_mask=self._laser_mask(lines_p))
                if r.ok:
                    Rg = (self.gyro.relative_rotation(tp, t) if self.gyro is not None and self.gyro.covers(tp, t)
                          else None)
                    r = self._fo("process", L, R, t=t, R_gyro=Rg, laser_mask=mask)
                    self._fo_run = (Tp[:3, 3].copy(), 0, 0.0)  # (position, frames, mm) since the last ICP pose
            if not r.ok:  # too little to follow: stays dormant
                self._fo("reset")
                extra["features_wake_failed"] = r.reason
                return res
            self._fo_awake = True
            self._fo_icp_run = 0
            self._fo_prev = None
            extra["features_woke"] = True
            log.info("frame %d: the depth is sparse: the scan is followed by the pictures' detail too",
                     self._n_frames)
        else:
            r = self._fo("process", L, R, t=t, R_gyro=R_prior, laser_mask=mask)
        extra["features"] = {"status": r.status, "reason": r.reason, "n_inliers": r.n_inliers,
                             "quality": round(float(r.quality), 3)}
        if res.ok:  # ICP is in charge
            self._fo_run = (np.asarray(res.T_wc)[:3, 3].copy(), 0, 0.0)
            # the odometry is put on ICP's pose only when it is off it (or lost): moving its keyframes by every
            # frame's small difference would walk them away from where they were seen
            if not r.ok or _pose_gap_exceeds(res.T_wc, r.T_wc, FEATURES_RESYNC_MM, FEATURES_RESYNC_DEG):
                self._fo("set_pose", res.T_wc)
                extra["features"]["resynced"] = True
            if r.ok:
                d = np.linalg.inv(res.T_wc) @ r.T_wc
                extra["features"]["icp_gap_mm"] = round(float(np.linalg.norm(d[:3, 3])), 3)
            self._fo_icp_run = 0 if res.info.get("sparse_model") else self._fo_icp_run + 1
            if self._fo_icp_run >= FEATURES_SLEEP_AFTER:
                self._fo_awake = False
                self._fo("reset")
                extra["features_slept"] = True
            return res
        self._fo_icp_run = 0
        pos, n_run, mm_run = self._fo_run if self._fo_run is not None else (None, 0, 0.0)
        n_run += 1
        if r.ok and pos is not None:
            mm_run += float(np.linalg.norm(r.T_wc[:3, 3] - pos))
            pos = r.T_wc[:3, 3].copy()
        self._fo_run = (pos, n_run, mm_run)
        extra["features"].update(run_frames=n_run, run_mm=round(mm_run, 1))
        if not r.ok:
            return res
        # the odometry's pose alone: only a tracked step (not a relocalisation), of good quality, on a frame whose
        # depth is sparse (depth there that ICP still rejected is evidence against the pose), within the cap. The
        # tracker is left as ICP left it (its last good pose, its model): ICP takes the scan up again from its own
        # last pose, with the odometry's pose as no prior (a later idea, NOTES)
        why = ("relocalised" if r.status != "tracked" else "quality" if r.quality < FEATURES_MIN_QUALITY
               else "depth" if valid >= self._fo_line()
               else "run_cap" if n_run > FEATURES_RUN_FRAMES or mm_run > FEATURES_RUN_MM else None)
        if why is not None:
            extra["features"]["refused"] = why
            return res
        return TrackResult(r.T_wc.copy(), True, {"source": "features", "icp_reason": res.info.get("reason"),
                                                 "features_quality": float(r.quality),
                                                 "features_inliers": int(r.n_inliers),
                                                 "run_frames": n_run, "run_mm": round(mm_run, 1)})

    def _make_probe(self) -> MarkerlessTracker:
        """The detail probe's tracker. On the processor path at full resolution a frame its young model would lose is
        registered again on easier terms (``ohs.track.markerless``, "A patchy start"): only here, on the raw depth, so
        what the filtered depth's tracker holds, and with it which one goes on, is decided as before."""
        probe = MarkerlessTracker(self.K, self.image_size, self.track_fusion_params)
        probe.young_retry = self._cpu_path and self.cpu_defaults_full
        return probe

    def _probe_track(self, d_track: np.ndarray, depth: np.ndarray, t: float, R_prior: np.ndarray | None,
                     alt: np.ndarray | None = None) -> TrackResult:
        """A frame at the start of a scan (module docstring, "Detailed parts"): tracked on the
        filtered depth alone, and by a second tracker on :func:`with_raw_depth` (``alt``, made here when None). If
        the filtered depth can't hold the pose (a detailed part), the second tracker, consistent from the first
        frame on, takes over for the whole scan; after ``DETAIL_PROBE_FRAMES`` it is dropped."""
        if self._probe is None:
            self._probe = self._make_probe()
            self._near_ray_start()  # its ray cast starts where this frame's does ("Near depth")
        res = self._track_main(d_track, None, t, R_prior)
        res_p = self._probe.track(with_raw_depth(d_track, self._detail_raw(depth)) if alt is None else alt,
                                  None, t, R_prior)
        self._probe_res = res_p
        self._probe_left -= 1
        weak = not res.info.get("first_frame") and (
            _hands_over(res, res_p)
            or (_holds(res) and res.info.get("trans_strength", 1.0) < DETAIL_PROBE_STRENGTH))
        if weak:
            log.info("the filtered depth can't hold the pose at frame %d (a detailed part): this scan tracks "
                     "with the raw depth where the filter drops it", self._n_frames)
            self.tracker.close()
            self.tracker, self._probe, self._probe_left = self._probe, None, 0
            self._attach_judge(handover=True)
            self.tracker.detail_mode, self.tracker.detail_frame = True, self._n_frames
            res_p.info["input"] = "alt"
            return res_p
        if self._probe_left <= 0:
            self._end_probe()
        return res

    # ------------------------------------------------------------------ the scan's start (module docstring)
    def _start_track(self, d_track: np.ndarray, depth: np.ndarray, t: float, R_prior: np.ndarray | None,
                     sigma: np.ndarray | None) -> TrackResult:
        """A frame of the scan's start: tracked as without the start (by the scan's tracker and, while it runs, the
        detail probe), then held back: :meth:`finish_start` fuses it."""
        alt = with_raw_depth(d_track, self._detail_raw(depth))
        held = self._start
        main = self.tracker
        probe = self._probe
        self._probe_res = None
        # the window rule: the probe tracks the whole start, however long (it decides on all of its frames)
        if self.params.start_detail == "window" and (self._probe_left > 0 or self._probe is not None):
            if self._probe is None:
                self._probe = probe = self._make_probe()
                self._near_ray_start()  # its ray cast starts where this frame's does ("Near depth")
            res = self._track_main(d_track, None, t, R_prior)
            self._probe_res = self._probe.track(alt, None, t, R_prior)
            self._probe_left = max(self._probe_left - 1, 0)
            # the pose shown; which tracker goes on is decided at the end
            if _hands_over(res, self._probe_res):
                res = self._probe_res
        elif self._probe_left > 0:
            res = self._probe_track(d_track, depth, t, R_prior, alt)
            probe = self._probe if self._probe is not None else self.tracker  # the probe, or it took over
        else:
            res = self._track_main(d_track, None, t, R_prior, alt_depth=alt)
        if not held and not res.ok:  # nothing tracked yet: the start begins with the first frame that is
            return res
        e = _Held(len(self._trajectory), float(t), d_track, alt, depth, sigma, R_prior is not None)
        e.hole = self._hole_now
        e.res.append((main, main.last_result))
        if self._probe_res is not None:
            e.res.append((probe, self._probe_res))
        held.append(e)
        self._held_now = e
        res.info["start_window"] = len(held)
        if len(held) >= self.start_frames or not res.ok:
            self._start_due = True  # at the end of this frame, when its laser points are in
        return res

    def finish_start(self) -> None:
        """End the scan's start (module docstring, "The scan's start"): register its frames again, make the
        tracking model again from them, fuse them and add their laser points. Does nothing when there is no start
        or it is over; called by the pipeline after the start's last frame and by everything that reads the whole
        scan (:meth:`mesh_with_sigma`, :meth:`points`, :meth:`laser_cloud`, :meth:`trajectory`)."""
        held, self._start, self._start_due = self._start, None, False
        start_wide, self._start_wide = self._start_wide, False
        if not held or self.tracker is None:
            return
        if start_wide:  # a frame of the start was searched wide: its depth is registered and fused again here
            self._near_ray_start(True)
        t0 = time.perf_counter()
        p = self.params
        rep: dict[str, Any] = {"frames": len(held), "detail": p.start_detail}
        if p.start_detail == "window" and self._probe is not None:
            main = [e.of(self.tracker) for e in held[1:]]
            prb = [e.of(self._probe) for e in held[1:]]
            ts = [float(r.info.get("trans_strength", 0.0)) for r in main if _holds(r)]
            lost = any(_hands_over(r, q) for r, q in zip(main, prb))
            weak = lost or (bool(ts) and float(np.median(ts)) < DETAIL_PROBE_STRENGTH)
            rep.update(median_strength=float(np.median(ts)) if ts else None, detail_mode=bool(weak))
            if weak:
                log.info("the filtered depth can't hold the pose over the scan's first %d frames (a detailed part): "
                         "this scan tracks with the raw depth where the filter drops it", len(held))
                self.tracker.close()
                self.tracker, self._probe = self._probe, None
                self._attach_judge(handover=True)
                self.tracker.detail_mode, self.tracker.detail_frame = True, len(held) - 1
            self._end_probe()
        tr = self.tracker
        if p.start_detail_only and not tr.detail_mode:
            # a scan whose filtered depth holds its translation (a smooth part): the frames are fused at their poses,
            # and the tracker goes on as it is
            rep["registered"] = 0
            for e in held:
                r = e.of(tr)
                if r is not None and r.ok:
                    self._fuse(e.depth, r.T_wc, e.t, {}, e.sigma, pos=e.pos, hole=e.hole)
                    self._add_points(e.pts, r.T_wc, e.t, e.took)
            rep["ms"] = round(_ms(t0), 1)
            self.start_report = rep
            return
        rows = [(e, e.of(tr)) for e in held]
        ok = [(e, r) for e, r in rows if r is not None and r.ok]
        inputs = [e.alt if tr.detail_mode else e.d_track for e, _ in ok]
        poses = [np.asarray(r.T_wc, dtype=np.float64).copy() for _, r in ok]
        times = [e.t for e, _ in ok]
        first = [T.copy() for T in poses]
        if len(ok) > 2 and int(p.start_sweeps) > 0:
            poses = self._refine_start(tr, inputs, poses, times, [e.gyro for e, _ in ok])
        if ok:
            n_lost, R_acc = tr._n_lost, tr._R_acc.copy()
            cover = getattr(tr, "_uncovered", 0), getattr(tr, "_uncovered_s", 0.0)  # (a stand-in may not have them)
            tr.restart(list(zip(inputs, poses, times)))
            if rows[-1][1] is None or not rows[-1][1].ok:  # the start ended at a frame that failed: still lost
                tr._n_lost, tr._R_acc = max(n_lost, 1), R_acc
                tr._uncovered, tr._uncovered_s = cover  # and the gyro cover since the last good pose (ENGINE_PLAN R2-4)
        T_prev = np.eye(4)
        done = {id(e): T for (e, _), T in zip(ok, poses)}
        for e in held:
            T = done.get(id(e))
            if T is None:
                self._trajectory[e.pos] = (e.t, T_prev.copy(), False)
                continue
            self._fuse(e.depth, T, e.t, {}, e.sigma, pos=e.pos, hole=e.hole)
            self._add_points(e.pts, T, e.t, e.took)
            self._trajectory[e.pos] = (e.t, T.copy(), True)
            T_prev = T
        self._n_ok = sum(1 for _, _, k in self._trajectory if k)
        moved = [float(np.linalg.norm(a[:3, 3] - b[:3, 3])) for a, b in zip(first, poses)]
        rep.update(registered=len(ok), moved_mm=[round(m, 3) for m in moved], ms=round(_ms(t0), 1))
        self.start_report = rep

    def _refine_start(self, tr: MarkerlessTracker, inputs: list[np.ndarray], poses: list[np.ndarray],
                      times: list[float], gyro: list[bool]) -> list[np.ndarray]:
        """The start's frames registered again (module docstring, "The scan's start"): in each of ``start_sweeps``
        rounds every frame but the first (the world's frame) against a model of all the others at their poses, from
        its own pose or (``start_predict`` "fit") from a fit in time of the others' positions; one after the other, or
        with ``start_together`` all against the poses from before the round."""
        P = [T.copy() for T in poses]
        n = len(P)
        j0 = 0 if self.params.start_first else 1
        for _ in range(int(self.params.start_sweeps)):
            Q = [T.copy() for T in P] if self.params.start_together else P  # what this round registers against
            for j in range(j0, n):
                tr.rebuild([(inputs[i], Q[i]) for i in range(n) if i != j])
                start = Q[j] if self.params.start_predict == "pose" else _fit_start(Q, times, j)
                T, _ = tr.register(inputs[j], start, gyro=gyro[j] if j else True)
                if T is not None:
                    P[j] = T
            if j0 == 0:  # the world stays the first frame's camera
                A = np.linalg.inv(P[0])
                P = [A @ T for T in P]
        return P

    # ------------------------------------------------------------------ a re-lock on probation (module docstring)
    def _probation_reset(self) -> None:
        """No re-lock on probation and every count at 0 (the pipeline's start, :meth:`reset`)."""
        self._prob: list[_OnProbation] | None = None  # the held chain's frames, in order (None: no chain)
        self._prob_t0 = 0.0  # ... the time of the re-lock that began it
        self._prob_s = 0.0  # ... its continuous tracked time so far (s)
        self._prob_prev: float | None = None  # ... the time of the run's last tracked frame (None: after a join)
        self._prob_last = 0.0  # ... the time of its last tracked frame (the judge's base while it is lost)
        self._prob_lost = False  # ... its last run was lost: held until the next re-lock
        self._prob_now: _OnProbation | None = None  # the frame being processed, when it is held
        self._prob_base_dropped = False  # the last chain was left out: the judge's base is its poses
        self._prob_in_cap = False  # the held chain goes on a stretch the bound split (its place is that stretch's)
        self._prob_join_miss: float | None = None  # the miss of the "agrees" joining the held chain at this frame
        self._prob_counts = dict.fromkeys(("put_on", "joined", "not_joined", "proven", "dropped", "ended_on",
                                           "capped", "frames_kept", "frames_left_out"), 0)
        self._prob_places: list[dict[str, Any]] = []  # each stretch left out: where, how many frames, how it ended
        self._prob_joins: list[dict[str, Any]] = []  # the first joins: when, and the judge's miss that vouched for it
        self._prob_join_max: float | None = None  # the largest miss over all joins
        self._prob_dropped: list[int] = []

    def _judge_limits(self) -> tuple[float, float]:
        """The judge's own break and gap limits (s): what is continuous tracking, and how long a lost chain may wait
        for a re-lock the judge could tie to it (``AccelJudgeParams.break_s``, ``max_gap_s``; its defaults without a
        judge)."""
        jp = self.imu_judge.params if self.imu_judge is not None else AccelJudgeParams()
        return float(jp.break_s), float(jp.max_gap_s)

    def _on_probation(self, res: TrackResult, t: float) -> bool:
        """The tracked frame ``res`` at ``t`` is held out of the mesh (module docstring, "A re-lock on probation"): a
        held chain's run goes on, a re-lock the judge agrees with, missing by at most :data:`RELOCK_JOIN_MAX_MISS_MM`,
        joins a held chain it is tied to, or it is a re-lock no judge confirmed (no "agrees", or an "agrees" whose base
        is a chain that was left out). A held chain that this frame does not continue or join is left out here, before
        the frame is counted; an "agrees" that missed by more is then an ordinary confirmed re-lock (not held)."""
        if not self._probation_on:
            return False
        if self._prob is not None and not self._prob_lost:
            return True
        relock = not res.info.get("first_frame") and bool(int(res.info.get("lost_frames") or 0))
        verdict = res.info.get("imu_judge") or {}
        agrees = verdict.get("vote") == "agrees"
        if self._prob is not None:
            if relock and agrees and float(t) - self._prob_last <= self._judge_limits()[1] + 1e-9:
                miss = verdict.get("mismatch_mm")
                miss = None if isinstance(miss, bool) or not isinstance(miss, (int, float)) else float(miss)
                if miss is not None and miss <= RELOCK_JOIN_MAX_MISS_MM + 1e-9:
                    self._prob_join_miss = miss
                    return True  # joins the chain (_probation_step)
                # too far (or no miss) to vouch for the held run at mesh accuracy: the held run is left out
                self._prob_counts["not_joined"] += 1
                log.info("a re-lock at %.3f s the IMU judge agrees with misses the held run(s) since %.3f s by %s, "
                         "more than %g mm: they are left out", float(t), self._prob_t0,
                         "an unknown amount" if miss is None else f"{miss:.2f} mm", RELOCK_JOIN_MAX_MISS_MM)
                self._drop(ended=False)
                if miss is not None:  # the judge confirmed it all the same: an ordinary confirmed re-lock
                    self._prob_base_dropped = False
                    return False
                return True  # without a miss: its base was the run left out, so it is held like any unconfirmed one
            self._drop(ended=False)  # broken: no vote, a reseed, or past what the judge could tie to it
        return relock and (not agrees or self._prob_base_dropped)

    def _probation_step(self, track: TrackResult, t: float) -> None:
        """The end of a frame (its laser points in): the frame held begins a chain, joins one or goes on with its run;
        the chain is proven once its continuous tracked time reaches :data:`RELOCK_PROBATION_S`. A lost frame holds
        the chain until the next re-lock, or leaves it out on a refusal or once the loss outlasts the judge's gap."""
        e, self._prob_now = self._prob_now, None
        t = float(t)
        brk, gap = self._judge_limits()
        if e is not None:
            if self._prob is None:
                self._prob, self._prob_t0, self._prob_s, self._prob_prev = [], t, 0.0, None
                self._prob_counts["put_on"] += 1
                self._prob_in_cap = False
                v = track.info.get("imu_judge")
                log.info("a re-lock at %.3f s no judge confirmed (%s) is on probation for %g s of tracking", t,
                         "no IMU judge" if v is None else v.get("why") or v.get("vote") or "no vote",
                         RELOCK_PROBATION_S)
            elif not self._prob:  # the first frame of the chain the bound began again (R2-S1: counted, it can end)
                self._prob_counts["put_on"] += 1
            if self._prob_lost:
                self._prob_prev = None  # the time lost between the runs is no tracking
                self._prob_counts["joined"] += 1
                miss = self._prob_join_miss
                t_first = self._trajectory[0][0] if self._trajectory else t
                if len(self._prob_joins) < RELOCK_JOINS_LISTED:  # the first ones; the count and the largest miss: all
                    self._prob_joins.append({"t_s": round(t - t_first, 2),
                                             "miss_mm": None if miss is None else round(float(miss), 2)})
                if miss is not None:
                    big = self._prob_join_max
                    self._prob_join_max = float(miss) if big is None else max(big, float(miss))
                log.info("a re-lock at %.3f s the IMU judge agrees with (miss %s mm) joins the held run(s) since "
                         "%.3f s", t, "?" if miss is None else f"{miss:.2f}", self._prob_t0)
            self._prob_join_miss = None
            self._prob_lost = False
            if self._prob_prev is not None and t - self._prob_prev <= brk:  # only continuous tracking counts
                self._prob_s += t - self._prob_prev
            self._prob_prev = self._prob_last = t
            self._prob.append(e)
            if self._prob_s >= RELOCK_PROBATION_S - 1e-9:
                self._prove()
            elif len(self._prob) >= RELOCK_PROBATION_MAX_FRAMES:
                # the bound on what is held: left out, and the run goes on held from its next frame (a new chain, of
                # the same stretch: one place in the report)
                log.info("a run on probation since %.3f s holds %d frames without %g s of continuous tracking",
                         self._prob_t0, len(self._prob), RELOCK_PROBATION_S)
                self._drop(ended=False, cap=True)
                self._prob, self._prob_t0, self._prob_s, self._prob_prev = [], t, 0.0, t  # counted at its first frame
        elif self._prob is not None and not track.ok:
            self._prob_lost = True
            if track.info.get("reason") == "imu_disagrees" or t - self._prob_last > gap + 1e-9:
                self._drop(ended=False)

    def _prove(self) -> None:
        """The chain has lasted: its frames fused and their laser points added, in order, as they would have been at
        once."""
        held, self._prob = self._prob or [], None
        for e in held:
            if e.fuse:
                self._fuse(e.depth, e.T_wc, e.t, {}, e.sigma, pos=e.pos, hole=e.hole)
            if e.pts is not None:
                self._add_points(e.pts, e.T_wc, e.t, e.took)
        self._prob_counts["proven"] += 1
        self._prob_counts["frames_kept"] += len(held)
        self._prob_base_dropped = self._prob_lost = self._prob_in_cap = False
        log.info("the re-lock at %.3f s held for %.2f s of tracking: its %d frames count for the mesh", self._prob_t0,
                 self._prob_s, len(held))

    def _drop(self, ended: bool, cap: bool = False) -> None:
        """The chain is left out (lost again and not tied to the next re-lock; ``ended``: the scan ended while it
        tracked; ``cap``: it reached :data:`RELOCK_PROBATION_MAX_FRAMES`): its frames are not fused, their laser
        points not added, and they are no longer tracked frames of the trajectory. Its place in the report is a new
        one (``kind`` "lost", "end" or "cap"), or, for a chain the bound began again, that stretch's (kind "cap")."""
        held, self._prob = self._prob or [], None
        self._prob_lost = False
        in_cap, self._prob_in_cap = self._prob_in_cap, cap
        if not held:
            return
        for e in held:
            t, T, _ = self._trajectory[e.pos]
            self._trajectory[e.pos] = (t, T, False)
            self._prob_dropped.append(e.pos)
        self._n_ok -= len(held)
        self._prob_counts["capped" if cap else "ended_on" if ended else "dropped"] += 1
        self._prob_counts["frames_left_out"] += len(held)
        if in_cap and self._prob_places and self._prob_places[-1]["kind"] == "cap":
            place = self._prob_places[-1]  # the same stretch, split by the bound: one place
            place["frames"] += len(held)
            place["at_end"] = bool(ended)
        else:
            t_first = self._trajectory[0][0] if self._trajectory else held[0].t
            self._prob_places.append({"t_s": round(held[0].t - t_first, 2), "frames": len(held),
                                      "at_end": bool(ended), "kind": "cap" if cap else "end" if ended else "lost"})
        self._prob_base_dropped = True
        log.info("the re-lock at %.3f s was on probation when %s: its %d frames are left out of the mesh and the "
                 "laser points", self._prob_t0, "it reached the bound" if cap else "the scan ended" if ended
                 else "tracking was lost again", len(held))

    def finish_probation(self) -> None:
        """The scan has ended: a chain still held is left out (it never had :data:`RELOCK_PROBATION_S` of tracking;
        ``ended_on`` when it was tracking at the end, ``dropped`` when it was lost). Called by process_recording after
        the last frame, by :meth:`close` and by everything that reads the whole scan; nothing when none is held."""
        if self._prob is not None:
            self._drop(ended=not self._prob_lost)

    @property
    def relock_probation(self) -> dict[str, Any]:
        """What the probation of unconfirmed re-locks did (module docstring, "A re-lock on probation"): ``{"on":
        False}`` when it is off, else ``on``, ``seconds``, ``max_frames``, ``join_max_miss_mm`` and the counts: chains
        ``put_on`` probation (a chain the bound began again counts too), re-locks the judge agrees with that
        ``joined`` one and that did ``not_joined`` (missed by more than ``join_max_miss_mm``, or no miss), chains
        ``proven``, ``dropped`` (lost again first), ``ended_on`` (the scan ended) and ``capped`` (left out at the
        bound), so that ``put_on`` = proven + dropped + ended_on + capped once nothing is held; their frames
        ``frames_kept`` and ``frames_left_out``; ``places``: each stretch left out (``t_s`` into the scan from the
        first processed frame, ``frames``, ``at_end``, ``kind``: "lost", "end" or "cap", one place for a stretch the
        bound split); ``joins``: the first :data:`RELOCK_JOINS_LISTED` joins (``t_s``, the judge's ``miss_mm``;
        ``joined`` counts them all) and ``joins_max_miss_mm``, the largest miss over all joins (None without one)."""
        if not self._probation_on:
            return {"on": False}
        return {"on": True, "seconds": float(RELOCK_PROBATION_S), "max_frames": int(RELOCK_PROBATION_MAX_FRAMES),
                "join_max_miss_mm": float(RELOCK_JOIN_MAX_MISS_MM), **self._prob_counts,
                "places": [dict(x) for x in self._prob_places], "joins": [dict(x) for x in self._prob_joins],
                "joins_max_miss_mm": None if self._prob_join_max is None else round(self._prob_join_max, 2)}

    @property
    def probation_dropped(self) -> list[int]:
        """The places in :meth:`trajectory` of the frames the probation left out, in order."""
        return list(self._prob_dropped)

    def _resolve_tracking_defaults(self) -> None:
        """The CPU path's defaults (module docstring): fill in ``DepthParams.flip_average`` and the tracking
        model's ``velocity_max_accel`` and ``raycast_weight_threshold`` where they are left ``None``. On the CPU
        path (CPU matcher, Open3D tracking model, separate tracking model) the guard is on and, at full
        resolution, the flip average and the weight threshold 8; everywhere else what they were before (no
        flip, no guard, 3). The reconstruction model's parameters (``fusion_params``, what a report shows) get
        the same values; it only integrates there, so they change nothing in it."""
        def resolved(fp: FusionParams, cpu: bool) -> FusionParams:
            va = fp.velocity_max_accel if fp.velocity_max_accel is not None else (VELOCITY_MAX_ACCEL if cpu else None)
            wt = (fp.raycast_weight_threshold if fp.raycast_weight_threshold is not None
                  else CPU_RAYCAST_WEIGHT_THRESHOLD if cpu and self.cpu_defaults_full else RAYCAST_WEIGHT_THRESHOLD)
            return replace(fp, velocity_max_accel=va, raycast_weight_threshold=wt)

        de = self.depth_estimator
        open3d = self.dual_model and getattr(self.tracker, "model_backend", None) == "open3d"
        cpu = open3d and de is not None and de.backend == "cpu"
        self._cpu_path = cpu
        # a GPU matcher that fails mid-scan (review 1, pipeline F2): the scan then runs with what this table gives the
        # combination it is in, settings the user left None only. With the Open3D model that is the CPU path: the
        # flip (DepthEstimator.flip_on_fallback, from the failing frame on) and its 2 px rule, the guard, the weight
        # threshold 8 (_matcher_fell_back). With the GPU model the GPU path's settings, which it has: nothing changes
        on_gpu = self.dual_model and de is not None and de.backend == "gpu"
        self._fallback_defaults = None if not on_gpu else "processor" if open3d else "graphics card"
        self._fallback_fusion: dict[str, float] = {}
        self._fallback_profile: dict | None = None  # what the fallback did (process(): extra["gpu_fallback_profile"])
        tf0 = self.track_fusion_params
        if on_gpu and open3d:
            if tf0.velocity_max_accel is None:
                self._fallback_fusion["velocity_max_accel"] = VELOCITY_MAX_ACCEL
            if tf0.raycast_weight_threshold is None and self.cpu_defaults_full:
                self._fallback_fusion["raycast_weight_threshold"] = CPU_RAYCAST_WEIGHT_THRESHOLD
        if self.depth_params.flip_average is None:
            self.depth_params = replace(self.depth_params, flip_average=cpu and self.cpu_defaults_full)
            if de is not None:
                de.params = self.depth_params
                de.flip_on_fallback = on_gpu and open3d and self.cpu_defaults_full
        self.track_fusion_params = resolved(self.track_fusion_params, cpu)
        ttm = self.params.track_trunc_mult  # the Open3D tracking model's own truncation (PipelineParams)
        if ttm is not None and self.dual_model and getattr(self.tracker, "model_backend", None) == "open3d":
            self.track_fusion_params = replace(self.track_fusion_params, trunc_mult=float(ttm))
            self.tracker._trunc_mm = float(self.track_fusion_params.trunc_mm)  # what MarkerlessTracker.trunc_mm says
        self.fusion_params = resolved(self.fusion_params, cpu)
        if self.tracker is not None:
            self.tracker.params = self.track_fusion_params if self.dual_model else self.fusion_params
        if self.markerless is not None and self.markerless is not self.tracker and not self.has_confidence:
            self.markerless.params = self.fusion_params  # the Open3D reconstruction

    def _detail_raw(self, depth: np.ndarray) -> np.ndarray:
        """The raw depth detail mode adds where the filter dropped a pixel: ``depth`` itself from the GPU
        matcher, without its hole borders (:func:`without_hole_borders`, :attr:`detail_hole_px`) from the
        CPU matcher (module docstring, "Detailed parts")."""
        est = self.depth_estimator
        if est is None or est.backend != "cpu":
            return depth
        out = without_hole_borders(depth, self.detail_hole_px)
        b = self.detail_border_px
        if b > 0:
            out = out.copy() if out is depth else out
            out[:b], out[-b:], out[:, :b], out[:, -b:] = 0.0, 0.0, 0.0, 0.0
        return out

    def _matcher_fell_back(self) -> None:
        """The GPU matcher failed in this frame (review 1, pipeline F2; :meth:`_resolve_tracking_defaults`): with
        the Open3D tracking model the CPU path's defaults the user left None, from this frame on (the flip is
        already on in the estimator): detail mode's 2 px rule, the velocity guard and the weight threshold 8. Both
        are read anew every frame; the guard then starts as after a lost frame (its first velocity bounded by
        VELOCITY_MAX_SPEED). Not with ``velocity_from_rest``: that would bound a moving scanner's velocity from rest
        mid-scan, so the guard stays off then and the entry says so. With the GPU model nothing changes."""
        if self._fallback_defaults is None:
            return
        changed: dict[str, Any] = {}
        if self.depth_estimator.params.flip_average and not self.depth_params.flip_average:
            self.detail_hole_px = int(round(DETAIL_HOLE_PX_FLIP_1280 * self.image_size[0] / NOMINAL_WIDTH))
            changed.update(flip_average=True, detail_hole_px=self.detail_hole_px)
        fields = dict(self._fallback_fusion)
        if "velocity_max_accel" in fields and self.track_fusion_params.velocity_from_rest:
            del fields["velocity_max_accel"]
            changed["velocity_max_accel"] = "left off: velocity_from_rest would start it from rest mid-scan"
        if fields:
            self.track_fusion_params = replace(self.track_fusion_params, **fields)
            for trk in (self.tracker, self._probe):
                if trk is not None:
                    trk.params = self.track_fusion_params
            changed.update(fields)
        self._fallback_profile = {"defaults": self._fallback_defaults, "changed": changed}

    def _end_probe(self) -> None:
        if self._probe is not None:
            self._probe.close()
            self._probe = None
        self._probe_left = 0

    # ------------------------------------------------------------------ results
    def mesh(self, ordered: bool = True, empty_on_error: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Marching-cubes mesh of the fused TSDF: ``(V (N,3), F (M,3), N (N,3))``, world frame, mm.

        ``ordered`` (default): in one fixed order, the same on every call; False: in Open3D's own order,
        which changes from call to call, without the sort's cost (a snapshot that is only drawn).
        ``empty_on_error`` (default, the live snapshots): an error of Open3D's gives an empty mesh, said in the
        log; False (the mesh a job keeps): only Open3D's refusal of a grid without blocks does, anything else is
        raised (an empty mesh must not pass for the result of a mesh that could not be made)."""
        self._check_open()
        empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3)))
        if self.markerless is None or self.markerless.n_integrated == 0:
            return empty
        try:
            return self.markerless.extract_mesh(ordered=ordered)
        except (RuntimeError, MemoryError) as exc:  # Open3D raises instead of returning an empty mesh; its lack of
            # memory is a MemoryError since 2026-12-21 (a RuntimeError before): the live snapshot draws nothing either way
            if not empty_on_error and not (isinstance(exc, RuntimeError) and _open3d_empty(exc)):
                raise
            log.warning("mesh extraction failed (%s); returning an empty mesh", exc)
            return empty

    def mesh_with_sigma(self, with_looks: bool = False) -> tuple:
        """:meth:`mesh` plus each vertex's standard deviation (mm, float32), or ``None`` when the
        reconstruction is Open3D's (no confidence); with ``with_looks`` also each vertex's count of
        independent looks (float32, :meth:`ConfidenceTsdf.extract_mesh`), ``None`` the same way."""
        self.finish_start()
        self.finish_probation()
        if not self.has_confidence:
            V, F, N = self.mesh(empty_on_error=False)
            return (V, F, N, None, None) if with_looks else (V, F, N, None)
        self._check_open()
        empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3)), np.zeros(0, np.float32))
        if with_looks:
            empty += (np.zeros(0, np.float32),)
        if self.markerless.n_integrated == 0:
            return empty
        try:
            return self.markerless.extract_mesh(with_sigma=True, with_looks=with_looks)
        except RuntimeError as exc:  # only Open3D's refusal of a grid without blocks is an empty mesh (see mesh)
            if not _open3d_empty(exc):
                raise
            log.warning("mesh extraction failed (%s); returning an empty mesh", exc)
            return empty

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """TSDF zero-crossing points and normals ``(P, N)`` (world, mm), e.g. for Poisson meshing."""
        self._check_open()
        self.finish_start()
        self.finish_probation()
        empty = (np.zeros((0, 3)), np.zeros((0, 3)))
        if self.markerless is None or self.markerless.n_integrated == 0:
            return empty
        try:
            return self.markerless.extract_points()
        except RuntimeError as exc:
            log.warning("point extraction failed (%s); returning no points", exc)
            return empty

    def laser_cloud(self) -> LaserCloud:
        """The accumulated laser points (world frame, mm)."""
        if not self._closed:
            self.finish_start()
            self.finish_probation()
        return self.cloud

    def release_model(self) -> MarkerlessTracker | ConfidenceTsdf | None:
        """Hand over the reconstruction model (for another pipeline's ``model``): this pipeline
        no longer has one, and :meth:`close` leaves it alone."""
        self._check_open()
        self.finish_start()
        self.finish_probation()
        m, self.markerless = self.markerless, None
        if self.tracker is m:
            self.tracker = None
        return m

    def trajectory(self) -> list[tuple[float, np.ndarray, bool]]:
        """``[(t, T_wc, ok), ...]`` for every processed frame (failed frames carry the last good pose). The poses of
        the scan's start are those it ended with (module docstring, "The scan's start")."""
        if not self._closed:
            self.finish_start()
            self.finish_probation()
        return [(t, T.copy(), ok) for t, T, ok in self._trajectory]

    def mark_lost(self, reason: str) -> None:
        """The camera may have moved unobserved (live processing was off for a while): the next frame is no ordinary
        successor of the last one. The markerless trackers (the tracking one, the fusion model when it is another
        MarkerlessTracker, the detail probe) are put into their lost state (:meth:`MarkerlessTracker.mark_lost`: the next frame
        relocalises, nothing is fused); the previous frame's time is forgotten, so no gyro rotation is asked for an
        interval the buffer may not cover; the feature odometry goes dormant and forgets its frames (it would start
        from the last tracked frame as from the one before). Its counts, the trajectory and the models stay. The marker
        tracker keeps no step from frame to frame (each frame is posed from the tag map): left alone."""
        self._check_open()
        self.drop_ahead()  # the frame chosen ahead came before the camera moved unobserved: its caller drops it too
        done = []
        for trk in (self.tracker, self.markerless, self._probe):
            # the fusion model may be a ConfidenceTsdf (no tracking state: nothing to mark)
            if isinstance(trk, MarkerlessTracker) and not any(trk is d for d in done):
                trk.mark_lost(reason)
                done.append(trk)
        self._t_prev = None
        self.forget_near()  # the near switch's memory: the next frame is no ordinary successor ("Near depth")
        if self.features is not None:
            self.features.reset()
        self._fo_awake = False
        self._fo_icp_run = 0
        self._fo_prev = self._fo_run = None
        self._fo_feat_run = 0

    def reset(self) -> None:
        """Start a new scan: forget the models, the marker map, the laser cloud and the trajectory.

        Calibration, parameters and buffered IMU samples are kept.
        """
        self._check_open()
        self.drop_ahead()
        if self.markerless is not None:
            self.markerless.reset()
        if self.dual_model:
            self.tracker.reset()
        self._end_probe()
        self._probe_left = DETAIL_PROBE_FRAMES
        self._start = [] if self.start_frames else None
        self._start_due = False
        self._start_wide = False
        self._held_now = None
        self.start_report = None
        self._probation_reset()  # a re-lock still on probation is forgotten with the scan
        if self.markers is not None:
            self.markers.reset()
        self.cloud.clear()
        self.laser_rejected = {}
        self.laser_capped = {}
        for entry in self.planes_left_out.values():
            entry.update(dict.fromkeys(LEFT_OUT_COUNTS, 0))
        if self.laser_depth_gaps is not None:
            self.laser_depth_gaps = {}
        self._trajectory = []
        self._t_prev = None
        self._n_frames = 0
        self._n_ok = 0
        self.forget_near()
        self._near_frames = [0, 0]
        self.reset_features()
        self._fo_broken = False
        if self._ps is not None:
            self._ps.reset_reference()

    def close(self) -> None:
        """Release the voxel grids and trackers. The pipeline cannot be used afterwards."""
        self._closed = True
        with self._prep_lock:  # from here on prepare() begins nothing
            pool, self._prep_pool = self._prep_pool, None
        if pool is not None:  # what has not begun never does; what is running (a few ms) is waited for
            pool.shutdown(wait=True, cancel_futures=True)
        self.drop_ahead()
        if self.depth_estimator is not None:  # its worker thread for a depth begun ahead ends
            self.depth_estimator.close()
        if self._wide is not None:  # the near search's too (near_report keeps what it was)
            self._wide.close()
            self._wide = None
        self._start = None  # frames still held back are dropped
        self._prob_now = None
        self.finish_probation()  # ... and those of a re-lock on probation are left out: none stays marked tracked
        if self._laser_pool is not None:
            self._laser_pool.shutdown(wait=True)
            self._laser_pool = None
        if self._ps is not None:  # its worker ends; its numbers stay readable
            self._ps.close()
        self._filter_pending = None  # a filter that was started and not collected is waited for here
        if isinstance(self._track_filter_gpu, TrackingFilterGpu):
            self._track_filter_gpu.close()
        self._track_filter_gpu = False
        self._end_probe()
        for tr in (self.tracker, self.markerless):
            if tr is not None:
                tr.close()
        self.markerless = None
        self.tracker = None
        self.markers = None
        self.depth_estimator = None
        self._depth_maker = None
        self.gyro = None
        self.imu_judge = None

    def __enter__(self) -> "FramePipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
