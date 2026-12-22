"""Markerless frame-to-model tracking with TSDF fusion (KinectFusion style, Open3D tensor TSDF or a GPU volume).

Per frame (:meth:`MarkerlessTracker.track`):

1. **Prediction.** ``T_pred = T_last @ [R_rel | t_rel]``: ``R_rel`` is the gyro prior ``R_prior``
   (rotation about the camera centre; ``v_prev = R_prior @ v_cur``, see
   :class:`ohs.track.imu_prior.GyroPredictor`), else the constant-velocity rotation, else ``I``;
   ``t_rel`` is the constant-velocity translation (``FusionParams.constant_velocity``).
2. **Model view.** The TSDF is ray cast at ``T_pred`` (Open3D ``VoxelBlockGrid.ray_cast``, at
   ``raycast_scale`` of the input resolution). Open3D marches with nearest-voxel TSDF lookups,
   which leaves a ~half-voxel bias and a staircase (p90 1.3 mm on a plane at 2 mm voxels), so
   every hit is moved onto the zero crossing of the *trilinear* TSDF by an exact Newton step
   (corner values and weights come from the ray cast's ``index``/``interp_ratio`` outputs, the
   gradient along the ray is computed analytically). A cheaper projective step (``dTSDF/dt``
   assumed -1/trunc) left a view-dependent bias of ~0.05 deg per frame. Normals are the TSDF
   gradients, box-averaged over ``model_normal_window`` pixels: raw gradients of a young model
   are so noisy (~18 deg after one frame at 1 mm voxels) that point-to-plane ICP barely moves
   along sliding directions.
3. **Registration.** Multi-scale projective point-to-plane Gauss-Newton ICP (numpy): source =
   current depth back-projected at strides ``icp_strides`` (with normals for a compatibility
   test), target = the refined model maps; distance and normal gates, Huber weights, a rotation
   prior (strong ``gyro_sigma_deg`` when ``R_prior`` is given, weak otherwise) and a weak
   translation prior. The priors make geometrically degenerate scenes (a sphere on a plane is
   symmetric about its vertical axis; a flat panel lets the scanner slide) well-posed:
   unobservable directions stay at the prediction, which carries the gyro.
   ``info["degenerate"]`` flags such geometry (heuristic, see ``degenerate_eig_ratio``), and
   ``info["weak"]`` says which motions it allows (see "Weak directions" below).
4. **Gates.** Enough valid depth and model pixels, fitness (inlier fraction at the finest
   level), point-to-plane inlier RMSE, and the jump from the prediction (``max_jump_mm`` /
   ``max_jump_deg``).
5. **Fusion.** On success the frame is integrated into the TSDF.

On failure the result has ``ok=False``, ``T_wc`` = the last good pose and ``info["reason"]`` one
of ``no_depth`` (too few valid pixels), ``bad_depth`` (no locally smooth surface), ``model_not_visible``,
``diverged``, ``few_inliers``, ``low_fitness``, ``high_rmse``, ``jump``; nothing is integrated.
The following frames relocalise from the last good pose rotated by the gyro rotation
accumulated since then (``R_prior`` of every call is chained; without a gyro: the plain last
good pose). The coarse correspondence distances and the jump gates are widened by
``1 + n_lost`` (at most ``max_widen``) and an extra coarse level is added; the finest level is
never widened, so the acceptance gates keep their meaning.

**Weak directions** (``info["weak"]``). The eigen-directions of the final ICP information below
``degenerate_eig_ratio`` of the strongest (rotations scaled to mm at the scene distance) are the
motions the surface can't pin down. Their span is classified, since weak eigenvectors mix
freely:
- ``"slide"`` when it holds a translation (a flat area);
- ``"turn"`` when it holds a rotation about any axis (a sphere's axis, a flat area's normal).

``axis`` is that direction in the camera frame. The soft priors hold these directions at the
prediction (gyro, constant velocity), blended with whatever weak information the data has. The
live app turns them into hints: sliding even with the gyro, turning only without it.

**Detailed parts** (``track(alt_depth=...)``). The pipeline tracks on filtered depth (see
:func:`ohs.app.pipeline.tracking_depth`), which suppresses the dots' camera-fixed error on smooth
surfaces by eroding around every depth step. A detailed part (a carburetor, a machined bracket) is
all steps, so the filter erases most of it: what is left, often the bench it stands on, can't hold
the scanner's sideways motion, and the pose slides away. Each frame's final ICP therefore measures
how well its input holds the weakest translation while the gyro holds the rotation
(:func:`_translation_strength`, ``info["trans_strength"]``). On the simulator the filtered depth
of smooth parts holds 1e-3 to 1e-2, and that of detailed parts 1e-5 to 4e-5. Such a scan is
tracked on ``alt_depth``, the filtered depth plus the raw depth wherever the filter dropped a
pixel, from its first frame (:attr:`MarkerlessTracker.detail_mode`): the pipeline finds out with a
second tracker over the first frames (``ohs.app.pipeline``, "Detailed parts"). Retrying single
weak frames with ``alt_depth`` did not work: the part enters the model at poses that already
slid, the filter's leftover fragments of it then look well held but are biased, and on the door
trim it only made the worst frames worse. A frame that fails a gate still tries ``alt_depth``
before it is lost (``VALIDATION.md``, "Large and detailed parts").

**The velocity guard** (``FusionParams.velocity_max_accel``, Open3D model; off in this class by
default, on in the processing pipeline's CPU path since 2026-11-20: :mod:`ohs.app.pipeline`, "The CPU
path's defaults"; on the GPU model only with ``FusionParams.gpu_velocity_guard``, off by default, ENGINE_PLAN
X4). On a
scene the depth barely holds sideways (a dark part a few percent of the image, the rest a bench), one
frame can be pushed far off, and the constant-velocity prediction then carries the error on: the
directions the data cannot hold stay at the prediction, so a wrong velocity repeats every frame. With the
guard, the velocity a frame carries into the next prediction (not its pose, which is what ICP found)
differs from the last one by at most ``velocity_max_accel`` times the frame time, and the first one after
the start or a lost frame is at most :data:`VELOCITY_MAX_SPEED`. The bounds come from the simulator's hand
(at most 0.48 m/s^2 and 119 mm/s over the F14 recordings) with margins of 4 and 2.5
(:data:`VELOCITY_MAX_ACCEL`, 2 m/s^2: 2.2 mm a frame at 30 frames a second). A frame it acted on says
so: ``info["velocity_guard_mm"]``, how much of its velocity (mm a frame) was not carried on. The ICP's own
information was no guide: the frame that started the dark bracket's slide held its weakest translation
at 5e-3, ten times the detail-mode threshold (``MAINTENANCE_PLAN.md`` F14).

**A weakly held step** (``FusionParams.weak_step_strength``, ``weak_step_mm``, ``weak_step_mode``; ENGINE_PLAN
X4b (c); both models; off unless set). On the GPU path the hole plate 120 mm above its background lost tracking
at frame 52: one frame landed 4.2 mm off its truth from a start 1.7 mm off while the tracker's own numbers looked
healthy, and the constant-velocity prediction carried the jump on (8 and 23 mm off at the next two starts). Its
translation was weakly held (``trans_strength`` 3.6e-4). With the setting, a frame that holds its weakest
translation (``info["trans_axis"]``, the smallest eigenvector of the ICP information's translation block) less
than ``weak_step_strength``, and whose step along that direction differs from the last carried step by more than
``weak_step_mm``, carries that direction's last step instead ("hold") or also takes its own jump there back out of
the next prediction ("undo"). Its pose is what ICP found; ``info["weak_step_mm"]`` says how far the carried step
moved.

**A frame that slides into another fit** (``FusionParams.slip_check_mm``, ``slip_starts``, ``slip_margin``; ENGINE_PLAN
X4c; both models; off unless set). The hole plate's frame 52 above, measured against the truth before it was fused:
its prediction was 1.6 mm off, and ICP slid 6.7 mm from it along the weakly held direction (along the table) and
stopped 5.1 mm off. Started from the true pose the same ICP stays there (0.35 mm), and so does every other start
tried (the last pose without the carried step, the prediction without the coarsest level: 0.2 to 0.9 mm). The
model agrees better with the frame there: the truncated point-to-plane cost (:meth:`MarkerlessTracker._agreement`,
which also counts the frame's points that find no model point) is 2.97 against 3.26 mm^2, where on the frames
around it the results of those starts lie within 0.5 mm of each other and their costs within 0.03. ICP's own
numbers did not show it (fitness 0.80 against 0.81, rmse as usual): its cost leaves out the points it loses, and the
slide lost 2 % of them. With the setting, a frame whose step along its weakest translation (``info["trans_axis"]``)
leaves the prediction by more than ``slip_check_mm`` is registered again from ``slip_starts`` ("rest": the last pose
turned by the gyro, without the carried step; "fine": the prediction without the coarsest ICP level) and keeps the
result with the lowest cost when it beats the first by more than ``slip_margin``; ``info["slip_check"]`` says what
was compared and kept. The frames that did not slide that far are tracked exactly as without it. Measured on the
frame pass (2026-11-22, ``slip_check_mm`` 3): the hole plate's slip is held with and without the scan's start, at
every start length tried (path max after the start 2.3 to 3.1 mm, from 16.3 and up to 19.1). It does not mend
bracket seed 1's frames 151 to 166 (never acts there): those land 1 to 1.6 mm off because the model, fused at
poses a few tenths of a mm off, pulls them (against a model of the same frames at true poses they land 0.1 mm off),
which no second start can mend. Not adopted (ENGINE_PLAN X4c).

**The newest frame held out of the model** (``FusionParams.fuse_lag``, ``fuse_lag_detail_only``; ENGINE_PLAN X4c; both
models; off unless set). Measured on bracket seed 1, frames 100 to 200, against the truth before fusion: each frame
lands off along its weakest translation only (``info["trans_axis"]``), with no shared bias (mean 0.01 mm) and the sign
alternating from frame to frame (lag-one correlation -0.3 to -0.5), 0.45 mm rms where the translation is held at 6e-4
to 9e-4 and 0.19 mm on bracket seed 0 (1.2e-3 to 1.7e-3). A model of the same frames at their true poses does not
make that smaller (0.46 against 0.44 mm rms over frames 110 to 172), a shorter memory makes it larger (the last 5 /
10 / 30 / 60 frames: 0.69 / 0.61 / 0.55 / 0.46), but the same model without the newest frame makes it 0.38 (largest
1.01 against 1.63): where new surface comes into view the model there is mostly that frame, so the next frame
registers against its error and keeps it (frame 152 landed 1.63 mm off, and the path stayed about 1.3 mm off for the
next 15 frames). With the setting a tracked frame is fused only once the next ``fuse_lag`` frames have been
registered; its pose is what ICP found, and ``info["fuse_lag"]`` says how many frames are held. What is held is fused
when the model is read out (:meth:`extract_mesh`, :meth:`extract_points`) or a pose is given (:meth:`integrate`),
and :meth:`rebuild` forgets it. With ``fuse_lag_detail_only`` it acts only in detail mode, so a smooth part is
tracked exactly as before. Measured 2026-11-22 (``fuse_lag`` 1, with ``slip_check_mm`` 3): bracket seed 1's path max
stays at 1.77 to 2.30 mm for every start tried (2.40 today, 1.81 to 3.30 without it), the hole plate's at 2.4 to
3.2 mm; but on the small set of what Make mesh runs, other detail-mode scenes move both ways (the speckled bracket,
the hole plates' small features), so it is not adopted (ENGINE_PLAN X4c). Two frames (``fuse_lag`` 2) were worse.

**The pull along a table** (ENGINE_PLAN X0a; Open3D model only, each off unless set). Without a GPU the camera
path slid along the table on every simulated scene: started at the true pose of a frame, ICP against the Open3D
model moved the camera 3.4 to 6.6 mm along it (the GPU model: 0.4 to 1.2 mm), even a frame against its own
one-frame model 0.65 mm (GPU 0.05). Three settings act on it:

* ``FusionParams.model_normals = "vertex_map"``: the model's normals from its refined vertex map (central
  differences, none across a depth step over :data:`VERTEX_MAP_STEP_MM`) instead of the TSDF's gradients. At
  2 mm voxels a 0.5 mm step fuses into a ramp several voxels wide whose gradient normals tilt the other way
  than its vertices; on exact depth of a 0.5 mm plate a frame against its own model moved 8 mm with them and
  0.5 mm with the vertex map's.
* ``FusionParams.raycast_border_mm``: the GPU model's border rule (``ohs.track.volume_gpu``, rule (iv)) on the
  Open3D ray cast, with nearest-voxel lookups: a hit is kept only when :data:`BORDER_PROBES` probes on a circle
  of that radius around it, in its tangent plane, lie in fused voxels.
* ``FusionParams.velocity_from_rest``: with the velocity guard, the first velocity after the start or a lost
  frame is bounded from rest (``velocity_max_accel`` times the frame time, 2.2 mm a frame at 30 frames a
  second) instead of by :data:`VELOCITY_MAX_SPEED`.

Two stronger treatments from the literature made tracking worse on the simulator
(VALIDATION.md, "Degeneracy-aware tracking"), so neither is used:
- remapping the update so that ICP never moves along weak directions (Zhang, Kaess and Singh
  2016) throws away the little, correct information a crease or a hole edge gives;
- geometrically stable sampling (Gelfand et al. 2003) favours grazing points, whose stereo depth
  is the least reliable. It may pay off once points carry a depth confidence.

**A sparse first model** (ENGINE_PLAN X4g; the second cast on by default, the re-seed off). The owner's scanner without a working dot projector
tracked ONE frame of each live scan and was then lost (``model_not_visible``) for the whole scan. Its first frame's
filtered depth is in fragments, and the GPU model's ray cast keeps only hits with ``gpu_border_mm`` (8 mm) of
observed surface all round: emulated on the Open3D model (``raycast_border_mm`` 8, recording 2026-12-13 220726,
every 5th frame, half size) that one-frame model shows a median 217 pixels (0 at full size), under ``min_model_px``
300. A lost frame is never fused, so the model stays that first frame for ever: 1 of 154 frames tracked (no border
113, a 2 mm border 127; on the GPU 1 of 120). Two rules act on it:

* **The second cast** (``FusionParams.sparse_border_mm``, 2 mm, one tracking voxel; ``sparse_young_frames``). A
  ray cast with a border rule (the GPU model's, or ``raycast_border_mm`` here; the plain Open3D model has none and is
  unchanged) is cast once more with the small border (on the GPU the same kernel with another radius,
  :meth:`ohs.track.volume_gpu.GpuTsdfVolume.raycast_start`; here the same hits tested again), and that cast is used
  if it reaches ``min_model_px`` and shows more pixels. It acts only on a frame the full border cannot register:

  - (a) at any model age, when the first cast shows fewer than ``min_model_px`` (a frame that was lost before);
  - (b) when the registration against the full border fails ``few_inliers`` or ``low_fitness`` (on recording 220726
    the 8 mm cast of the first two frames showed about 1930 pixels and ICP failed on it): the small cast is made,
    and the frame is registered again against it when the model is young or FRAGMENTED, i.e. the full border keeps
    fewer than ``sparse_fragmented_ratio`` (0.6) of the small border's pixels; the result is kept only if it passes
    every gate (the young limit is ``sparse_young_frames``, fused and held out; a model of three strip frames cast at
  8 mm showed 360 pixels and gave 31 inliers, so it fails ``few_inliers`` and comes here). An earlier rule that
  took the small border on a young model whenever the 8 mm cast showed fewer pixels than the finest ICP level
  needs (1200 at half size), before trying it, changed frames that registered on the full border (the scorecard's
  hard-speck recording, ``traj_max`` 2 mm worse on the GPU) and was removed. On the GPU model a scan of fragments stays fragments at any age: with the young rule alone 220726
    tracked its first 21 frames and was lost for the rest (``few_inliers``). On a dense model the 8 mm rule only
    trims the rim (ratio 0.91 to 0.95 on the simulator, 0.68 with a sliver of it in view); on strip models it was
    0.002 to 0.53. So on a dense established model a lost frame costs one extra cast and no second registration,
    and no pose on 2 mm-border hits, the edge-biased surface the 8 mm rule keeps out (``ohs.track.volume_gpu``,
    "Why the border test"), is ever accepted there. An isolated small part (a 58 mm patch: 0.46) counts as
    fragmented.

  **The memory** (``sparse_recheck_frames``, 10; 0: off): a frame accepted on the small border whose own ratio is
  under ``sparse_fragmented_ratio`` (a fragmented model; a young dense one that took the small border by (a) or
  (b) does not enter it) makes the next frames cast the small border first (one cast, one registration). Every
  ``sparse_recheck_frames`` frames the full border is cast too and the frame is registered against it first: when
  that passes every gate it is the frame's pose and the memory ends (so a small part, which stays "fragmented" by
  the ratio, goes back to the full border as soon as it registers there); otherwise the frame registers on the
  small border, and the memory ends after it when the ratio has reached ``sparse_fragmented_ratio``. A lost frame,
  :meth:`reset`, :meth:`rebuild` and :meth:`integrate` end it too. Its cost: on the frames between re-checks one
  cast and one registration, as without it (the small border instead of the full one); at a re-check one more cast
  and one more registration (the full border's), the second only when the full one fails.

  ``info`` when the small cast was made: ``n_model_px`` (always: the pixels of the view the pose was registered
  on, or of the view that was too small), ``n_full_px`` and ``n_small_px`` (each border's pixels, when that cast
  was made), ``sparse_ratio`` (their ratio), ``sparse_rule`` ("pixels", "young", "fragmented" or "dense": not
  registered again), ``sparse_model`` (True when the pose was accepted on the small border: the frame registered
  on sparse depth), ``raycast_border_mm`` (the border of that view), ``model_frames``, ``sparse_retry`` "icp" for
  (b); with the memory ``sparse_mode``, ``sparse_recheck`` ("passed" / "failed": the full border's registration)
  and ``sparse_mode_exit``. :attr:`MarkerlessTracker.sparse_frames` counts the frames accepted on the small border
  since :meth:`reset` (in ``info["sparse_frames"]`` once above 0): the share of a scan registered on sparse depth.
  What does not change, bit for bit (the invariant): a scan in which every frame registers on the full border, young
  or not, is unchanged; a scan can differ only from its first frame that the full border could not register (lost
  before: fewer than ``min_model_px``, or a gate failed), since the small border is cast only then and the memory
  is entered only after such a frame. No frame with a ratio of at least ``sparse_fragmented_ratio`` (a dense view)
  enters the memory. :meth:`register` has the same rules without the memory; the slip check's and
  :meth:`_agreement`'s casts use the border of the view they are compared with (the full border's view: the same
  casts as before).
  Measured on the CPU emulation (half size, every 5th frame; the GPU numbers decide): 220726 119 of 154 (116
  without the memory), 220744 32 of 147 (24 without); before 1 and 1, no border 113 and 22. On the CPU emulation the
  real models are not fragmented once older: the ratio at the frames that failed ICP was 0.66 to 0.89 (220726) and
  0.78 to 0.96 (220744), like a dense model, so there the fragment rule rescues none of them.
* **The re-seed** (``FusionParams.reseed_max_frames`` 3, ``reseed_after_lost``: OFF by default, ``None``; 15 is
  the value tested). A model of at most
  ``reseed_max_frames`` fused frames whose tracker has been lost for ``reseed_after_lost`` frames with usable depth
  (``no_depth`` and ``bad_depth`` frames do not count) is forgotten and a new one is seeded with the current frame,
  at the last good pose turned by the gyro rotation since then (without a gyro, or with a gap in it: the last good
  pose). That frame is reported as a first frame is (``ok``, ``info["first_frame"]``) with ``info["reseeded"]``,
  ``"reseed_dropped"`` (the frames the old model held) and ``"reseed_lost"``. Its pose is a guess, not a
  registration: the frames tracked before it are in a model that no longer exists, and their poses are only as
  consistent with the new one as the gyro and a held position make them. An established model (more fused frames)
  is never reset by this. It stays off until the consumers of poses handle it, and it never fired on the two
  recordings above (their models grew past 3 frames at once). What they must do on ``info["reseeded"]``:
  ``ohs.app.pipeline`` marks the ``reseed_dropped`` frames tracked before it not ok in the trajectory and takes
  them out of the final model, the fused-depth spool and the laser cloud (or rebuilds without them); a re-seed
  inside the scan's start restarts the held frames at the re-seed frame; the detail probe is reset or ended so a
  takeover does not switch worlds. ``ohs.server.session`` drops the ring, keyframe and coverage entries of the
  frames before it, so the live preview does not mix the two worlds.

**A patchy start** (:attr:`MarkerlessTracker.young_retry`; Open3D model only, off unless :mod:`ohs.app.pipeline`
switches it on: the processor path at full resolution, the tracker on the raw depth only). The owner's scan of
2026-12-16 16:11, without the dot pattern, tracked 1 of 2,935 frames on the processor path and 2,388 on the graphics
card. The matcher was not the reason (165,000 against 184,000 pixels with depth in the first frame). Leaving out the
hole borders ("Detailed parts" in the pipeline) took 44 % of them, and two rules of this path then lost the start:

* the second frame had 186 inliers of 559 points (fitness 0.33, rms 0.39 mm), and ``min_inliers`` asks for 300. That
  is a count at whatever stride the finest level has: at full resolution it samples every 8th pixel, a quarter of the
  points a stride of 4 gives for the same surface;
* the ray cast shows only surface fused ``raycast_weight_threshold`` (8) times, *capped by the frame count*: in a
  model of up to 8 frames only what EVERY frame has seen. Patchy depth is not the same in two frames, so the model got
  smaller with every frame (17,700 pixels to 10,900 over nine) and the fitness fell under its gate at the seventh.

With the switch on, a frame that failed ``few_inliers`` or ``low_fitness`` while the model holds at most
:data:`YOUNG_RETRY_FRAMES` frames is registered again: against all surface seen :data:`YOUNG_RETRY_WEIGHT` time (when
that is less than the first cast asked for) and with :data:`YOUNG_RETRY_INLIERS` inliers. It is kept only when it
passes every other gate, and two of them tighter: an rms of at most :data:`YOUNG_RETRY_RMSE_MM` and a step of at most
:data:`YOUNG_RETRY_JUMP_MM` from the prediction (without them a plane tilted another way, no part of the scene, was
taken 20 mm off at a fitness of 0.29 and an rms of 1.2 mm). ``info["young_model"]`` says True (kept) or False (still
lost).
So a scan can differ only from its first frame that was lost before. The first 60 processed frames of that scan are
all tracked with it, within 0.9 mm and 0.1 deg of the graphics card's path; with the inlier count alone 4 of them.

**A relocalisation it can stand behind** (``FusionParams.relock_*``; ENGINE_PLAN X4q; every one off by default, the
live scan switches them on with :data:`LIVE_RELOCK`, Make mesh does not). The owner's live scan 10 processed 7.5
frames a second, so a frame after one or two lost frames came half a second after the last good one, the hand had
moved 43 to 86 mm, and the relocalisation started from the last good pose turned by the gyro, with no translation: two
re-locks landed 58 and 94 mm from the true place (rotation right to under a degree) at fitness 0.29 and 0.30, passed
every gate (40 mm times the widening) and were fused at once into every model; one stayed 94 mm off for 5 s. Right
re-locks of the same scan had fitness 0.63 and 0.65: fitness, the share of agreeing pixels and the share of pixels
where the frame sees past the model's surface do not tell a right re-lock from a wrong one (the oracle run of REPORT
X4q). What does: **the free space the model has seen.** The tracking model writes the space in front of every surface
it sees as empty (the GPU model throughout the view; the Open3D model near its surfaces), so a frame registered at a
wrong place puts its surfaces where the model has seen nothing. The share of the frame's compared points that do,
:meth:`MarkerlessTracker._empty_frac` (``info["empty_frac"]``), was 0.1 to 2.3 % at the five right re-locks of scan 10
and 25 to 28 % at the two wrong ones; ordinary tracked frames 0.45 % on the median, 6.3 % at the worst of 20.

* **Refused when it contradicts the model** (``relock_empty_max``): a frame registered after lost frames whose
  ``empty_frac`` is above the limit is lost, "relock_contradicts"; one whose share cannot be taken (no point to
  classify) is lost too, "relock_unjudged". A tracker whose model has no look-up at all (the Open3D model on a GPU
  device), or whose look-up failed (an OpenCL error mid-scan: one warning, never raised out of :meth:`track`), has
  the rule off until the next reset: one log line, ``info["relock_rule"]`` False, and re-locks judged as before the
  rule, from the one start, rather than every one refused for good.
* **The bar, after a loss of any length** (:data:`LIVE_RELOCK` since 2026-12-19: 0.03, no limit on the loss). Over
  1,146 simulated losses of 0.5 to 8 s across the whole of scan 10 (GPU model, truth from Make mesh's path) right
  re-locks had a share of at most 0.026 (0.036 with the model drifting 2 mm / 0.2 deg), at most 0.010 after 4 s or
  more lost; wrong ones a median of 0.07 to 0.10. 0.03 refuses 38 of 53 wrong and 0 of 246 right (drifting: 24 of 33,
  1 of 171); the 0.12 and the 4 s limit before refused none of them. One scan, the levels fitted on it.
* **Only while the loss is short, when set** (``relock_rule_max_lost_s``; ``relock_rule_max_lost`` lost frames when
  the frames have no times; None in :data:`LIVE_RELOCK` since 2026-12-19, 4 s / 50 frames before): after a longer loss
  the rule stands aside, the re-lock is taken from the one start as without the rule (no "relock_contradicts",
  "relock_unsure" or "relock_unjudged"), its share is still reported and ``info["relock_rule"]`` says "not judged:
  lost 5.12 s". The 2026-12-15 study behind the limit: on scan 10 the wrong re-locks it refused came after 2 to 11
  lost frames; after 5 to 7 s of loss it refused right ones (share up to 0.171) and never caught a wrong one (a twin
  90 mm along repeated geometry scores 0.000: no free-space measure sees it). Not safe: that study judged them
  against Make mesh's path, itself about 95 mm off from picture 60197 to 60900 (it came back from a 4.9 s loss one
  pitch along the part's repeated shape and jumped home at 60912; the live replays track straight through).
* **Starts compared** (``relock_velocity_starts``, ``relock_velocity_tau_s``): it is registered from the prediction
  ("rest", the last good pose turned by the gyro) and from that pose moved by each fraction of the last good velocity
  carried through the time lost, decayed (``v * tau * (1 - exp(-dt / tau))``: half the plain constant velocity at
  0.55 s with tau 0.35 s). Every result is gated from its own start and from the prediction (a velocity start may not
  carry a result past the prediction's jump gate). Of the results that pass every gate and the free-space test, those
  within ``relock_equal_empty`` of the lowest ``empty_frac`` are equals (the right re-locks of scan 10 spread over
  0.1 to 2.3 %) and the highest fitness among them is kept. When another equal is a different pose
  (``relock_agree_mm``, :data:`RELOCK_AGREE_DEG`) with a fitness within ``relock_unsure_fitness`` of the kept one's,
  the model cannot tell which is right: lost, "relock_unsure". ``info["candidate"]`` names the start kept. On scan 10
  the velocity did not point where the hand went (the plain constant velocity was never nearer the true place than no
  translation at five re-locks), so the extra start finds the right place when it is near; at 60931 it landed worse
  (4.1 % against 0.3 %) and is not kept.

**How** ``empty_frac`` **is measured** (:meth:`MarkerlessTracker._empty_frac`; the oracle's ``front_empty_2 /
(agree_2 + behind_2 + front_empty_2 + front_band_2)``, REPORT X4q). The frame's finest-level ICP points at the
registered pose are projected into the ray cast the registration used (cast at its start, the points moved by the
ICP's correction, as ICP associates them). Points that fall on no model pixel are not counted ("unknown"). The others,
by their depth along the camera z against the model's surface there (:data:`EMPTY_TOL_MM`, 2 mm): "agree" (within it),
"behind" (farther), "front" (nearer). Each front point is looked up in the tracking model at its world position, the
nearest voxel (``rint(X / voxel)``): "empty" when the voxel was observed (weight > 0) with a TSDF of at least
:data:`EMPTY_TSDF` (0.99: at least the truncation from every surface: the model saw that space empty), "band" when
observed with a lower TSDF (near a surface the caster did not accept: young, low weight, an edge, the border rule),
"unseen" when never observed (weight 0, or outside the GPU window, or no Open3D block there): no contradiction, left
out of the share. ``empty_frac = empty / (agree + behind + empty + band)``; None when that is 0. Never-seen space is
left out by construction, so a first view of new surface in front of an old hit is no contradiction. The look-up: on
the GPU model the kernel ``ohs_tsdf_sample`` (:meth:`ohs.track.volume_gpu.GpuTsdfVolume.sample`; its processor twin
:func:`ohs.track.volume_gpu.sample_host` reads the downloaded volume with the same index arithmetic); on the Open3D
model (processor path) the block hash map and the voxel attributes (CPU device only; on another device the measure is
not available: None). The ray cast alone counted the band as empty (on scan 10 a median 7.8 % of ordinary frames, 41 %
at the right re-lock 57123): it does not separate. It is measured on every registered frame while
``relock_empty_max`` is set (the live scan), reported in ``info["empty_frac"]`` and gates only re-locks; with the
settings off nothing of it runs.

``info["relock"]`` (a frame after lost frames with a setting on): each start's ``reason`` (None: passed),
``start_mm`` (from the prediction), ``fitness``, ``rmse_mm``, ``moved_mm`` (from its start), ``empty_frac`` and its
counts ``n_near``, ``n_empty``, ``n_band``; and ``kept``, ``equals``, ``rivals``, ``counts`` (the kept one's, also
``info["empty_counts"]``, as on every registered frame while the measure runs). What does not change: every frame with the settings off.

**A search after a long loss** (``FusionParams.relock_search_every``; 2026-12-22; off by default, Make mesh with ``[process] relock_search`` switches it
on: ``ohs.app.pipeline``, ``PipelineParams.relock_search``). A lost frame is registered from the last good pose turned
by the gyro, with no translation (and, with the settings above, from that pose moved by a fraction of a second of the
last velocity). ICP reaches about 20 mm from its start (the coarsest correspondences 15 mm, 22.5 mm on the extra level;
the translation prior 20 mm), so once the hand has moved on by more while nothing could be registered (the owner's 489 s
engine scan: 11 s too close, then lost for the 284 s left, though the part was back in view) every later frame fails
(``few_inliers``, then ``model_not_visible`` once the gyro has turned the view off the model) and no failure is logged.
With the setting, once ``relock_search_every`` frames are lost and then at most once in that many lost frames
(:meth:`MarkerlessTracker._search_allowed`; also when the model is not visible from the prediction), the offsets of the
prediction's position within the search's reach (20 mm plus :data:`RELOCK_SEARCH_SPEED` times the time lost, at most the
jump gate, ``max_jump_mm`` times the widening) are scored: the share of the frame's coarsest points that fall next to
the model's surface (the ray casts at up to :data:`RELOCK_SEARCH_VIEWS` of the last good poses, made once a loss), on a
24 mm grid (:data:`RELOCK_SEARCH_ROUNDS`). Its peaks over the whole reach (each :data:`RELOCK_SEARCH_SEED_APART_MM` from
a better one; equal scores nearest the prediction first) are refined on a 6 mm grid, and the best
:data:`RELOCK_SEARCH_TRIES` distinct ones are registered as a relocalisation's starts are, with the gyro's rotation: cast
with the model's own border, gated from their own start and from the prediction (the jump gate as without the search),
each measured for the share of its points in space the model saw empty. The frame's own re-lock, when it found one, is
one of the results. The place is the clear result (share at most ``relock_empty_max``, else
:data:`RELOCK_SEARCH_EMPTY_MAX`, the live bar) with the highest fitness, if it fits at least
:data:`RELOCK_SEARCH_FIT_SHARE` of the median fitness of the last tracked frames; it is refused ("relock_unsure") when
another result passed clear at a different pose with a fitness within :data:`RELOCK_SEARCH_RIVAL_FITNESS` (a true place
that reaches past what the model has seen fits less well than a copy in seen space) and stays there when registered once
more from where it ended, among the starts and among the place turned both ways about each camera axis (through the middle of the frame's points) by what the gyro can have drifted
over the loss (:meth:`MarkerlessTracker._search_turn_deg`: three sigmas of ``gyro_sigma_deg`` per frame as a random
walk, :data:`RELOCK_TURN_BIAS_DPS` of bias, :data:`RELOCK_TURN_SCALE` of the angle turned, 4 to 10 deg), and
"relock_contradicts" when nothing that passed is clear. A place with no rival is not taken yet: the next frames register
it again (moved by the gyro's turn since) together with every other place the search registered, every place this loss
remembers and the frame's own re-lock (:meth:`MarkerlessTracker._search_recheck`), and it is taken when
:data:`RELOCK_SEARCH_CONFIRM` frames in a row found it within :data:`RELOCK_SEARCH_SAME_MM` of where it was carried, clear
and with no rival; a rival or a miss drops it (the frames in between are refused, "relock_unsure"). On a repeating shape
(a row of identical boxes, a ring of bosses with the gyro off by one pitch: ``tests/test_track_relock_lookalike.py``) a
copy fits as well as the true place, and only the rival test refuses it: so every clear place any search or re-check of
the loss found is remembered for the rest of the loss as the world move from the place it was found beside, and back
(:meth:`MarkerlessTracker._remember`, at most :data:`RELOCK_SEARCH_MEMORY`; on a repeating shape that move is the
shape's own, whichever copy the scanner is over and however the hand moved), and every later search and re-check
registers the place moved by each of them as a rival (offset "remembered"). A loss in which two places once fitted alike
stays unsure for them until one stops fitting (fails a gate, lies in seen-empty space or fits worse by the margin). A
search whose best score is under :data:`RELOCK_SEARCH_SCORE_MIN` (no part of the model within reach) registers nothing
(``why`` "low score"); after :data:`RELOCK_SEARCH_QUIET_AFTER_S` of loss such a search is followed by the next one
:data:`RELOCK_SEARCH_QUIET_S` later instead of ``relock_search_every`` frames, until a search scores again. From ``relock_search_every`` lost frames on (with depth or not: the hand moves on
all the same), a re-lock the frame's own starts found is never taken by itself: it is one of the results of a search or
a re-check, else the frame is refused ("relock_unsure", ``why`` "between searches"). The IMU judge, the weak-view gate
and, in Make mesh, the re-lock's probation then apply as to any re-lock. On the simulated blind stretch
(``tests/test_track_relock_search.py``) the tracker without it took a re-lock 130 to 245 mm off at fitness 0.25 to 0.34
from its own start and then tracked the copy of the surface it had fused there to the end, or stayed lost to the end
beside it. Without the model's look-up the search is off (one log line). ``info["relock_search"]``: ``reach_mm``,
``offsets`` scored, ``score`` (the best), ``turn_deg``, ``tried`` (each start's ``offset_mm`` ("own start", "turned",
"remembered", "candidate", "rival" or the offset), ``score``, ``reason``, ``fitness``, ``n_inliers``, ``moved_mm``, ``empty_frac``), ``candidate`` /
``recheck`` / ``confirmed``, ``kept`` (its index) or ``why`` none was taken, ``ms``; ``info["candidate"]`` is "search"
for a frame it placed. :attr:`MarkerlessTracker.search_counts` counts what it did over the scan. A found place, a
refusal, and the first and every 30th search that registered nothing are logged. Frames between the loss and the
re-lock stay lost and unfused, as before; a scan whose losses are all shorter than ``relock_search_every`` frames runs
exactly as without it.

**A view too weak to hold the position** (``FusionParams.weak_strength``, ``weak_jump_mm``; ENGINE_PLAN X4q piece 2;
off by default, :data:`LIVE_WEAK_VIEW` holds the settings). On the GPU live replay of scan 10 every step that slid off
Make mesh's path by more than 5 mm (9 of them, ordinary frames and one re-lock) held its weakest translation at
0.011-0.017 of the problem's strongest direction (``info["trans_strength"]``) and had moved 8.9 to 87 mm from the
prediction; good steps in views under 0.02 moved at most 4.4 mm. With the setting, a registered frame whose strength is
under ``weak_strength`` and whose move from the prediction within the translations it holds that weakly (the
eigen-directions of the translation information under ``weak_strength`` of the largest eigenvalue: the weakest one,
and on a plate both directions along it) exceeds ``weak_jump_mm`` is lost, "weak_view" (``info["weak_jump_mm"]``). A
move along what the view holds (toward a plate) is not counted. The prediction is the tracker's (after lost frames:
the last good pose, turned by the gyro), not widened with lost frames: a re-lock in a weak view must land within the
limit of it, so a hand that keeps moving over a weak view stays lost until the view is strong again or it comes back.
On the processor path (Open3D model) the same scan is weak far more often (683 of 2289 steps under 0.02 against about
50 on the GPU) and the gate lost it at 29 s for good (REPORT X4q piece 2). On the GPU model the replay of scan 10
with the gate kept every frame within 3.9 mm of Make mesh's path (118 mm at worst without it), refused 4 frames and
re-locked right after 13 lost frames. So the gate is in force only on the models ``weak_models`` names (the GPU model;
the live scan's :data:`LIVE_WEAK_VIEW`): on the Open3D model, also after a fall-back to it, it is off, one log line
says so, and ``info["weak_gate"]`` says on every registered frame whether it was in force (with ``weak_strength``
set). A lost tracker comes back once the view holds the position again (strength at least ``weak_strength``: the gate
no longer applies and the re-lock is judged as any other), within the jump gate (40 mm times 1 + lost frames, at most
``max_widen``) of its last pose and where ICP reaches from its starts.

**Model backends** (``FusionParams.model_backend``, :attr:`MarkerlessTracker.model_backend`):

* ``"open3d"``: the sparse Open3D ``VoxelBlockGrid`` above (CPU, or CUDA via ``device``). It
  keeps the whole scan, so it is the one to mesh (``extract_mesh`` / ``extract_points``).
* ``"gpu"``: :class:`ohs.track.volume_gpu.GpuTsdfVolume`, a dense *rolling* 2 mm-class cube that
  follows the scanner, integrated and ray cast in OpenCL on any GPU (``ohs.compute``). Its ray
  cast already lands on the trilinear zero crossing and box-averages the normals on the device,
  so it returns the same model maps as the Open3D path (same frames and units); ICP is
  unchanged. Its hits must lie ``gpu_border_mm`` inside the observed surface and their voxels
  must have been fused ``gpu_weight_threshold`` times (capped by the frame count): the
  borders of what was observed carry camera-fixed stereo errors, which Open3D's nearest-voxel
  ray cast happens to skip and which otherwise pull ICP (see the volume's module docstring).
  It is meant for the *tracking* model: surfaces that left the cube are
  forgotten. ``extract_mesh`` / ``extract_points`` still work (they copy the observed bricks
  into a CPU Open3D grid), but only for what is inside the cube. With this backend the ray cast
  is queued before the source points are computed, so the two overlap, and integration is
  asynchronous. It may truncate closer than the Open3D model (``FusionParams.gpu_trunc_mult``;
  the pipeline's tracking model: 2 voxels, 4 mm): a wide band swells edges and thin walls, and
  on stereo depth this model tracks as well with the short one, which the Open3D model does not
  (``VALIDATION.md``, "Where a tracked scan's shape errors come from").
* ``"auto"`` (default): ``"gpu"`` when :func:`ohs.compute.get_device` gives a GPU (and the volume
  can be created there), else ``"open3d"``. ``"gpu"`` raises when no GPU is available.

Open3D notes (0.20, verified empirically):

* everything is in **mm**: ``depth_scale=1``, ``voxel_size`` and depth limits in mm; extrinsics
  are ``T_cw`` in mm;
* ``integrate`` truncates the projected pixel coordinate; the integration intrinsics are shifted
  by +0.5 px so the lookup becomes round-to-nearest (removes a ~0.35 mm bias on tilted surfaces);
* ``ray_cast`` must never need as many "fragments" as its buffer holds: it then leaves blocks out
  of its range map and reads entries nobody filled in, which crashes or hangs now and then
  (:meth:`MarkerlessTracker._reserve_fragments` keeps the buffer larger than any cast can need);
* ``ray_cast`` hangs when ``range_map_down_factor`` does not divide the image size (a divisor is
  chosen automatically);
* ray-cast ``vertex``/``normal`` are in the camera frame and normals point *away* from the camera
  (flipped here); ``hashmap().key_tensor()`` includes inactive slots (only active keys are used).

The public API is in mm; :meth:`extract_mesh` returns outward normals and counter-clockwise faces.
The ``intensity`` image is accepted for API symmetry but not used: the projected dot pattern moves
with the scanner, so photometric alignment on these images would bias the motion towards zero.
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from ohs.geometry import invert_se3, make_se3, rotation_angle_deg, skew, so3_exp, so3_log
from ohs.types import TrackResult

__all__ = ["FusionParams", "MarkerlessTracker", "MODEL_BACKENDS"]

log = logging.getLogger(__name__)

MODEL_BACKENDS = ("auto", "open3d", "gpu")
MODEL_NORMALS = (None, "gradient", "vertex_map")  # FusionParams.model_normals (module docstring, "The pull along a table")
WEAK_STEP_MODES = ("hold", "undo")  # FusionParams.weak_step_mode (module docstring, "A weakly held step")
SLIP_STARTS = ("rest", "fine")  # FusionParams.slip_starts (module docstring, "A frame that slides into another fit")
O3D_THREADS_ENV = "OHS_O3D_THREADS"  # see _limit_open3d_threads


@contextlib.contextmanager
def open3d_threads(n: int) -> Iterator[None]:
    """Hold Open3D to ``n`` threads inside the block (the limit is process-wide while it lasts) and
    put back what was there before. For one repeatable run on the Open3D model, see
    :func:`_limit_open3d_threads`."""
    import open3d as o3d  # noqa: PLC0415 (optional heavy dependency)

    if not hasattr(o3d.utility, "set_max_threads"):  # pragma: no cover - older Open3D
        log.warning("this Open3D (%s) cannot limit its threads", o3d.__version__)
        yield
        return
    before = int(o3d.utility.get_max_threads())
    o3d.utility.set_max_threads(int(n))
    try:
        yield
    finally:
        o3d.utility.set_max_threads(before)


def _limit_open3d_threads(o3d: Any) -> None:
    """Apply ``OHS_O3D_THREADS`` (a whole number; unset or empty: leave Open3D alone; 0: Open3D's
    own choice) as Open3D's process-wide thread limit.

    Why: on several threads Open3D's ``VoxelBlockGrid.ray_cast`` (0.20, CPU) gave slightly
    different answers for the same grid and pose (a few of some 25,000 surface pixels came and
    went, points moved by up to 2 mm), and its hash map hands the blocks out in a different order.
    So two runs of the same recording on the Open3D model differed a little: poses by up to 0.008
    in a matrix entry, the mesh by a few vertices. With ``OHS_O3D_THREADS=1`` they are the same
    bit for bit, at about half the speed (ray cast 43 -> 106 ms, integration 9 -> 55 ms a frame
    at 640 x 400). It is a switch for before/after comparisons, not the default
    (``tools/snapshot.py`` does the same on the CPU path with :func:`open3d_threads`, for the
    time it processes only). The limit stays for the life of the process. The GPU model does not
    use these calls and is repeatable as it is.

    Since 2026-11-19 the pixels that came and went have a known cause, and it is gone: the ray
    cast ran out of room for its fragments and left blocks out, which ones by the order of its
    threads (:meth:`MarkerlessTracker._reserve_fragments`). Runs on several threads have given
    the same poses and the same mesh vertices since (in another order in the file), so the
    switch is kept as a second safeguard only."""
    v = os.environ.get(O3D_THREADS_ENV, "").strip()
    if not v:
        return
    try:
        n = int(v)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"{O3D_THREADS_ENV} must be a whole number of threads (0 = Open3D's own choice), got {v!r}")
    if not hasattr(o3d.utility, "set_max_threads"):  # pragma: no cover - older Open3D
        log.warning("%s is set, but this Open3D (%s) cannot limit its threads", O3D_THREADS_ENV, o3d.__version__)
        return
    o3d.utility.set_max_threads(n)
SLIDE_SV = 0.8  # the weak subspace holds a translation this close to a pure one: "slide"
TURN_SV = 0.5  # ... a rotation (about any axis, e.g. through the scene) at least this strongly: "turn"

_FRAGMENT_CELLS = 16  # Open3D's range map is filled from fragments of 16 x 16 of its cells
# the velocity guard's bound (m/s^2; module docstring, "The velocity guard"): the simulator's hand moves the
# scanner with at most 0.48 m/s^2 (frame to frame, over the recordings of MAINTENANCE_PLAN F14), times 4
VELOCITY_MAX_ACCEL = 2.0
RAYCAST_WEIGHT_THRESHOLD = 3.0  # the Open3D model's ray-cast weight threshold where FusionParams leaves it None
# ... and the first velocity after the start or a lost frame (mm/s): the simulator's hand moves at most 119 mm/s
# (4 mm a frame at 30 fps), times 2.5
VELOCITY_MAX_SPEED = 300.0
# FusionParams.relock_velocity_starts (module docstring, "A relocalisation it can stand behind"): a start the carried
# velocity moves less than this (mm) from the "rest" start is not tried (it would register as that one does) ...
RELOCK_MIN_OFFSET_MM = 5.0
# ... and two results are "different poses" when their translations lie more than relock_agree_mm apart or their
# rotations more than this (deg; the gyro holds the rotation of a relocalisation to a fraction of a degree)
RELOCK_AGREE_DEG = 3.0
# FusionParams.relock_search_every (module docstring, "A search after a long loss"): the free-space bar of a searched
# re-lock when relock_empty_max is not set (the live scan's bar, LIVE_RELOCK) ...
RELOCK_SEARCH_EMPTY_MAX = 0.03
# ... the search's reach: 20 mm and this speed (mm/s) times the time lost, at most the jump gate (max_jump_mm x widen)
RELOCK_SEARCH_SPEED = 150.0
# ... the two rounds that score the offsets of the start: (grid spacing, cell, offsets kept); a frame point scores
# when its cell or a neighbouring one holds model surface (so the cell is about the reach of a score)
RELOCK_SEARCH_ROUNDS = ((24.0, 12.0, 8), (6.0, 4.0, 1))
RELOCK_SEARCH_POINTS = 400  # frame points scored (the coarsest ICP level, evenly thinned)
RELOCK_SEARCH_TRIES = 6  # distinct starts (more than relock_agree_mm apart) registered with ICP, best scores first
RELOCK_SEARCH_SEED_APART_MM = 36.0  # the first round's seeds: peaks of the score this far apart over the whole reach
RELOCK_SEARCH_SEED_FLOOR = 0.5  # ... each scoring at least this share of the best offset's score
RELOCK_SEARCH_CONFIRM = 3  # a place is taken after this many frames in a row found it with no rival (search, re-checks)
# a re-check's registration within this of where the candidate was carried (by the gyro's turn and its own last step):
# the same place. What is left to move is the change of the hand's motion over one frame: at the search's speed bound
# (RELOCK_SEARCH_SPEED, 150 mm/s) a hand moves 10 mm per frame at 15 frames a second (Make mesh's slowest, every 2nd
# frame of 30), so stopping dead or starting from rest is 10 mm; twice that, and under half the 50 mm pitch guarded
RELOCK_SEARCH_SAME_MM = 20.0
RELOCK_SEARCH_FIT_SHARE = 0.5  # a place fits at least this share of the median fitness of the last tracked frames ...
RELOCK_SEARCH_FIT_FRAMES = 30  # ... (this many)
# a clear place this near the best one's fitness is a rival (two places fit alike): wider than relock_unsure_fitness,
# since on a repeating shape the true place may reach past what the model has seen and fit less well than a copy that
# lies in seen space (a row of boxes, 80 mm pitch: the true place 0.66, a copy two pitches off 0.80)
RELOCK_SEARCH_RIVAL_FITNESS = 0.15
RELOCK_SEARCH_MEMORY = 20  # places of this loss remembered (as world moves from the place they were found beside)
# registrations run only when the best scored offset reaches this (_search_seeds): true places scored 0.89 to 0.93
# (640x400 and 1280x800), views that come back turned 70 to 90 deg 0.59 to 0.76 (review, third pass), frames that saw
# none of the model (a wall turned 45 deg to the part) 0.31 to 0.33; 0.14 under the lowest turned view, 0.12 over the
# highest empty frame
RELOCK_SEARCH_SCORE_MIN = 0.45
RELOCK_SEARCH_QUIET_AFTER_S = 5.0  # once a loss is this long, a search whose best score fell short ...
RELOCK_SEARCH_QUIET_S = 1.0  # ... is followed by the next one only this many seconds later (not relock_search_every)
RELOCK_SEARCH_RIVALS = 6  # at most this many other places the search registered are registered again by the re-checks
# what the gyro's rotation can have drifted over a loss (the search's turned starts; _search_turn_deg): three sigmas of
# the tracker's own drift model, a residual bias, a scale error of the angle turned while lost, within these bounds
RELOCK_TURN_BIAS_DPS = 0.05  # deg/s: a MEMS gyro's bias left after the at-rest calibration (temperature drift)
RELOCK_TURN_SCALE = 0.01  # of the angle turned while lost: a MEMS gyro's scale error (1 %)
RELOCK_TURN_MIN_DEG = 4.0  # the smallest turn tried: ICP's own reach in rotation under the gyro's prior is far less
RELOCK_TURN_MAX_DEG = 10.0  # the largest: beyond it a turned copy is out of what this local search covers
RELOCK_SEARCH_VIEWS = 6  # model surface for the scores: the ray casts at up to this many of the last good poses ...
RELOCK_SEARCH_VIEW_APART_MM = 30.0  # ... at least this far apart (the last good pose first)
# MarkerlessTracker._empty_frac (module docstring, "How empty_frac is measured"): a point within this (mm, camera z) of
# the model's surface agrees with it; nearer is "front", looked up in the model ...
EMPTY_TOL_MM = 2.0
# ... where a voxel observed with at least this TSDF (truncated SDF / truncation) is space the model saw empty
EMPTY_TSDF = 0.99
#: the live scan's relocalisation (ohs.app.live, PipelineProcessor.params(); module docstring, "A relocalisation it
#: can stand behind"): FusionParams fields, chosen from the owner's scan 10. 0.03, judged after a loss of any length
#: (2026-12-19): 1,146 simulated losses of 0.5 to 8 s over the whole scan on the GPU model, truth from Make mesh's
#: path: right re-locks' share at most 0.026 (0.036 with the model drifting 2 mm / 0.2 deg), after 4 s or more lost at
#: most 0.010; wrong ones' median 0.07 to 0.10. 0.03 refuses 38 of 53 wrong and 0 of 246 right (drifting: 24 of 33,
#: 1 of 171); the 0.12 and 4 s / 50 frames of 2026-12-15 (REPORT X4q) refused none of them. One scan, levels fitted on it
LIVE_RELOCK: dict[str, Any] = {
    "relock_velocity_starts": (1.0,),
    "relock_velocity_tau_s": 0.35,
    "relock_empty_max": 0.03,
    # no limit on the loss: the 4 s (50 frames) of 2026-12-15 came from right re-locks after 5 to 7 s judged against
    # Make mesh's path where that path itself is about 95 mm off (pictures 60197 to 60900): not safe
    "relock_rule_max_lost_s": None,
    "relock_rule_max_lost": None,
}
#: the live scan's weak-view gate (module docstring, "A view too weak to hold the position"), on the GPU tracking model
#: only: 6 mm: good steps in views under 0.02 moved at most 1.6-4.4 mm from the prediction on the GPU live replays of
#: scan 10, its bad steps at least 8.9 mm; on the Open3D model a third of the steps are that weak and the gate locked
#: the scan out (REPORT X4q piece 2)
LIVE_WEAK_VIEW: dict[str, Any] = {
    "weak_strength": 0.02,
    "weak_jump_mm": 6.0,
    "weak_models": ("gpu",),
}
# FusionParams.model_normals = "vertex_map": no normal across a step in the vertex map's depth larger than this (mm);
# a 0.5 mm plate's edge is no such step (its normals there follow the fused ramp)
VERTEX_MAP_STEP_MM = 4.0
YOUNG_RETRY_FRAMES = 20  # a patchy start (module docstring): the model's frames up to which a lost frame is tried again
YOUNG_RETRY_WEIGHT = 1.0  # ... against all surface fused this often
YOUNG_RETRY_INLIERS = 150  # ... with at least this many inliers (FusionParams.min_inliers is 300)
YOUNG_RETRY_RMSE_MM = 1.0  # ... within this rms (FusionParams.max_rmse_mm is 2.5)
YOUNG_RETRY_JUMP_MM = 10.0  # ... and this far from the prediction, widened as max_jump_mm (40) is after lost frames
BORDER_PROBES = 8  # FusionParams.raycast_border_mm: probes on the circle, as the GPU model's rule (iv)

# trilinear cell corners in the order of Open3D's ray-cast "index"/"interp_ratio" outputs
_CORNERS = np.array([[j & 1, (j >> 1) & 1, (j >> 2) & 1] for j in range(8)], dtype=np.float64)


@dataclass
class FusionParams:
    """Settings for :class:`MarkerlessTracker` (all lengths in mm).

    Defaults target final quality (1 mm voxels); for live feedback at half resolution use
    ``voxel_mm=2.0``. ``block_count=None`` sizes the initial hash map for the surfaces inside a
    ~0.5 m cube; Open3D grows it automatically (doubling) when needed.
    """

    voxel_mm: float = 1.0
    trunc_mult: float = 4.0  # truncation distance = trunc_mult * voxel_mm
    depth_min_mm: float = 120.0
    depth_max_mm: float = 500.0
    device: str = "auto"  # Open3D device: "auto" | "cpu" | "cuda" | "CUDA:1" ...
    block_resolution: int = 16
    block_count: int | None = None
    # model backend (module docstring): "auto" = the GPU volume when ohs.compute finds a GPU
    model_backend: str = "auto"  # "auto" | "open3d" | "gpu"
    gpu_volume_voxels: int = 384  # edge of the GPU volume (voxels, multiple of 16): 768 mm at 2 mm
    gpu_border_mm: float = 8.0  # GPU ray cast: hits at least this far inside the observed surface
    gpu_weight_threshold: float = 8.0  # GPU ray cast: weight threshold (capped by the frame count)
    # the GPU model's truncation in voxels; None: trunc_mult. A TSDF writes "inside" as far as the truncation behind
    # every surface it sees, so edges and walls thinner than that swell once they are seen from the other side.
    # The pipeline's tracking model asks for 2 (ohs.app.pipeline.TRACK_GPU_TRUNC_MULT); the Open3D model keeps
    # trunc_mult: on stereo depth it tracks worse with a shorter band (MarkerlessTracker.trunc_mm says which holds).
    gpu_trunc_mult: float | None = None
    # the GPU model's band behind the surface (ohs.track.volume_gpu, "The band behind the surface"): a voxel that
    # was integrated gpu_back_after times takes nothing more from deeper than gpu_back_voxels voxels behind a surface,
    # at right angles to it. None: off. The pipeline's tracking model asks for 1 voxel
    # (ohs.app.pipeline.TRACK_GPU_BACK_VOXELS); the Open3D model has no such rule (MarkerlessTracker.back_mm).
    gpu_back_voxels: float | None = None
    gpu_back_after: int = 4
    # model ray casting
    raycast_scale: float = 0.5  # model maps rendered at this fraction of the input resolution
    # Open3D model: a hit's voxel must have been fused this often (capped by the number of integrated frames).
    # None: RAYCAST_WEIGHT_THRESHOLD (3) here; ohs.app.pipeline fills in 8 on the CPU path at full resolution
    # (MAINTENANCE_PLAN F14, the owner's decision D7 of 2026-11-20). The GPU model uses gpu_weight_threshold.
    raycast_weight_threshold: float | None = None
    model_normal_window: int = 5  # box-average model normals over k x k ray-cast pixels (1 = off)
    # The Open3D model's pull along a table (module docstring, "The pull along a table"; ENGINE_PLAN X0a). Open3D
    # model only, the GPU model ignores all three; None: off (ohs.app.pipeline, "The CPU path's defaults", says
    # where one is filled in).
    # The model's normals: "gradient" (the TSDF's gradients, as before; also None) or "vertex_map" (from the
    # refined vertex map's central differences); box-averaged over model_normal_window either way.
    model_normals: str | None = None
    # ... the box average of the vertex map's normals (k x k pixels, 1 = none); None: model_normal_window
    vertex_map_window: int | None = None
    # The GPU model's border rule (ohs.track.volume_gpu, rule (iv)) on Open3D's ray cast: a hit is kept only when
    # 8 probes on a circle of this radius (mm) around it, in its tangent plane, lie in observed voxels. None, 0: off.
    raycast_border_mm: float | None = None
    # A sparse first model (module docstring, "A sparse first model"; ENGINE_PLAN X4g): when the ray cast with a border
    # rule (the GPU model's gpu_border_mm, or raycast_border_mm on the Open3D model) shows fewer than min_model_px (a
    # frame that would be lost), it is cast once more with this border (mm; one tracking voxel) and that cast is used
    # if it reaches min_model_px and shows more; a frame whose registration against the full border fails few_inliers /
    # low_fitness is registered again against it (below). Only a larger border is retried. None, 0: off.
    sparse_border_mm: float | None = 2.0
    # ... that second registration without the fragment test only while the model holds at most this many frames
    # (fused and held out). None: always.
    sparse_young_frames: int | None = 20
    # ... and at any age after few_inliers / low_fitness when the model is fragmented: the full border keeps fewer
    # than this fraction of the small border's pixels. Measured on the CPU emulation: a dense synthetic model 0.91 to
    # 0.95 (0.68 with only a sliver of it in view), strip models 0.002 to 0.53. None: never.
    sparse_fragmented_ratio: float | None = 0.6
    # the memory: once a frame of a fragmented model (its ratio under sparse_fragmented_ratio) was accepted on the
    # small border, the next frames cast it first, and every this many frames the full border too: the frame is
    # registered against it first, and the memory ends when that passes or the model is no longer fragmented. 0: no
    # memory.
    sparse_recheck_frames: int = 10
    # With the velocity guard (velocity_max_accel): the first velocity after the start or a lost frame is bounded
    # from rest (velocity_max_accel times the frame time) instead of by VELOCITY_MAX_SPEED. None, False: off.
    velocity_from_rest: bool | None = None
    extract_weight_threshold: float = 3.0
    # ICP
    icp_strides: tuple[int, ...] = (16, 8, 4)  # source subsampling per level (coarse -> fine), px
    # no level samples closer than this many pixels of a 1280 px wide image (scaled with the width): at full
    # resolution the finest level takes every 8th pixel, not every 4th. Neighbouring points share the
    # camera-fixed dot error, so the denser sampling was 3-4 times slower and no more accurate (VALIDATION.md,
    # "GPU tuning"); at 640 px and below the strides stay as they are.
    icp_min_spacing: float = 8.0
    icp_iterations: tuple[int, ...] = (8, 6, 4)
    icp_max_dist_mm: tuple[float, ...] = (15.0, 8.0, 4.0)
    huber_mm: float = 1.5  # Huber threshold at the finest level
    huber_level_frac: float = 0.3  # coarser levels: max(huber_mm, frac * correspondence distance)
    normal_cos: float = 0.6  # reject associations whose normals differ by more than ~53 deg
    icp_sigma_mm: float = 1.0  # nominal point-to-plane residual sigma (weights priors vs data)
    gyro_sigma_deg: float = 0.1  # sigma of the gyro rotation prior per frame
    rot_sigma_deg: float = 5.0  # weak rotation prior without gyro
    trans_sigma_mm: float = 20.0  # weak translation prior
    constant_velocity: bool = True
    # Open3D model only (the GPU model ignores it): the most the scanner's velocity may change between two
    # frames, as an acceleration (m/s^2), when it is carried into the next prediction (module docstring, "The
    # velocity guard"). None or 0: no limit here; ohs.app.pipeline fills in VELOCITY_MAX_ACCEL (2) on the CPU
    # path since 2026-11-20 (MAINTENANCE_PLAN F14, D7), and 0 turns it off there
    velocity_max_accel: float | None = None
    # ENGINE_PLAN X4 (b): the velocity guard on the GPU model too (module docstring, "The velocity guard"), with
    # velocity_max_accel, or VELOCITY_MAX_ACCEL where that is None (the GPU path leaves it None). Off: the GPU model
    # carries every step as it is, as before.
    gpu_velocity_guard: bool = False
    # ENGINE_PLAN X4b (c), both models (module docstring, "A weakly held step"): a frame that holds its weakest
    # translation less than weak_step_strength (info["trans_strength"]) and moved along it more than weak_step_mm
    # (mm a frame) further than the step carried before does not carry that jump into the next prediction, along
    # that direction only; its own pose is what ICP found. weak_step_mode: "hold" keeps the last carried step's
    # component along it, "undo" also leaves the frame's own jump out of the next prediction there. None: off.
    weak_step_strength: float | None = None
    weak_step_mm: float = 0.0
    weak_step_mode: str = "hold"
    # ENGINE_PLAN X4c, both models (module docstring, "A frame that slides into another fit"): a frame whose step
    # along its weakest translation (info["trans_axis"]) leaves the prediction by more than slip_check_mm is
    # registered again from slip_starts ("rest": the last pose turned by the gyro, no carried step; "fine": the
    # prediction without the coarsest ICP level), and the result the model agrees with best (the truncated
    # point-to-plane cost of the frame at each result, the frame's points without a model point counted at the cap)
    # is kept when it beats the first one by more than slip_margin (mm^2). None: off.
    slip_check_mm: float | None = None
    slip_starts: tuple[str, ...] = ("rest", "fine")
    slip_margin: float = 0.05
    # ENGINE_PLAN X4c, both models (module docstring, "The newest frame held out of the model"): a tracked frame is
    # fused into the tracking model only once the next fuse_lag frames have been registered (against the model
    # without it); its pose is what ICP found, and nothing else changes. With fuse_lag_detail_only only while the
    # tracker is in detail mode (a smooth part is tracked as before). 0: off.
    fuse_lag: int = 0
    fuse_lag_detail_only: bool = True
    # sanity gates
    min_points: int = 300  # valid source points at the finest ICP level, counted at stride 4 (scaled by the stride)
    min_model_px: int = 300  # valid model pixels in the ray cast
    min_inliers: int = 300
    min_fitness: float = 0.25
    max_rmse_mm: float = 2.5
    max_jump_mm: float = 40.0
    max_jump_deg: float = 20.0
    # diagnostics: info["degenerate"] when the weakest ICP direction (rotations scaled to mm at the
    # scene distance) has less than this fraction of the strongest one's information (heuristic:
    # sphere-on-plane ~1e-5, the same scene plus a small box ~2.5e-4, the car panel 1e-4 to 6e-4).
    # The directions below it are info["weak"] (module docstring, "Weak directions").
    degenerate_eig_ratio: float = 5e-5
    # relocalisation after failures
    max_widen: float = 4.0
    # A young model that stays lost starts again (module docstring, "A sparse first model"; ENGINE_PLAN X4g): a model
    # of at most reseed_max_frames fused frames, after reseed_after_lost lost frames with usable depth (no_depth and
    # bad_depth frames do not count), is reset and seeded with the current frame. None or 0 in either: off. OFF by
    # default (reseed_after_lost None; 15 was measured) until ohs.app.pipeline and ohs.server.session handle a
    # re-seed: the frames fused before it would stay in the final model, spool, laser cloud and preview.
    reseed_max_frames: int | None = 3
    reseed_after_lost: int | None = None
    # A relocalisation it can stand behind (module docstring; ENGINE_PLAN X4q). All off by default (the tracker as
    # before); the live scan switches them on (LIVE_RELOCK). A frame registered after lost frames whose share of points
    # in space the model holds as empty (info["empty_frac"]) is above relock_empty_max is refused
    # ("relock_contradicts"; "relock_unjudged" when the share cannot be taken). None: off; while set, empty_frac is
    # measured (and reported) on every registered frame.
    relock_empty_max: float | None = None
    # ... judged only while the loss is short: past relock_rule_max_lost_s seconds since the last good frame (when the
    # frame and that one have times; else past relock_rule_max_lost lost frames) the rule stands aside, the re-lock is
    # taken from the one start as without it, its share still reported, info["relock_rule"] "not judged: lost ..."
    # (module docstring, "A relocalisation it can stand behind"). None: no limit.
    relock_rule_max_lost_s: float | None = None
    relock_rule_max_lost: int | None = None
    # ... it is registered from the last good pose turned by the gyro ("rest", as before) and from that pose moved by
    # each of these fractions of the last good velocity carried through the time lost (decayed with
    # relock_velocity_tau_s, at most VELOCITY_MAX_SPEED); of the results that pass, those within relock_equal_empty of
    # the lowest empty_frac are equals and the highest fitness among them is kept; another equal more than
    # relock_agree_mm away with a fitness within relock_unsure_fitness of it makes the frame "relock_unsure".
    # (): one start, as before.
    relock_velocity_starts: tuple[float, ...] = ()
    relock_velocity_tau_s: float = 0.35
    relock_agree_mm: float = 10.0
    relock_equal_empty: float = 0.02
    relock_unsure_fitness: float = 0.05
    # A search for the place after a long loss (module docstring, "A search after a long loss"; 2026-12-22): once this
    # many frames are lost, and then at most once in this many lost frames, the space the jump gate allows is searched
    # and the starts found are registered, judged by the same gates, the free-space test (relock_empty_max, else
    # RELOCK_SEARCH_EMPTY_MAX) and the "two places fit alike" refusal, also against turned starts; a place is taken
    # only after RELOCK_SEARCH_CONFIRM frames in a row found it with no rival. From this many lost frames on a re-lock
    # from the frame's own start is never taken by itself. None: off (the tracker as before; the live scan); Make mesh
    # switches it on (ohs.app.pipeline, PipelineParams.relock_search).
    relock_search_every: int | None = None
    # A view too weak to hold the position (module docstring; ENGINE_PLAN X4q, piece 2): a registered frame, tracked or
    # re-locked, whose translation strength (info["trans_strength"]) is under weak_strength and whose move from the
    # prediction within the translations it holds that weakly (eigenvalue under weak_strength of the largest) exceeds
    # weak_jump_mm is refused ("weak_view"; info["weak_jump_mm"]). None: off (the tracker as before); the live scan
    # switches it on (LIVE_WEAK_VIEW). It is in force only on the tracking models named in weak_models (the GPU model:
    # on the Open3D model a third of scan 10's steps were that weak and the gate locked the scan out; when the model
    # is or becomes Open3D the gate is off, one log line says so, and info["weak_gate"] says which on every frame).
    weak_strength: float | None = None
    weak_jump_mm: float = 6.0
    weak_models: tuple[str, ...] = ("gpu",)

    def __post_init__(self) -> None:
        n = len(self.icp_strides)
        if len(self.icp_iterations) != n or len(self.icp_max_dist_mm) != n:
            raise ValueError("icp_strides, icp_iterations and icp_max_dist_mm must have equal length")
        if self.voxel_mm <= 0 or self.trunc_mult <= 0:
            raise ValueError("voxel_mm and trunc_mult must be positive")
        if self.gpu_trunc_mult is not None and not self.gpu_trunc_mult >= 1:
            raise ValueError(f"gpu_trunc_mult must be at least 1 (voxel), got {self.gpu_trunc_mult!r}")
        if (self.gpu_back_voxels is not None and not self.gpu_back_voxels > 0) or int(self.gpu_back_after) < 0:
            raise ValueError("gpu_back_voxels must be > 0 (or None) and gpu_back_after >= 0, got "
                             f"{self.gpu_back_voxels!r}, {self.gpu_back_after!r}")
        if str(self.model_backend).strip().lower() not in MODEL_BACKENDS:
            raise ValueError(f"model_backend must be one of {MODEL_BACKENDS}, got {self.model_backend!r}")
        if int(self.gpu_volume_voxels) < 64 or int(self.gpu_volume_voxels) % 16:
            raise ValueError(f"gpu_volume_voxels must be a multiple of 16, >= 64, got {self.gpu_volume_voxels!r}")
        if self.gpu_border_mm < 0 or self.gpu_weight_threshold < 0:
            raise ValueError("gpu_border_mm and gpu_weight_threshold must be >= 0")
        if self.model_normals not in MODEL_NORMALS:
            raise ValueError(f"model_normals must be one of {MODEL_NORMALS}, got {self.model_normals!r}")
        if self.vertex_map_window is not None and int(self.vertex_map_window) < 1:
            raise ValueError(f"vertex_map_window must be at least 1 (or None), got {self.vertex_map_window!r}")
        if self.raycast_border_mm is not None and not self.raycast_border_mm >= 0:
            raise ValueError(f"raycast_border_mm must be >= 0 (or None), got {self.raycast_border_mm!r}")
        if self.sparse_border_mm is not None and not self.sparse_border_mm >= 0:
            raise ValueError(f"sparse_border_mm must be >= 0 (or None), got {self.sparse_border_mm!r}")
        if self.sparse_fragmented_ratio is not None and not 0 <= self.sparse_fragmented_ratio <= 1:
            raise ValueError(f"sparse_fragmented_ratio must be in [0, 1] (or None), got {self.sparse_fragmented_ratio!r}")
        for name in ("reseed_max_frames", "reseed_after_lost", "sparse_young_frames", "sparse_recheck_frames"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or int(v) != v or int(v) < 0):
                raise ValueError(f"{name} must be a whole number >= 0 (or None), got {v!r}")
        if self.weak_step_mode not in WEAK_STEP_MODES:
            raise ValueError(f"weak_step_mode must be one of {WEAK_STEP_MODES}, got {self.weak_step_mode!r}")
        if (self.weak_step_strength is not None and not self.weak_step_strength >= 0) or not self.weak_step_mm >= 0:
            raise ValueError("weak_step_strength (or None) and weak_step_mm must be >= 0, got "
                             f"{self.weak_step_strength!r}, {self.weak_step_mm!r}")
        if (self.slip_check_mm is not None and not self.slip_check_mm > 0) or not self.slip_margin >= 0:
            raise ValueError("slip_check_mm must be > 0 (or None) and slip_margin >= 0, got "
                             f"{self.slip_check_mm!r}, {self.slip_margin!r}")
        if isinstance(self.slip_starts, str):
            self.slip_starts = (self.slip_starts,)
        self.slip_starts = tuple(self.slip_starts)
        if not self.slip_starts or any(s not in SLIP_STARTS for s in self.slip_starts):
            raise ValueError(f"slip_starts must name one or more of {SLIP_STARTS}, got {self.slip_starts!r}")
        if isinstance(self.fuse_lag, bool) or int(self.fuse_lag) != self.fuse_lag or int(self.fuse_lag) < 0:
            raise ValueError(f"fuse_lag must be a whole number of frames >= 0, got {self.fuse_lag!r}")
        if isinstance(self.relock_velocity_starts, (int, float)):
            self.relock_velocity_starts = (self.relock_velocity_starts,)
        self.relock_velocity_starts = tuple(float(f) for f in self.relock_velocity_starts)
        if any(not f > 0 for f in self.relock_velocity_starts):
            raise ValueError(f"relock_velocity_starts must be fractions > 0, got {self.relock_velocity_starts!r}")
        if (not self.relock_velocity_tau_s >= 0 or not self.relock_agree_mm > 0 or not self.relock_equal_empty >= 0
                or not self.relock_unsure_fitness >= 0):
            raise ValueError("relock_velocity_tau_s, relock_equal_empty and relock_unsure_fitness must be >= 0 and "
                             f"relock_agree_mm > 0, got {self.relock_velocity_tau_s!r}, {self.relock_equal_empty!r}, "
                             f"{self.relock_unsure_fitness!r}, {self.relock_agree_mm!r}")
        if self.relock_empty_max is not None and not 0 <= self.relock_empty_max < 1:
            raise ValueError(f"relock_empty_max must be in [0, 1) (or None), got {self.relock_empty_max!r}")
        if self.relock_rule_max_lost_s is not None and not self.relock_rule_max_lost_s >= 0:
            raise ValueError(f"relock_rule_max_lost_s must be >= 0 (or None), got {self.relock_rule_max_lost_s!r}")
        v = self.relock_rule_max_lost
        if v is not None and (isinstance(v, bool) or int(v) != v or int(v) < 0):
            raise ValueError(f"relock_rule_max_lost must be a whole number >= 0 (or None), got {v!r}")
        v = self.relock_search_every
        if v is not None and (isinstance(v, bool) or int(v) != v or int(v) < 1):
            raise ValueError(f"relock_search_every must be a whole number >= 1 (or None), got {v!r}")
        if (self.weak_strength is not None and not 0 < self.weak_strength <= 1) or not self.weak_jump_mm > 0:
            raise ValueError("weak_strength must be in (0, 1] (or None) and weak_jump_mm > 0, got "
                             f"{self.weak_strength!r}, {self.weak_jump_mm!r}")
        if isinstance(self.weak_models, str):
            self.weak_models = (self.weak_models,)
        self.weak_models = tuple(str(m).strip().lower() for m in self.weak_models)
        if any(m not in ("open3d", "gpu") for m in self.weak_models):
            raise ValueError(f"weak_models must name tracking models ('gpu', 'open3d'), got {self.weak_models!r}")

    @property
    def trunc_mm(self) -> float:
        return self.voxel_mm * self.trunc_mult

    def initial_block_count(self) -> int:
        """Blocks for ~6 cube faces worth of surface in a 0.5 m cube (one block layer)."""
        if self.block_count is not None:
            return int(self.block_count)
        block_mm = self.voxel_mm * self.block_resolution
        return int(max(1000, 6.0 * (500.0 / block_mm) ** 2))


@dataclass
class _ModelView:
    """Refined ray cast of the model at pose ``T_wc`` (maps in that camera's frame).

    Either the whole maps are given (``dense``, the Open3D ray cast), or the GPU's ``maps`` with
    the pixel ``rays``. ICP looks up a few percent of the pixels, so the GPU view makes vertices
    and normals only where :meth:`at` asks for them, with the same arithmetic per pixel as the
    whole maps (:attr:`V`, :attr:`N`). ``maps`` is the volume's staging buffer: a GPU view is
    good until the next ray cast of its volume.
    """

    T_wc: np.ndarray
    valid: np.ndarray  # (h*w,) bool
    K: np.ndarray  # intrinsics of the maps
    size: tuple[int, int]  # (w, h)
    dense: tuple[np.ndarray, np.ndarray] | None = None  # (h*w, 3) float64 vertices and unit normals
    rays: np.ndarray | None = None  # (h*w, 3) float64 pixel rays per unit depth
    maps: np.ndarray | None = None  # (h*w, 4) float32: depth along z (0 = no hit), unit normal
    # FusionParams.sparse_border_mm: the border rule's radius used (mm), and whether the second cast with the small
    # border was used (True), tried and not used (False) or not tried (None)
    border_mm: float | None = None
    sparse: bool | None = None
    # when both casts were made: the model pixels with the full border and with the small one
    n_full: int | None = None
    n_small: int | None = None

    @property
    def n_valid(self) -> int:
        return int(np.count_nonzero(self.valid))

    @property
    def V(self) -> np.ndarray:
        """(h*w, 3) float64 vertices (zero where there is no hit)."""
        if self.dense is not None:
            return self.dense[0]
        return self.rays * self.maps[:, :1].astype(np.float64)

    @property
    def N(self) -> np.ndarray:
        """(h*w, 3) float64 unit normals, towards the camera."""
        if self.dense is not None:
            return self.dense[1]
        return self.maps[:, 1:4].astype(np.float64)

    def at(self, pix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vertices and normals at the flat pixel indices ``pix``: ``(V[pix], N[pix])``."""
        if self.dense is not None:
            return self.dense[0][pix], self.dense[1][pix]
        m = self.maps[pix]
        return self.rays[pix] * m[:, :1].astype(np.float64), m[:, 1:4].astype(np.float64)


@dataclass
class _IcpOutput:
    T_delta: np.ndarray  # pose of the current camera in the model-view camera frame
    fitness: float = 0.0
    rmse: float = float("inf")
    n_inliers: int = 0
    n_points: int = 0
    iterations: int = 0
    min_eig_ratio: float = 0.0
    weak: list = field(default_factory=list)  # [{"kind": "slide" | "turn", "axis": [x, y, z]}]
    trans_strength: float = 0.0  # _translation_strength of the final correspondences
    trans_axis: np.ndarray | None = None  # ... and that weakest translation's direction (unit, model-view camera frame)
    # every translation eigen-direction (columns, weakest first, model-view camera frame) and its eigenvalue over the
    # whole problem's largest (trans_ratios[0] == trans_strength): FusionParams.weak_strength
    trans_ratios: np.ndarray | None = None
    trans_vecs: np.ndarray | None = None
    ok_numeric: bool = True


def _resolve_device(spec: str) -> Any:
    """``open3d.core.Device`` for "auto" (CUDA if available, else CPU), "cpu", "cuda" or "CUDA:1"."""
    import open3d.core as o3c  # noqa: PLC0415

    s = (spec or "auto").strip()
    if s.lower() == "auto":
        return o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")
    if s.lower() in ("cpu", "cuda"):
        s = s.upper() + ":0"
    return o3c.Device(s)


def _scale_K(K: np.ndarray, s: float) -> np.ndarray:
    """Intrinsics for an image resized by ``s`` (pixel-centre convention, as in StereoCalibration.scaled)."""
    K2 = np.asarray(K, dtype=np.float64).copy()
    K2[0, 0] *= s
    K2[1, 1] *= s
    K2[0, 1] *= s
    K2[0, 2] = (K2[0, 2] + 0.5) * s - 0.5
    K2[1, 2] = (K2[1, 2] + 0.5) * s - 0.5
    return K2


def _pixel_rays(K: np.ndarray, w: int, h: int) -> np.ndarray:
    """(h*w, 3) rays with z = 1 through the pixel centres of a ``w x h`` image."""
    vs, us = np.mgrid[0:h, 0:w]
    y = (vs.ravel() - K[1, 2]) / K[1, 1]
    x = (us.ravel() - K[0, 2] - K[0, 1] * y) / K[0, 0]
    return np.stack([x, y, np.ones_like(x)], axis=1)


def _nat() -> Any:
    """The compiled module's tracker functions (``software/native``, bit for bit the Python code beside each call), or
    None without them (module missing, ``OHS_NATIVE=0``): the Python code then runs as before."""
    from ohs.vision.laser import native  # noqa: PLC0415

    nat = native()
    return nat if nat is not None and hasattr(nat, "icp_rows") else None


def _native_view(view: "_ModelView", w: int, h: int) -> tuple | None:
    """What ``native.associate`` needs of a model view (``rays``, ``maps``, ``dense_n``), or None where the arrays are
    not the plain contiguous float32 / float64 / bool ones it is written for (the Python code then looks up)."""
    n = h * w
    if view.valid.dtype != np.bool_ or view.valid.shape != (n,) or not view.valid.flags.c_contiguous:
        return None

    def plain(a: Any, cols: int, dt: Any) -> bool:
        return (isinstance(a, np.ndarray) and a.dtype == dt and a.shape == (n, cols) and a.flags.c_contiguous)

    if view.dense is not None:
        v, nn = view.dense
        return (v, None, nn) if plain(v, 3, np.float64) and plain(nn, 3, np.float64) else None
    if plain(view.rays, 3, np.float64) and plain(view.maps, 4, np.float32):
        return view.rays, view.maps, None
    return None


def _scene_scale(Q: np.ndarray) -> np.ndarray:
    """``[L, L, L, 1, 1, 1]`` with ``L`` the median point distance: a rotation then counts as the
    millimetres it moves the scene, so all six ICP directions are comparable."""
    L = float(np.median(np.linalg.norm(Q, axis=1))) if len(Q) else 1.0
    return np.array([L, L, L, 1.0, 1.0, 1.0])


def _scaled_information(J: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``Js^T Js`` of the point-to-plane rows ``J`` with rotations scaled to mm at the scene distance."""
    Js = J / _scene_scale(Q)
    return Js.T @ Js


def _translation_strength(J: np.ndarray, Q: np.ndarray, H: np.ndarray | None = None,
                          top: float | None = None) -> float:
    """How well a point-to-plane problem holds its weakest translation while the rotation is held
    (the gyro holds it): the smallest eigenvalue of the translation block, over the largest of the
    whole problem (rotations scaled to mm at the scene distance, as in :func:`_weak_directions`).
    ``H`` and ``top`` (its largest eigenvalue) may be passed when already computed."""
    if H is None:
        H = _scaled_information(J, Q)
    if top is None:
        top = float(np.linalg.eigvalsh(H)[-1])
    return float(max(float(np.linalg.eigvalsh(H[3:, 3:])[0]), 0.0) / max(top, 1e-30))


def _weak_directions(J: np.ndarray, Q: np.ndarray, ratio: float,
                     H: np.ndarray | None = None) -> tuple[float, list[dict]]:
    """Weak motions of a point-to-plane problem: ``(weakest / strongest eigenvalue, [{"kind", "axis"}])``.

    ``J`` (n,6) has rows ``[q x n, n]`` and ``Q`` (n,3) the points (camera frame, mm). The eigen-
    directions below ``ratio`` of the strongest span the weak subspace. It holds a ``"slide"`` when a
    translation lies (almost) in it, and a ``"turn"`` when a rotation does, about any axis: a
    sphere's, or a flat panel's normal. ``axis`` is that translation's direction or that rotation's
    axis, in the camera frame. Weak eigenvectors mix freely (a panel's two slides and its turn), so
    the subspace is classified, not each eigenvector.
    """
    ev, X = np.linalg.eigh(_scaled_information(J, Q) if H is None else H)
    top = max(float(ev[-1]), 1e-30)
    min_ratio = float(max(float(ev[0]), 0.0) / top)
    Xw = X[:, ev < ratio * top]
    weak: list[dict] = []
    if Xw.shape[1]:
        for kind, block, thr in (("slide", Xw[3:], SLIDE_SV), ("turn", Xw[:3], TURN_SV)):
            U, sv, _ = np.linalg.svd(block, full_matrices=False)
            if sv[0] >= thr:
                weak.append({"kind": kind, "axis": [round(float(a), 3) for a in U[:, 0]]})
    return min_ratio, weak


def _vertex_map_normals(V: np.ndarray, valid: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """``FusionParams.model_normals = "vertex_map"``: unit normals (towards the camera) of the camera-frame vertex
    map ``V`` (h*w, 3) from central differences, and where they exist: a pixel needs its four neighbours valid
    and within :data:`VERTEX_MAP_STEP_MM` of each other in depth (the image's outermost pixels have none)."""
    Vg = V.reshape(h, w, 3)
    m = valid.reshape(h, w)
    N = np.zeros_like(Vg)
    ok = np.zeros((h, w), dtype=bool)
    dx = Vg[1:-1, 2:] - Vg[1:-1, :-2]
    dy = Vg[2:, 1:-1] - Vg[:-2, 1:-1]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1)
    okc = m[1:-1, 2:] & m[1:-1, :-2] & m[2:, 1:-1] & m[:-2, 1:-1] & m[1:-1, 1:-1] & (nn > 1e-9)
    z = Vg[..., 2]
    okc &= ((np.abs(z[1:-1, 2:] - z[1:-1, :-2]) < VERTEX_MAP_STEP_MM)
            & (np.abs(z[2:, 1:-1] - z[:-2, 1:-1]) < VERTEX_MAP_STEP_MM))
    n = n / np.maximum(nn, 1e-12)[..., None]
    n *= -np.sign(np.einsum("ijk,ijk->ij", n, Vg[1:-1, 1:-1]))[..., None]  # face the camera
    N[1:-1, 1:-1][okc] = n[okc]
    ok[1:-1, 1:-1] = okc
    return N.reshape(-1, 3), ok.reshape(-1)


class MarkerlessTracker:
    """Frame-to-model ICP + TSDF fusion. See the module docstring for the algorithm.

    Parameters
    ----------
    K:
        3x3 rectified left intrinsics at the depth-map resolution.
    image_size:
        ``(width, height)`` of the depth maps.
    params:
        :class:`FusionParams` (defaults if ``None``); ``model_backend`` picks the TSDF (module
        docstring).
    """

    def __init__(self, K: np.ndarray, image_size: tuple[int, int], params: FusionParams | None = None) -> None:
        try:
            import open3d as o3d  # noqa: PLC0415 (optional heavy dependency)
            import open3d.core as o3c  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("MarkerlessTracker needs open3d (pip install open3d)") from exc

        _limit_open3d_threads(o3d)
        self._o3d, self._o3c = o3d, o3c
        self.params = params if params is not None else FusionParams()
        self.device = _resolve_device(self.params.device)
        p = self.params
        self._gpu: Any = None  # GpuTsdfVolume when the model is on the GPU
        #: called once, right after the next ``track`` has queued its ray cast on the graphics card (then cleared);
        #: left set when that ``track`` queued none
        self.after_ray_start: Callable[[], None] | None = None
        self._vbg: Any = None
        self._gpu_status = self._make_gpu_volume(str(p.model_backend).strip().lower())
        self._trunc_mm = float(self._gpu.trunc_mm if self._gpu is not None else p.trunc_mm)  # kept after close()
        self._back_mm = self._gpu.back_mm if self._gpu is not None else None
        self._set_camera(K, image_size)
        #: an :class:`ohs.track.accel_judge.AccelJudge` (set by the pipeline) votes on re-locks, or None
        self.imu_judge: Any = None
        log.info("MarkerlessTracker: %dx%d, voxel %.2f mm, trunc %.2f mm, model %s (%s), ray cast %dx%d",
                 *self.image_size, p.voxel_mm, self.trunc_mm, self.model_backend, self.model_device, *self._ray_size)
        self.reset()

    def set_camera(self, K: np.ndarray, image_size: tuple[int, int]) -> None:
        """Take the next depth maps from another camera (intrinsics ``K`` at ``(width, height)``),
        keeping the model: a merge fuses scans of different calibrations into one model this way,
        each frame at a pose given (not tracked)."""
        self._set_camera(K, image_size)

    def _set_camera(self, K: np.ndarray, image_size: tuple[int, int]) -> None:
        """Everything that depends on the depth maps' camera."""
        o3c = self._o3c
        p = self.params
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        w, h = self.image_size
        # integration intrinsics: +0.5 px turns Open3D's truncating pixel lookup into rounding
        K_int = self.K.copy()
        K_int[0, 2] += 0.5
        K_int[1, 2] += 0.5
        self._K_int_t = o3c.Tensor(K_int, o3c.float64)
        self._ray_size = (max(1, int(round(w * p.raycast_scale))), max(1, int(round(h * p.raycast_scale))))
        self._K_ray = _scale_K(self.K, self._ray_size[0] / w) if self._ray_size[0] != w else self.K.copy()
        self._K_ray_t = o3c.Tensor(self._K_ray, o3c.float64)
        self._rays_ray = _pixel_rays(self._K_ray, *self._ray_size)
        # Open3D's ray_cast hangs if the range-map factor does not divide the image size
        self._range_down = next(f for f in (8, 4, 2, 1)
                                if self._ray_size[0] % f == 0 and self._ray_size[1] % f == 0)
        # strides, at least icp_min_spacing pixels of a 1280 px image apart (every 8th pixel at full resolution)
        spacing = max(1, int(round(float(p.icp_min_spacing) * w / 1280.0)))
        self._strides = [max(int(s), spacing) for s in p.icp_strides]
        # the same area of smooth depth whatever the finest stride: min_points is counted at stride 4
        self._min_src = max(30, int(round(p.min_points * 16.0 / float(self._strides[-1]) ** 2)))
        # source back-projection rays for every ICP level
        vs, us = np.mgrid[0:h, 0:w]
        self._src_levels = []
        for s in self._strides:
            o = s // 2  # sample the centre of each s x s block
            uu, vv = us[o::s, o::s], vs[o::s, o::s]
            y = (vv - self.K[1, 2]) / self.K[1, 1]
            x = (uu - self.K[0, 2] - self.K[0, 1] * y) / self.K[0, 0]
            self._src_levels.append((o, s, np.stack([x, y, np.ones_like(x)], axis=-1)))

    def _make_gpu_volume(self, backend: str) -> str:
        """Create the GPU volume for ``backend`` "auto" / "gpu"; returns a plain-language status."""
        if backend == "open3d":
            return "Open3D model (model_backend = \"open3d\")"
        from ohs import compute  # noqa: PLC0415
        from ohs.track.volume_gpu import GpuTsdfVolume  # noqa: PLC0415

        dev = compute.get_device()
        if dev is None:
            if backend == "gpu":
                raise RuntimeError(f"model_backend = \"gpu\" but no GPU is available: {compute.status()}")
            return f"Open3D model ({compute.status()})"
        p = self.params
        trunc = p.trunc_mm if p.gpu_trunc_mult is None else p.voxel_mm * float(p.gpu_trunc_mult)
        try:
            self._gpu = GpuTsdfVolume(dev, p.voxel_mm, trunc, p.depth_min_mm, p.depth_max_mm,
                                      edge_voxels=int(p.gpu_volume_voxels), border_mm=float(p.gpu_border_mm),
                                      back_mm=None if p.gpu_back_voxels is None else p.voxel_mm * float(p.gpu_back_voxels),
                                      back_after=int(p.gpu_back_after))
        except Exception as exc:  # build or allocation failure: the CPU path still works
            if backend == "gpu":
                raise
            log.warning("GPU tracking volume unavailable on %s (%s); using Open3D", dev.name, exc)
            self._gpu = None
            return f"Open3D model (the GPU volume failed on {dev.name}: {exc})"
        return f"GPU model on {dev.name} ({self._gpu.edge}^3 voxels, {self._gpu.size_mm:.0f} mm cube)"

    @property
    def model_backend(self) -> str:
        """``"gpu"`` (dense rolling OpenCL volume) or ``"open3d"`` (sparse VoxelBlockGrid)."""
        return "gpu" if self._gpu is not None else "open3d"

    @property
    def trunc_mm(self) -> float:
        """The model's truncation distance (mm): the GPU volume's own (``FusionParams.gpu_trunc_mult``), else
        ``FusionParams.trunc_mm``."""
        return self._trunc_mm

    @property
    def back_mm(self) -> float | None:
        """How deep behind a surface (mm, at right angles) an established voxel of the GPU model still takes an
        observation (``FusionParams.gpu_back_voxels``); ``None``: the whole truncation (always, for the Open3D model)."""
        return self._back_mm

    @property
    def model_device(self) -> str:
        """Where the model lives: the GPU's name, or the Open3D device (e.g. ``"CPU:0"``)."""
        return self._gpu.dev.name if self._gpu is not None else str(self.device)

    @property
    def model_status(self) -> str:
        """Plain-language description of the model backend choice (and why)."""
        return self._gpu_status

    @property
    def gpu_volume(self) -> Any:
        """The :class:`~ohs.track.volume_gpu.GpuTsdfVolume`, or ``None`` on the Open3D backend."""
        return self._gpu

    def close(self) -> None:
        """Free the model's memory now (GPU buffers included); the tracker cannot be used afterwards."""
        if self._gpu is not None:
            self._gpu.release()
        self._gpu = None
        self._vbg = None

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget the model and the trajectory (the next frame defines a new world)."""
        o3d, o3c = self._o3d, self._o3c
        p = self.params
        if self._gpu is not None:
            self._gpu.reset()
            self._vbg = None
        else:
            self._vbg = o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight"),
                attr_dtypes=(o3c.float32, o3c.float32),
                attr_channels=((1), (1)),
                voxel_size=float(p.voxel_mm),
                block_resolution=int(p.block_resolution),
                block_count=p.initial_block_count(),
                device=self.device,
            )
        self.trajectory: list[tuple[float, np.ndarray, bool]] = []
        self._n_integrated = 0
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []  # tracked frames not yet fused (FusionParams.fuse_lag)
        self._frag_room = 0  # entries the grid's fragment buffer is known to hold (_reserve_fragments)
        self._initialized = False
        self._T_last = np.eye(4)  # last good pose
        self._t_last: float | None = None
        self._last_step: tuple[np.ndarray, np.ndarray, float | None] | None = None  # (R, t, dt)
        self._v_w: np.ndarray | None = None  # the velocity guard's last velocity (world, mm/s); None: at rest
        self._guard_mm = 0.0  # how far (mm a frame) the guard moved the last accepted frame's velocity
        self._cast_weight: float | None = None  # the weight threshold of the ray cast being made (_retry_young)
        self._weak_mm = 0.0  # ... and the weak-step rule (FusionParams.weak_step_*) its carried step
        self._weak_off_logged = False  # the weak-view gate's "off on this model" line was logged (weak_models)
        self._sample_failed = False  # the model's look-up raised once: no free-space measure until the next reset
        self._rule_off_logged = False  # the free-space rule's "off: no look-up on this model" line was logged
        self._search_off_logged = False  # the search's "off: no look-up" line was logged (relock_search_every)
        self._search_cache: tuple | None = None  # the search's model surface for the current loss (_search_surface)
        self._search_cells_kept: dict = {}  # ... and its cells (_search_cells)
        self._search_at: int | None = None  # the lost count at this loss's last full search (_search_allowed)
        self._candidate: dict | None = None  # a place a search found, re-checked on the next frames (_search_recheck)
        self._loss_turn_deg = 0.0  # the angle the gyro turned since the last good frame (_search_turn_deg)
        self._fit_hist: list[float] = []  # the fitness of the last tracked frames (_search_fit_floor)
        self._alts: list[np.ndarray] = []  # this loss's places, as world moves from the place found beside (_remember)
        self._search_quiet_t: float | None = None  # time of the last search whose best score fell short (_search_allowed)
        #: what the search did over the scan (searches, re-checks, places found, refusals; FramePipeline's report)
        self.search_counts = {"searches": 0, "rechecks": 0, "found": 0, "unsure": 0, "contradicts": 0, "between": 0}
        self._R_acc = np.eye(3)  # gyro rotation accumulated since the last good frame
        # intervals since the last good frame that came without a gyro rotation, and their seconds: with any, _R_acc
        # misses a part of the rotation and is not a prior (ENGINE_PLAN R2-4)
        self._uncovered = 0
        self._uncovered_s = 0.0
        self._t_call: float | None = None  # the previous call's frame time (the start of this call's interval)
        self._n_lost = 0
        self._lost_usable = 0  # lost frames with usable depth since the last good one (FusionParams.reseed_after_lost)
        # the memory of a fragmented scan (FusionParams.sparse_recheck_frames): cast the small border first
        self._sparse_mode = self._sparse_exit = False
        self._sparse_since_check = 0
        self._sparse_frames = 0  # frames accepted on the small border (sparse_frames)
        self._frame = 0
        self.last_result: TrackResult | None = None
        #: every frame uses ``alt_depth`` (set by the pipeline for a scan of a detailed part; module
        #: docstring, "Detailed parts"); :attr:`detail_frame` is the frame that decided it
        self.detail_mode = False
        self.detail_frame: int | None = None
        #: a frame a young Open3D model would lose is registered again on easier terms (set by the pipeline for the
        #: raw-depth tracker of the processor path; module docstring, "A patchy start")
        self.young_retry = False
        if getattr(self, "imu_judge", None) is not None:
            self.imu_judge.cut()

    @property
    def n_integrated(self) -> int:
        """Number of frames fused into the TSDF."""
        return self._n_integrated

    @property
    def sparse_frames(self) -> int:
        """Frames :meth:`track` accepted on the small border (``FusionParams.sparse_border_mm``) since :meth:`reset`:
        the poses registered on sparse depth (module docstring, "A sparse first model"). 0 on a scan that never needed
        it. Also in ``info["sparse_frames"]`` of each accepted frame once it is above 0."""
        return self._sparse_frames

    @property
    def n_blocks(self) -> int:
        """Allocated Open3D blocks, or observed 16^3 bricks of the GPU volume."""
        if self._gpu is not None:
            return self._gpu.n_observed_bricks()
        return int(self._vbg.hashmap().size())

    @property
    def is_lost(self) -> bool:
        return self._n_lost > 0

    @property
    def voxel_grid(self) -> Any:
        """The underlying ``open3d.t.geometry.VoxelBlockGrid`` (mm units); Open3D backend only."""
        if self._gpu is not None:
            raise RuntimeError("the model is the GPU volume (model_backend 'gpu'): there is no Open3D grid; "
                               "use extract_mesh() / extract_points() or gpu_volume")
        return self._vbg

    def scale_weights(self, factor: float) -> None:
        """Multiply the TSDF weights in place (both backends), e.g. after a subsampled rebuild."""
        if self._gpu is not None:
            self._gpu.scale_weights(float(factor))
            return
        attr = self._vbg.attribute("weight")
        if attr.device.get_type() == self._o3c.Device.DeviceType.CPU:
            arr = attr.numpy()
            arr *= np.float32(factor)
        else:
            attr *= float(factor)

    # ------------------------------------------------------------------ depth handling
    def _clean_depth(self, depth_mm: np.ndarray) -> np.ndarray:
        d = np.asarray(depth_mm, dtype=np.float32)
        w, h = self.image_size
        if d.shape != (h, w):
            raise ValueError(f"depth has shape {d.shape}, expected {(h, w)}")
        p = self.params
        # 0 is already "no depth": only the other bad pixels need the copy (none: the input itself)
        nat = _nat()
        if (nat is not None and d.ndim == 2 and d.flags.c_contiguous and type(p.depth_min_mm) in (float, int)
                and type(p.depth_max_mm) in (float, int) and abs(p.depth_min_mm) < 1e38 and abs(p.depth_max_mm) < 1e38):
            out = nat.clean_depth(d, np.float32(p.depth_min_mm), np.float32(p.depth_max_mm))  # same pixels, one pass
            return d if out is None else out
        bad = (d != 0) & (~np.isfinite(d) | (d < p.depth_min_mm) | (d > p.depth_max_mm))
        if bad.any():
            d = d.copy()
            d[bad] = 0.0
        return d

    def _source_points(self, depth: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per ICP level: back-projected points (N,3) and their normals (N,3), towards the camera.

        Normals come from forward differences on the subsampled vertex grid; points without two
        valid, continuous neighbours are dropped (they would only add unreliable associations).
        """
        out = []
        done: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}  # equal (offset, stride) levels share
        fx = self.K[0, 0]
        nat = _nat()
        for o, s, rays in self._src_levels:
            if (o, s) in done:
                out.append(done[o, s])
                continue
            if (nat is not None and depth.dtype == np.float32 and depth.ndim == 2 and depth.flags.c_contiguous
                    and rays.dtype == np.float64 and rays.flags.c_contiguous and rays.shape[2:] == (3,)
                    and rays.shape[:2] == depth[o::s, o::s].shape and depth[o::s, o::s].size > 0):
                done[o, s] = nat.source_level(depth, o, s, rays, float(fx))  # the same arithmetic, off Python's lock
                out.append(done[o, s])
                continue
            z = depth[o::s, o::s].astype(np.float64)
            X = rays * z[..., None]
            dx = X[:-1, 1:] - X[:-1, :-1]
            dy = X[1:, :-1] - X[:-1, :-1]
            z0, zr, zd = z[:-1, :-1], z[:-1, 1:], z[1:, :-1]
            jump = 3.0 * s * z0 / fx + 2.0  # allowed depth step between neighbours (grazing planes)
            ok = (z0 > 0) & (zr > 0) & (zd > 0) & (np.abs(zr - z0) < jump) & (np.abs(zd - z0) < jump)
            n = np.cross(dx, dy)
            nn = np.linalg.norm(n, axis=-1)
            ok &= nn > 1e-9
            P = X[:-1, :-1][ok]
            N = n[ok] / nn[ok][:, None]
            N *= -np.sign(np.einsum("ij,ij->i", N, P))[:, None]  # face the camera
            done[o, s] = (P, N)
            out.append((P, N))
        return out

    # ------------------------------------------------------------------ open3d plumbing
    def _active_keys(self) -> Any:
        """(M,3) Int32 tensor of the allocated block coordinates (key_tensor() includes free slots)."""
        hm = self._vbg.hashmap()
        return hm.key_tensor()[hm.active_buf_indices().to(self._o3c.int64)]

    def _integrate_cleaned(self, depth: np.ndarray, T_wc: np.ndarray) -> None:
        # a frame with nothing to fuse (nothing in view, all beyond the limits) is no frame of the model: counted, it
        # would raise the ray cast's weight threshold (capped by the count) over what a young model's surface has, and
        # the model could not be seen; Open3D's fusion raises on it
        if not depth.any():
            return
        if self._gpu is not None:
            # the GPU kernel rounds to the nearest pixel itself: no +0.5 px shift (that is Open3D's quirk)
            self._gpu.integrate(depth, self.K, np.asarray(T_wc, dtype=np.float64))
            self._n_integrated += 1
            return
        o3d, o3c = self._o3d, self._o3c
        p = self.params
        img = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(depth))).to(self.device)
        ext = o3c.Tensor(invert_se3(np.asarray(T_wc, dtype=np.float64)), o3c.float64)
        try:
            blocks = self._vbg.compute_unique_block_coordinates(img, self._K_int_t, ext, 1.0, p.depth_max_mm,
                                                                p.trunc_mult)
        except RuntimeError as exc:
            if "No block is touched" in str(exc):  # it looks at every 4th pixel only: a few specks between them
                return
            raise
        self._vbg.integrate(blocks, img, self._K_int_t, ext, 1.0, p.depth_max_mm, p.trunc_mult)
        self._n_integrated += 1

    def _raycast_weight_threshold(self) -> float:
        p = self.params
        if self._cast_weight is not None:
            return float(min(self._cast_weight, max(self._n_integrated, 1)))
        thr = (p.gpu_weight_threshold if self._gpu is not None
               else RAYCAST_WEIGHT_THRESHOLD if p.raycast_weight_threshold is None else p.raycast_weight_threshold)
        return float(min(thr, max(self._n_integrated, 1)))

    def _raycast_gpu_start(self, T_wc: np.ndarray) -> Any:
        """Queue the GPU ray cast at ``T_wc`` (refined hits and box-averaged normals come back)."""
        return self._gpu.raycast_start(T_wc, self._K_ray, self._ray_size, self._raycast_weight_threshold(),
                                       max(int(self.params.model_normal_window), 1))

    def _raycast_gpu_finish(self, pending: Any, T_wc: np.ndarray) -> _ModelView | None:
        """Model view from the GPU maps: depth along z (0 = no hit) and unit normals towards the camera."""
        if pending is None:
            return None
        maps = pending.wait()
        valid = maps[:, 0] > 0
        w, h = self._ray_size
        border, sparse = float(self._gpu.border_mm), None
        small = self._sparse_border(border)
        n1 = int(np.count_nonzero(valid))
        n2 = None
        if small is not None and n1 < self.params.min_model_px:
            # a frame that would be lost: cast once more with the small border (module docstring, "A sparse first
            # model")
            first = maps.copy()  # the staging buffer is the next cast's too
            maps2 = self._gpu.raycast_start(T_wc, self._K_ray, self._ray_size, self._raycast_weight_threshold(),
                                            max(int(self.params.model_normal_window), 1), border_mm=small).wait()
            valid2 = maps2[:, 0] > 0
            n2 = int(np.count_nonzero(valid2))
            if n2 >= self.params.min_model_px and n2 > n1:
                maps, valid, border, sparse = maps2, valid2, small, True
            else:
                maps, sparse = first, False
        return _ModelView(np.asarray(T_wc, dtype=np.float64).copy(), valid, self._K_ray, (w, h),
                          rays=self._rays_ray, maps=maps, border_mm=border if border > 0 else None, sparse=sparse,
                          n_full=None if n2 is None else n1, n_small=n2)

    def _raycast_gpu_border(self, T_wc: np.ndarray, border_mm: float) -> _ModelView | None:
        """The GPU model cast at ``T_wc`` with the border rule's radius ``border_mm`` (mm; 0: none) and nothing else."""
        b = max(float(border_mm), 0.0)
        pending = self._gpu.raycast_start(T_wc, self._K_ray, self._ray_size, self._raycast_weight_threshold(),
                                          max(int(self.params.model_normal_window), 1), border_mm=b)
        if pending is None:
            return None
        maps = pending.wait()
        return _ModelView(np.asarray(T_wc, dtype=np.float64).copy(), maps[:, 0] > 0, self._K_ray, self._ray_size,
                          rays=self._rays_ray, maps=maps, border_mm=b if b > 0 else None,
                          sparse=True if b < float(self._gpu.border_mm) else None)

    def _model_frames(self) -> int:
        """Frames the model holds: fused, and tracked but held out (``FusionParams.fuse_lag``)."""
        return self._n_integrated + len(self._pending)

    def _young(self) -> bool:
        """The model is young enough for the wider sparse rules (``FusionParams.sparse_young_frames``)."""
        n = self.params.sparse_young_frames
        return n is None or self._model_frames() <= int(n)

    def _full_border(self) -> float | None:
        """The model's own border rule (mm): the GPU model's, or ``raycast_border_mm``; ``None`` without one."""
        b = float(self._gpu.border_mm) if self._gpu is not None else float(self.params.raycast_border_mm or 0.0)
        return b if b > 0 else None

    def _retry_small(self, src: list, view: _ModelView, T_start: np.ndarray, widen: float, rot_sigma: float,
                     extra_coarse: bool,
                     reason: str | None) -> tuple[dict | None, tuple[_IcpOutput, np.ndarray, _ModelView] | None]:
        """Trigger (b) (module docstring, "A sparse first model"): a frame whose registration against a cast with the
        full border failed ``few_inliers`` / ``low_fitness``: the model is cast with the small border, and the frame
        is registered again against it when the model is young (``sparse_young_frames``) or fragmented (the full
        border keeps fewer than ``sparse_fragmented_ratio`` of the small border's pixels). Returns ``(stats or None
        when nothing was cast, (res, T_wc, view) or None)``: the result only when it passes every gate (:meth:`_gate`,
        from ``T_start`` with ``widen``); ``stats`` are the info keys (pixels of both casts, their ratio, the rule)."""
        if reason not in ("few_inliers", "low_fitness") or view.sparse is not None:
            return None, None
        small = self._sparse_border(view.border_mm)
        if small is None:
            return None, None
        p = self.params
        young = self._young()
        if view.maps is not None:  # a GPU view lives in the staging buffer, which the next cast overwrites
            view.maps = view.maps.copy()
        v2 = self._raycast(T_start, border_mm=small)
        n1, n2 = view.n_valid, (0 if v2 is None else v2.n_valid)
        ratio = n1 / max(n2, 1)
        fragmented = p.sparse_fragmented_ratio is not None and ratio < float(p.sparse_fragmented_ratio)
        stats = {"sparse_retry": "icp", "n_full_px": n1, "n_small_px": n2, "sparse_ratio": round(ratio, 4),
                 "sparse_rule": "young" if young else "fragmented" if fragmented else "dense"}
        if not (young or fragmented) or v2 is None or n2 < p.min_model_px:
            return stats, None
        res2 = self._icp(src, v2, widen, rot_sigma, extra_coarse=extra_coarse)
        T2 = v2.T_wc @ res2.T_delta
        return stats, ((res2, T2, v2) if self._gate(res2, T_start, T2, widen) is None else None)

    def _retry_young(self, src: list, view: _ModelView, res: _IcpOutput, T_start: np.ndarray, widen: float,
                     rot_sigma: float, extra_coarse: bool,
                     reason: str | None) -> tuple[bool | None, tuple[_IcpOutput, np.ndarray, _ModelView] | None]:
        """A patchy start (module docstring): a frame that failed ``few_inliers`` / ``low_fitness`` against a young
        Open3D model (``res`` on ``view``), registered again against all surface seen :data:`YOUNG_RETRY_WEIGHT` time
        and judged with :data:`YOUNG_RETRY_INLIERS` inliers, a closer fit and a smaller step, the other gates as they
        are. Returns ``(None when nothing
        was tried, else whether it passed; (res, T_wc, view) when it did)``."""
        if (not self.young_retry or self._gpu is not None or reason not in ("few_inliers", "low_fitness")
                or self._model_frames() > YOUNG_RETRY_FRAMES):
            return None, None
        own = self._raycast_weight_threshold()
        if min(YOUNG_RETRY_WEIGHT, own) < own:
            self._cast_weight = YOUNG_RETRY_WEIGHT
            try:
                view2 = self._raycast(T_start)
            finally:
                self._cast_weight = None
            if view2 is None or view2.n_valid < self.params.min_model_px:
                return False, None
            view, res = view2, self._icp(src, view2, widen, rot_sigma, extra_coarse=extra_coarse)
        T = view.T_wc @ res.T_delta
        if (self._gate(res, T_start, T, widen, min_inliers=YOUNG_RETRY_INLIERS) is not None
                or res.rmse > YOUNG_RETRY_RMSE_MM
                or np.linalg.norm((invert_se3(T_start) @ T)[:3, 3]) > YOUNG_RETRY_JUMP_MM * widen):
            return False, None
        return True, (res, T, view)

    def _sparse_border(self, border_mm: float | None) -> float | None:
        """``FusionParams.sparse_border_mm`` when a cast with the border rule ``border_mm`` may be retried with it (the
        small border is smaller than that one), else ``None``."""
        s = self.params.sparse_border_mm
        if not s or not border_mm or not float(s) < float(border_mm):
            return None
        return float(s)

    def _reserve_fragments(self, n_blocks: int) -> None:
        """Make Open3D's fragment buffer larger than a ray cast of ``n_blocks`` blocks can need.

        Open3D (0.19 and 0.20, ``EstimateRange`` in ``VoxelBlockGridImpl.h``) builds the range map
        of a cast from "fragments": each block in view takes one for every 16 x 16 cells of the
        range map its outline covers. They go into a buffer the grid keeps from cast to cast,
        sized to exactly what the last cast needed. A cast that needs as many or more

        * leaves the blocks that found no room out of the range map (which ones depends on the
          order its threads ran in, so pixels come and go from run to run), and
        * reads the entries of the block that crossed the end, which nothing wrote. In a fresh
          buffer that is whatever the memory held: an index from there writes outside the range
          map (an access violation, or a corrupted heap that ends the process later, anywhere),
          and a depth from there can make a ray march for ever (``MAINTENANCE_PLAN.md`` F6).

        Left alone, every cast of a growing model is such a cast. So before a cast the buffer is
        made larger than the most that cast can need: every block times the most fragments one
        outline can take. The only way to size it from Python is a cast that needs exactly that
        many, so one is made of a tiny image of copies of one block, each a single fragment.
        With one fragment a block the unwritten entries are never read, so that cast is safe
        although it overflows on purpose. The room grows by half each time, so this is rare.
        """
        w, h = self._ray_size
        cells_w, cells_h = w // self._range_down, h // self._range_down
        per_block = -(-cells_w // _FRAGMENT_CELLS) * -(-cells_h // _FRAGMENT_CELLS)
        need = n_blocks * per_block + 1  # Open3D turns a block away already when it would fill the buffer
        if need <= self._frag_room:
            return
        o3d, o3c = self._o3d, self._o3c
        want = need + need // 2
        b = float(self.params.voxel_mm) * int(self.params.block_resolution)  # a block's edge, mm
        keys = o3c.Tensor(np.zeros((want, 3), dtype=np.int32)).to(self.device)
        # block (0, 0, 0) from one block's edge in front of it, at so short a focal length that
        # its outline is 2 x 2 cells of a 64 x 64 image: one fragment for each copy of the key
        K = o3c.Tensor(np.array([[0.2, 0.0, 32.5], [0.0, 0.2, 32.5], [0.0, 0.0, 1.0]]), o3c.float64)
        T_cw = np.eye(4)
        T_cw[:3, 3] = (-0.5 * b, -0.5 * b, b)
        level = o3d.utility.get_verbosity_level()
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)  # it warns, as it must here
        try:
            self._vbg.ray_cast(keys, K, o3c.Tensor(T_cw, o3c.float64), 64, 64, ["depth"],
                               1.0, 0.5 * b, 4.0 * b, 1.0, float(self.params.trunc_mult), 1)
        finally:
            o3d.utility.set_verbosity_level(level)
        self._frag_room = want

    def _raycast(self, T_wc: np.ndarray, border_mm: float | None = None) -> _ModelView | None:
        """Ray cast the model at ``T_wc`` and refine depths with the trilinear TSDF. ``border_mm``: exactly that
        border rule (0: none) instead of the model's own (``gpu_border_mm`` / ``raycast_border_mm``), without the
        second cast; ``None``: the model's own rule with the second cast where it applies."""
        if self._gpu is not None:
            if border_mm is not None:
                return self._raycast_gpu_border(T_wc, border_mm)
            return self._raycast_gpu_finish(self._raycast_gpu_start(T_wc), T_wc)
        o3d, o3c = self._o3d, self._o3c
        p = self.params
        n_blocks = self.n_blocks
        if n_blocks == 0:
            return None
        w, h = self._ray_size
        keys = self._active_keys()
        ext = o3c.Tensor(invert_se3(T_wc), o3c.float64)
        wthr = self._raycast_weight_threshold()
        args = (1.0, p.depth_min_mm, p.depth_max_mm, wthr, p.trunc_mult, self._range_down)
        self._reserve_fragments(n_blocks)
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
            res = self._vbg.ray_cast(keys, self._K_ray_t, ext, w, h,
                                     ["depth", "normal", "index", "mask", "interp_ratio"], *args)
        depth_all = res.depth.cpu().numpy().reshape(h * w)
        sel = np.flatnonzero(depth_all > 0)
        index = res.index.cpu().numpy().reshape(h * w, 8)[sel]
        vals, wts = self._gather_voxels(index)
        mask = res.mask.cpu().numpy().reshape(h * w, 8)[sel]
        ratio = res.interp_ratio.cpu().numpy().reshape(h * w, 8)[sel]
        depth = depth_all[sel].astype(np.float64)
        normal = res.normal.cpu().numpy().reshape(h * w, 3)[sel].astype(np.float64)
        step = self._newton_step(vals, wts, mask, ratio, self._rays_ray[sel] @ T_wc[:3, :3].T)
        nn = np.linalg.norm(normal, axis=1)
        ok = np.isfinite(step) & (np.abs(step) < 1.5 * p.voxel_mm) & (nn > 0.5)
        sel, depth, step, normal, nn = sel[ok], depth[ok], step[ok], normal[ok], nn[ok]
        valid = np.zeros(h * w, dtype=bool)
        valid[sel] = True
        V = np.zeros((h * w, 3))
        V[sel] = self._rays_ray[sel] * (depth + step)[:, None]
        N = np.zeros((h * w, 3))
        N[sel] = -normal / nn[:, None]
        k = p.model_normal_window
        if p.model_normals == "vertex_map":
            N, valid = _vertex_map_normals(V, valid, w, h)
            k = k if p.vertex_map_window is None else int(p.vertex_map_window)
        if k > 1:
            N, valid = self._smooth_normals(N, valid, w, h, k)
        border, sparse = None, None
        if border_mm is not None:  # exactly this border, no second cast
            b = max(float(border_mm), 0.0)
            if b > 0:
                valid = valid & self._inside_observed(V, N, valid, T_wc, b)
            own = float(p.raycast_border_mm or 0.0)
            return _ModelView(T_wc.copy(), valid, self._K_ray, (w, h), dense=(V, N), border_mm=b if b > 0 else None,
                              sparse=True if b < own else None)
        n1 = n2 = None
        if p.raycast_border_mm:
            border = float(p.raycast_border_mm)
            keep = valid & self._inside_observed(V, N, valid, T_wc, border)
            small = self._sparse_border(border)
            n1 = int(np.count_nonzero(keep))
            if small is not None and n1 < p.min_model_px:
                # a frame that would be lost: the same hits with the small border (module docstring, "A sparse first
                # model")
                keep2 = valid & self._inside_observed(V, N, valid, T_wc, small)
                n2 = int(np.count_nonzero(keep2))
                sparse = n2 >= p.min_model_px and n2 > n1
                if sparse:
                    keep, border = keep2, small
            valid = keep
        return _ModelView(T_wc.copy(), valid, self._K_ray, (w, h), dense=(V, N), border_mm=border, sparse=sparse,
                          n_full=None if n2 is None else n1, n_small=n2)

    def _observed(self, X: np.ndarray) -> np.ndarray:
        """(N,) bool: the voxel nearest to each world point (mm) ``X`` (N,3) has been fused (weight > 0)."""
        o3c = self._o3c
        p = self.params
        r = int(p.block_resolution)
        g = np.floor(X / float(p.voxel_mm) + 0.5).astype(np.int64)  # voxel i sits at i * voxel_mm
        blk = np.floor_divide(g, r)
        loc = g - blk * r
        off = 1 << 20
        code = ((blk[:, 0] + off) << 42) | ((blk[:, 1] + off) << 21) | (blk[:, 2] + off)
        uc, inv = np.unique(code, return_inverse=True)
        m21 = (1 << 21) - 1
        ub = np.stack([(uc >> 42) - off, ((uc >> 21) & m21) - off, (uc & m21) - off], axis=1)
        buf, found = self._vbg.hashmap().find(o3c.Tensor(ub.astype(np.int32)).to(self.device))
        buf = buf.cpu().numpy().astype(np.int64).reshape(-1)[inv.reshape(-1)]
        have = found.cpu().numpy().astype(bool).reshape(-1)[inv.reshape(-1)]
        lin = buf * r ** 3 + (loc[:, 2] * r + loc[:, 1]) * r + loc[:, 0]  # Open3D's order within a block
        out = np.zeros(len(X), dtype=bool)
        if have.any():
            _, wts = self._gather_voxels(lin[have])
            out[have] = wts > 0
        return out

    def _inside_observed(self, V: np.ndarray, N: np.ndarray, valid: np.ndarray, T_wc: np.ndarray,
                         radius_mm: float) -> np.ndarray:
        """``FusionParams.raycast_border_mm``: which hits have observed voxels on a circle of ``radius_mm`` around
        them in their tangent plane (:data:`BORDER_PROBES` probes; the GPU model's rule (iv), with nearest-voxel
        lookups). ``V``/``N`` are the camera-frame maps at ``T_wc``."""
        sel = np.flatnonzero(valid)
        out = np.zeros(len(valid), dtype=bool)
        if len(sel) == 0:
            return out
        R, t = T_wc[:3, :3], T_wc[:3, 3]
        X = V[sel] @ R.T + t
        n = N[sel] @ R.T
        a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        t1 = np.cross(n, a)
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(n, t1)
        ang = 2.0 * np.pi * np.arange(BORDER_PROBES) / BORDER_PROBES
        Q = X[None] + radius_mm * (np.cos(ang)[:, None, None] * t1[None] + np.sin(ang)[:, None, None] * t2[None])
        out[sel] = self._observed(Q.reshape(-1, 3)).reshape(BORDER_PROBES, -1).all(axis=0)
        return out

    def _newton_step(self, vals: np.ndarray, wts: np.ndarray, mask: np.ndarray, ratio: np.ndarray,
                     rays_w: np.ndarray) -> np.ndarray:
        """Depth correction (mm) moving each ray-cast hit onto the zero crossing of the trilinear TSDF.

        ``vals``/``wts``/``mask``/``ratio`` are the (n,8) corner TSDF values, weights, existence
        flags and trilinear weights of Open3D's ray cast (corner ``j`` = offset
        ``(j & 1, j >> 1 & 1, j >> 2 & 1)`` voxels, verified empirically); ``rays_w`` (n,3) are
        the world-frame ray directions per unit depth. Where all eight corners are observed this
        is an exact Newton step on the trilinear field (its gradient along the ray is computed
        analytically); otherwise it falls back to the projective approximation
        ``d(tsdf * trunc)/dt = -1``. NaN marks rays that cannot be refined.
        """
        p = self.params
        good = mask & (wts > 0)
        r = np.where(good, ratio, 0.0)
        rsum = r.sum(axis=1)
        tsdf = (vals * r).sum(axis=1) / np.maximum(rsum, 1e-6)
        step = np.where(rsum > 0.5, tsdf * p.trunc_mm, np.nan)  # projective fallback
        full = good.all(axis=1)
        if full.any():
            fx, fy, fz = (ratio[full] @ _CORNERS).T  # fractional position inside the voxel cell
            gx, gy, gz = 1.0 - fx, 1.0 - fy, 1.0 - fz
            v0, v1, v2, v3, v4, v5, v6, v7 = vals[full].T
            # analytic gradient of the trilinear interpolant (per voxel), then per mm
            dx = gy * gz * (v1 - v0) + fy * gz * (v3 - v2) + gy * fz * (v5 - v4) + fy * fz * (v7 - v6)
            dy = gx * gz * (v2 - v0) + fx * gz * (v3 - v1) + gx * fz * (v6 - v4) + fx * fz * (v7 - v5)
            dz = gx * gy * (v4 - v0) + fx * gy * (v5 - v1) + gx * fy * (v6 - v2) + fx * fy * (v7 - v3)
            rw = rays_w[full]
            dfdt = (dx * rw[:, 0] + dy * rw[:, 1] + dz * rw[:, 2]) / p.voxel_mm
            steep = dfdt < -0.2 / p.trunc_mm  # the ray must clearly enter the surface
            exact = np.full(len(dfdt), np.nan)
            exact[steep] = -tsdf[full][steep] / dfdt[steep]
            step[full] = exact
        return step

    def _gather_voxels(self, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TSDF values and weights at linear voxel indices (any shape).

        On the CPU the voxel buffers are read through zero-copy numpy views; on CUDA the gather runs
        on the device and only the gathered values are copied back.
        """
        o3c = self._o3c
        tsdf_attr, wgt_attr = self._vbg.attribute("tsdf"), self._vbg.attribute("weight")
        n_vox = int(np.prod(tsdf_attr.shape))
        idx = np.clip(index, 0, n_vox - 1)
        if self.device.get_type() == o3c.Device.DeviceType.CPU:
            return tsdf_attr.numpy().reshape(-1)[idx], wgt_attr.numpy().reshape(-1)[idx]
        flat = o3c.Tensor(idx.reshape(-1)).to(self.device)
        vals = tsdf_attr.reshape((-1,))[flat].cpu().numpy().reshape(idx.shape)
        wts = wgt_attr.reshape((-1,))[flat].cpu().numpy().reshape(idx.shape)
        return vals, wts

    @staticmethod
    def _smooth_normals(N: np.ndarray, valid: np.ndarray, w: int, h: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Validity-weighted k x k box average of the normal map, renormalised.

        TSDF-gradient normals of a young or 1 mm model are noisy (~18 deg median after one frame);
        noisy normals add spurious "friction" to point-to-plane ICP along sliding directions and
        make it converge very slowly, so they are averaged over a small window.
        """
        import cv2  # noqa: PLC0415

        m = valid.reshape(h, w).astype(np.float32)
        acc = cv2.boxFilter((N.reshape(h, w, 3) * m[..., None]).astype(np.float32), -1, (k, k),
                            normalize=False, borderType=cv2.BORDER_CONSTANT)
        acc = acc.reshape(-1, 3).astype(np.float64)
        nrm = np.linalg.norm(acc, axis=1)
        ok = valid & (nrm > 1e-6)
        return np.divide(acc, nrm[:, None], out=np.zeros_like(acc), where=ok[:, None]), ok

    # ------------------------------------------------------------------ ICP
    def _icp(self, src: list[tuple[np.ndarray, np.ndarray]], view: _ModelView, widen: float,
             rot_sigma_rad: float, extra_coarse: bool, skip_coarse: int = 0) -> _IcpOutput:
        """Projective point-to-plane Gauss-Newton; returns the pose of the frame in the view frame. ``skip_coarse``:
        that many of the coarsest levels are left out (the slip check's "fine" start).

        Each step minimises, in mm^2 (the normalised objective times ``icp_sigma_mm^2``),

            sum_i w_i r_i^2  +  icp_sigma^2 * (|log R|^2 / rot_sigma_rad^2  +  |t|^2 / trans_sigma_mm^2)

        with ``r_i`` the point-to-plane residuals, ``w_i`` their Huber weights and the priors on the
        pose relative to the prediction (``R = I, t = 0``). The data are not divided by ``icp_sigma^2``
        as well: that weighed the priors by ``icp_sigma^4`` (ENGINE_PLAN R2-3; same result at the default 1 mm)."""
        p = self.params
        K = view.K
        w, h = view.size
        tvalid = view.valid
        sig2 = p.icp_sigma_mm ** 2  # priors' precisions in units of the data's: sigma^2 / prior sigma^2
        lam_r = sig2 / rot_sigma_rad ** 2
        lam_t = sig2 / p.trans_sigma_mm ** 2
        R, t = np.eye(3), np.zeros(3)
        levels = [(P, N, n_it, dmax) for (P, N), n_it, dmax in zip(src, p.icp_iterations, p.icp_max_dist_mm)]
        if extra_coarse:
            P0, N0 = src[0]
            levels = [(P0[::4], N0[::4], 2 * p.icp_iterations[0], p.icp_max_dist_mm[0] * 1.5)] + levels
        if skip_coarse:
            levels = levels[min(int(skip_coarse), len(levels) - 1):]
        total_it = 0
        out = _IcpOutput(np.eye(4))

        nat = _nat()
        nview = None if nat is None else _native_view(view, w, h)
        kk = np.array([K[0, 0], K[0, 1], K[0, 2], K[1, 1], K[1, 2]], dtype=np.float64)

        def associate(P: np.ndarray, N: np.ndarray, R: np.ndarray, t: np.ndarray,
                      dmax: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Inlier correspondences: (Q, model V, model N) after distance and normal gates."""
            Q = P @ R.T + t
            if nview is not None:  # the lookups and gates compiled; the matrix products stay NumPy's
                sel, Qs, Vt, Nt, near = nat.associate(Q, kk, w, h, tvalid, nview[0], float(dmax), maps=nview[1],
                                                      dense_n=nview[2])
                return nat.normal_gate(Qs, Vt, Nt, near, N[sel] @ R.T, p.normal_cos)
            z = Q[:, 2]
            zs = np.where(z > 1e-6, z, 1.0)
            u = np.rint(K[0, 0] * Q[:, 0] / zs + K[0, 1] * Q[:, 1] / zs + K[0, 2]).astype(np.int64)
            v = np.rint(K[1, 1] * Q[:, 1] / zs + K[1, 2]).astype(np.int64)
            inside = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            sel = np.flatnonzero(inside)
            pix = v[sel] * w + u[sel]
            ok = tvalid[pix]
            sel, pix = sel[ok], pix[ok]
            Q = Q[sel]
            Vt, Nt = view.at(pix)
            diff = Q - Vt
            ok = np.einsum("ij,ij->i", diff, diff) < dmax * dmax
            ok &= np.einsum("ij,ij->i", N[sel] @ R.T, Nt) > p.normal_cos
            return Q[ok], Vt[ok], Nt[ok]

        for li, (P, Ns, n_it, dmax) in enumerate(levels):
            if li < len(levels) - 1:  # the finest level is never widened: it decides the gates
                dmax = dmax * widen
            # a small Huber threshold at coarse levels caps every step at ~huber_mm (IRLS), so it
            # grows with the correspondence distance; the fine level uses huber_mm
            huber = max(p.huber_mm, p.huber_level_frac * dmax)
            if len(P) < 6:
                continue
            for _ in range(n_it):
                Q, Vt, Nt = associate(P, Ns, R, t, dmax)
                if len(Q) < 6:
                    break
                if nat is not None and Q.dtype == Vt.dtype == Nt.dtype == np.float64:
                    r, J, Jw = nat.icp_rows(Q, Vt, Nt, float(huber))
                else:
                    r = np.einsum("ij,ij->i", Q - Vt, Nt)
                    ar = np.abs(r)
                    wgt = np.where(ar <= huber, 1.0, huber / np.maximum(ar, 1e-12))
                    J = np.empty((len(r), 6))
                    J[:, :3] = np.cross(Q, Nt)
                    J[:, 3:] = Nt
                    Jw = J * wgt[:, None]
                H = Jw.T @ J
                g = Jw.T @ r
                # priors relative to the prediction (left-perturbation Jacobians)
                rot_res = so3_log(R)
                Jp = np.zeros((6, 6))
                Jp[:3, :3] = np.eye(3)
                Jp[3:, :3] = -skew(t)
                Jp[3:, 3:] = np.eye(3)
                Lam = np.diag([lam_r] * 3 + [lam_t] * 3)
                H = H + Jp.T @ Lam @ Jp
                g = g + Jp.T @ Lam @ np.concatenate([rot_res, t])
                d = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-30))
                Hs = H * d[:, None] * d[None, :]
                try:
                    xi = -d * np.linalg.solve(Hs, d * g)
                except np.linalg.LinAlgError:
                    xi = -d * np.linalg.lstsq(Hs, d * g, rcond=None)[0]
                if not np.all(np.isfinite(xi)):
                    out.ok_numeric = False
                    return out
                dR = so3_exp(xi[:3])
                R = dR @ R
                t = dR @ t + xi[3:]
                total_it += 1
                if log.isEnabledFor(logging.DEBUG):
                    log.debug("icp it %d dmax %.1f: n %d/%d |dw| %.2e |dv| %.2e rms %.3f",
                              total_it, dmax, len(r), len(P), np.linalg.norm(xi[:3]), np.linalg.norm(xi[3:]),
                              float(np.sqrt(np.mean(r * r))))
                if np.linalg.norm(xi[:3]) < 1e-6 and np.linalg.norm(xi[3:]) < 1e-4:
                    break
        # final statistics at the finest level
        P, Ns = src[-1]
        Q, Vt, Nt = associate(P, Ns, R, t, p.icp_max_dist_mm[-1])
        r = np.einsum("ij,ij->i", Q - Vt, Nt)
        n_in = int(len(r))
        out.T_delta = make_se3(R, t)
        out.n_points = int(len(P))
        out.n_inliers = n_in
        out.fitness = n_in / max(len(P), 1)
        out.rmse = float(np.sqrt(np.mean(r ** 2))) if n_in else float("inf")
        out.iterations = total_it
        if n_in >= 6:
            J = np.concatenate([np.cross(Q, Nt), Nt], axis=1)
            H = _scaled_information(J, Q)
            out.min_eig_ratio, out.weak = _weak_directions(J, Q, p.degenerate_eig_ratio, H)
            top = float(np.linalg.eigvalsh(H)[-1])  # what _translation_strength computes itself when not given
            out.trans_strength = _translation_strength(J, Q, H, top)
            ev_t, out.trans_vecs = np.linalg.eigh(H[3:, 3:])
            out.trans_axis = out.trans_vecs[:, 0]
            out.trans_ratios = np.maximum(ev_t, 0.0) / max(top, 1e-30)
        return out

    # ------------------------------------------------------------------ public API
    def predict_motion(self, t: float | None, R_prior: np.ndarray | None = None) -> dict | None:
        """The relative motion :meth:`track` would start from for a frame at ``t`` with ``R_prior``, without changing
        anything (the picture start, :mod:`ohs.track.picture_start`, starts its step from it): ``{"X_pred": 4x4 (last
        good camera -> this frame's camera, T_pred = T_last @ X_pred), "have_gyro": the rotation is the gyro's,
        "lost": lost frames so far, "frame": calls so far, "T_last": the last good pose}``; None before the first
        frame. The same arithmetic as the prediction in :meth:`track` (tracked: motion model; lost: gyro_reloc or
        last_good)."""
        if not self._initialized:
            return None
        p = self.params
        lost = self._n_lost
        R_acc = self._R_acc
        have_prior = R_prior is not None
        if have_prior:
            R_acc = R_acc @ np.asarray(R_prior, dtype=np.float64).reshape(3, 3)
            if lost and self._uncovered:
                have_prior = False
        if lost == 0:
            R_rel, t_rel = np.eye(3), np.zeros(3)
            if p.constant_velocity and self._last_step is not None:
                R_s, t_s, dt_s = self._last_step
                ratio = 1.0
                if dt_s and t is not None and self._t_last is not None and dt_s > 0:
                    ratio = float(np.clip((t - self._t_last) / dt_s, 0.0, 3.0))
                t_rel = ratio * t_s
                R_rel = so3_exp(ratio * so3_log(R_s))
            if have_prior:
                R_rel = R_acc
            X = make_se3(R_rel, t_rel)
        elif have_prior:
            X = make_se3(R_acc)
        else:
            X = np.eye(4)
        return {"X_pred": X, "have_gyro": bool(have_prior), "lost": int(lost), "frame": int(self._frame),
                "T_last": np.array(self._T_last, dtype=np.float64, copy=True)}

    def picture_start_state(self) -> dict:
        """What the picture start checks between frames: started, calls so far, lost frames, the last good pose."""
        return {"initialized": bool(self._initialized), "frame": int(self._frame), "lost": int(self._n_lost),
                "T_last": np.array(self._T_last, dtype=np.float64, copy=True)}

    def track(self, depth_mm: np.ndarray, intensity: np.ndarray | None = None, t: float | None = None,
              R_prior: np.ndarray | None = None,
              alt_depth: np.ndarray | Callable[[], np.ndarray] | None = None,
              T_start: np.ndarray | None = None, start_strong: bool | None = None) -> TrackResult:
        """Track one depth frame against the model and fuse it on success.

        ``depth_mm`` (H,W) float mm, 0/NaN invalid; ``t`` camera timestamp (s, optional, used for
        the constant-velocity model); ``R_prior`` gyro rotation from the previous call's frame to
        this one (``v_prev = R_prior @ v_cur``), or ``None``.

        ``alt_depth``: another depth map of the same frame (or a function that makes it). With
        :attr:`detail_mode` every frame uses it (and falls back to ``depth_mm`` for the pose when it
        fails); otherwise a frame tries it when ``depth_mm`` has too little depth or fails a gate.
        Whichever registered the frame is what gets fused. ``info["input"]`` is ``"alt"`` for a
        frame that used it, and ``info["trans_strength"]`` says how well the registered input held
        its weakest translation (module docstring, "Detailed parts").

        ``T_start``: a start pose found elsewhere for this frame (the live picture start,
        :mod:`ohs.track.picture_start`): it replaces the prediction (tracked, gyro_reloc or last_good) as the start
        and as the pose the gates measure the jump from; every gate and rule is as without it, except: a
        relocalisation compares it with today's own start ("today") instead of the velocity starts (it holds that
        motion already), and on a weak view the weak-view gate measures the move from it only when
        ``start_strong`` (the step's own evidence is strong: ``PictureStartParams.weak_*``), otherwise from today's
        own start as without it (``info["picture_start_weak"]``: "trusted" / "not_trusted"). ``info["start"]`` is
        then ``"picture"`` (kept by a reseeded frame). None: today's start.
        """
        t0 = time.perf_counter()
        p = self.params
        self._frame += 1
        if self.imu_judge is not None:
            self.imu_judge.saw(t)
        alt_cache: list[np.ndarray] = []

        def alt() -> np.ndarray:
            if not alt_cache:
                a = alt_depth() if callable(alt_depth) else alt_depth
                alt_cache.append(self._clean_depth(a))
            return alt_cache[0]

        used_alt = alt_depth is not None and self.detail_mode
        depth = alt() if used_alt else self._clean_depth(depth_mm)
        # counted on the comparison: numpy counts a bool array several times faster than floats
        n_valid_px = int(np.count_nonzero(depth != 0))
        timings: dict[str, float] = {}
        if alt_depth is not None and not used_alt and n_valid_px < p.min_points:
            depth, used_alt = alt(), True
            n_valid_px = int(np.count_nonzero(depth != 0))

        if not self._initialized:
            if n_valid_px < p.min_points:
                return self._fail("no_depth", t, {"n_valid_px": n_valid_px}, t0, timings)
            ti = time.perf_counter()
            self._integrate_cleaned(depth, np.eye(4))
            timings["integrate"] = 1e3 * (time.perf_counter() - ti)
            self._initialized = True
            self._accept(np.eye(4), t, None)
            info = {"first_frame": True, "n_valid_px": n_valid_px}
            return self._finish(TrackResult(np.eye(4), True, info), t, t0, timings)

        if R_prior is not None:
            R_prior = np.asarray(R_prior, dtype=np.float64).reshape(3, 3)
            self._R_acc = self._R_acc @ R_prior
            if self.params.relock_search_every:  # the search's turn range (_search_turn_deg)
                self._loss_turn_deg += rotation_angle_deg(R_prior)
        else:
            self._uncovered += 1
            if t is not None and self._t_call is not None:
                self._uncovered_s += max(0.0, float(t) - self._t_call)
        if n_valid_px < p.min_points:
            return self._fail("no_depth", t, {"n_valid_px": n_valid_px}, t0, timings)

        # ---- prediction (before the source points: the GPU ray cast then runs while they are computed)
        lost = self._n_lost
        widen = float(min(1.0 + lost, p.max_widen))
        have_prior = R_prior is not None
        gap = None
        if have_prior and lost and self._uncovered:
            # an interval since the last good pose had no gyro rotation: the product of the others is not the
            # rotation since then, so the frame recovers as one without a gyro (the last good pose, rot_sigma_deg),
            # as the frame without cover itself would have
            have_prior = False
            gap = {"intervals": self._uncovered, "s": round(self._uncovered_s, 6)}
        if lost == 0:
            name = "motion_model"
            R_rel, t_rel = np.eye(3), np.zeros(3)
            if p.constant_velocity and self._last_step is not None:
                R_s, t_s, dt_s = self._last_step
                ratio = 1.0
                if dt_s and t is not None and self._t_last is not None and dt_s > 0:
                    ratio = float(np.clip((t - self._t_last) / dt_s, 0.0, 3.0))
                t_rel = ratio * t_s
                R_rel = so3_exp(ratio * so3_log(R_s))
            if have_prior:
                R_rel = self._R_acc
            T_pred = self._T_last @ make_se3(R_rel, t_rel)
        elif have_prior:
            # relocalise around the last good pose rotated by the gyro since then. A stale
            # rotation is never tried: on symmetric geometry it would pass every gate, wrongly.
            name = "gyro_reloc"
            T_pred = self._T_last @ make_se3(self._R_acc)
        else:
            name = "last_good"
            T_pred = self._T_last.copy()
        T_today = T_pred  # today's own start (with a picture start: the re-lock's second start, the weak-view gate's)
        if T_start is not None:  # the picture start (ohs.track.picture_start) replaces the prediction
            T_pred = np.array(T_start, dtype=np.float64, copy=True).reshape(4, 4)
        # the gyro prior's uncertainty grows with the number of frames integrated since the last good pose
        rot_sigma = np.radians(p.gyro_sigma_deg * np.sqrt(lost + 1) if have_prior else p.rot_sigma_deg)

        pending = None
        tr = time.perf_counter()
        # a fragmented scan whose last frame was accepted on the small border casts it first (module docstring, "A
        # sparse first model", the memory)
        small_first = self._sparse_border(self._full_border()) if self._sparse_mode else None
        if small_first is None:
            self._sparse_mode = False
        if self._gpu is not None:
            pending = (self._raycast_gpu_start(T_pred) if small_first is None else
                       self._gpu.raycast_start(T_pred, self._K_ray, self._ray_size, self._raycast_weight_threshold(),
                                               max(int(p.model_normal_window), 1), border_mm=small_first))
        t_queue = time.perf_counter() - tr
        cb, self.after_ray_start = self.after_ray_start, None
        if cb is not None and self._gpu is not None:
            # the ray cast is queued: what the caller wants on the graphics card behind it (the next frame's depth,
            # ohs.app.pipeline "Depth one frame ahead") is begun now, so that this frame's ray cast is not held up by it
            self._gpu.queue.flush()
            cb()
        elif cb is not None:
            self.after_ray_start = cb  # not queued here: left to the caller
        src = self._source_points(depth)
        if len(src[-1][0]) < self._min_src and alt_depth is not None and not used_alt:
            depth, used_alt = alt(), True
            src = self._source_points(depth)
        if len(src[-1][0]) < self._min_src:  # depth present but no locally smooth surface in it
            if pending is not None:
                pending.wait()
            return self._fail("bad_depth", t, {"n_valid_px": n_valid_px}, t0, timings)

        tr = time.perf_counter()
        stats: dict[str, Any] = {}  # the sparse rules' numbers, for info
        recheck = None  # the memory's re-check: the view with the full border
        if small_first is not None:
            view, recheck = self._sparse_mode_view(pending, T_pred, small_first, stats)
        elif self._gpu is not None:
            view = self._raycast_gpu_finish(pending, T_pred)
        else:
            view = self._raycast(T_pred)
        timings["raycast"] = 1e3 * (time.perf_counter() - tr + t_queue)  # GPU: queueing + waiting
        info: dict[str, Any] = {"candidate": name, "lost_frames": lost, "gyro_prior": have_prior,
                                "n_valid_px": n_valid_px, "T_pred": T_pred}
        if gap is not None:
            info["gyro_gap"] = gap
        if T_start is not None:
            info["start"] = "picture"
        if view is not None and view.n_small is not None:  # rule (a) made both casts
            n1, n2 = int(view.n_full), int(view.n_small)
            stats.update(n_full_px=n1, n_small_px=n2, sparse_ratio=round(n1 / max(n2, 1), 4), sparse_rule="pixels")
        if view is not None and view.sparse is not None:  # the second cast with the small border was tried
            info["sparse_model"] = view.sparse
            info["raycast_border_mm"] = view.border_mm
            info["model_frames"] = self._model_frames()
        searched = None  # a search after a long loss found the place (FusionParams.relock_search_every)
        if view is None or view.n_valid < p.min_model_px:
            ts = time.perf_counter()
            searched = self._relock_search(src, T_pred, widen, rot_sigma, t, info) if lost else None
            if "relock_search" in info:
                timings["relock_search"] = 1e3 * (time.perf_counter() - ts)
            if searched is None or searched[3] is not None:
                info["n_model_px"] = 0 if view is None else view.n_valid
                info.update(stats)
                why = "model_not_visible" if searched is None else searched[3]
                return self._lost_or_reseed(why, t, info, t0, timings, depth, have_prior)
            view, recheck = searched[2], None
        tc = time.perf_counter()
        res = None
        if searched is not None:  # the model was not visible from the prediction: the search placed the frame
            res, T_est, reason = searched[0], searched[1], None
            name = info["candidate"] = "search"
        if recheck is not None:
            # the memory's re-check: the frame registered against the full border first; when that passes every gate
            # it is the frame's pose and the memory ends (module docstring, "A sparse first model", the memory)
            res_f = self._icp(src, recheck, widen, rot_sigma, extra_coarse=lost > 0)
            T_f = recheck.T_wc @ res_f.T_delta
            passed = self._gate(res_f, T_pred, T_f, widen) is None
            stats["sparse_recheck"] = "passed" if passed else "failed"
            if passed:
                res, T_est, reason, view = res_f, T_f, None, recheck
                self._sparse_exit = True
                stats["sparse_mode_exit"] = True
                info["sparse_model"] = False
                info["raycast_border_mm"] = view.border_mm
        if res is None:
            res = self._icp(src, view, widen, rot_sigma, extra_coarse=lost > 0)
            T_est = view.T_wc @ res.T_delta
            reason = self._gate(res, T_pred, T_est, widen)
        src_res = src  # the points that registered the frame (the slip check registers them again)
        if alt_depth is not None and not used_alt and reason is not None:
            # the frame fails with its input: try the other depth map before losing it
            a = alt()
            src2 = self._source_points(a)
            if len(src2[-1][0]) >= self._min_src:
                res2 = self._icp(src2, view, widen, rot_sigma, extra_coarse=lost > 0)
                T2 = view.T_wc @ res2.T_delta
                if self._gate(res2, T_pred, T2, widen) is None:
                    res, T_est, reason, depth, used_alt = res2, T2, None, a, True
                    src_res = src2
            info["alt_tried"] = True
        elif alt_depth is not None and used_alt and self.detail_mode and reason is not None:
            # detail mode: if the frame fails with the part (a model that hasn't seen this part of
            # it yet), register it with the main input and fuse the part all the same
            m = self._clean_depth(depth_mm)
            src_m = self._source_points(m)
            if len(src_m[-1][0]) >= self._min_src:
                res_m = self._icp(src_m, view, widen, rot_sigma, extra_coarse=lost > 0)
                T_m = view.T_wc @ res_m.T_delta
                if self._gate(res_m, T_pred, T_m, widen) is None:
                    res, T_est, reason = res_m, T_m, None
                    src_res = src_m
            info["main_tried"] = True
        # trigger (b): a frame that failed few_inliers / low_fitness against the full border (after the other depth map,
        # so a frame that registered on the full border before still does), registered again against the small border
        # when the model is young or fragmented (module docstring, "A sparse first model"); kept only when it passes
        # the gates
        tried, again = self._retry_small(src, view, T_pred, widen, rot_sigma, lost > 0, reason)
        if tried is not None:
            if again is not None:
                res, T_est, view = again
                reason = None
                src_res = src
            stats.update(tried)
            info["sparse_model"] = again is not None
            info["raycast_border_mm"] = view.border_mm
            info["model_frames"] = self._model_frames()
        young, again = self._retry_young(src, view, res, T_pred, widen, rot_sigma, lost > 0, reason)
        if young is not None:  # a patchy start (module docstring)
            if again is not None:
                res, T_est, view = again
                reason = None
                src_res = src
            info["young_model"] = young
            info["model_frames"] = self._model_frames()
        # the free-space rule needs the model's look-up: without one for this tracker as a whole (Open3D on a GPU
        # device, or after the look-up failed) the rule is off and re-locks are judged as before it, from the one start
        rule = p.relock_empty_max is not None and self._can_sample()
        # ... and judges a re-lock only while the loss is short (FusionParams.relock_rule_max_lost_s / _lost); past
        # that it stands aside: the re-lock is taken from the one start as without it, the share still reported
        aside = self._rule_aside(lost, t) if rule else None
        if p.relock_empty_max is not None:
            info["relock_rule"] = aside or rule
            if not rule and not self._rule_off_logged:
                log.info("markerless: the free-space relocalisation rule is off: the %s tracking model has no look-up "
                         "%s", self.model_backend, "(it failed)" if self._sample_failed else "on this device")
                self._rule_off_logged = True
        if searched is None and lost and ((rule and aside is None)
                                          or (p.relock_empty_max is None and p.relock_velocity_starts)):
            # a relocalisation: registered from more starts and compared, refused when it puts surfaces where the model
            # has seen empty space or when two places fit alike (module docstring, "A relocalisation it can stand
            # behind")
            te = time.perf_counter()
            # with a picture start the other start is today's own (gyro_reloc / last_good), not the velocity starts:
            # those move the prediction by the velocity since the last good pose, which the picture start holds
            # already; two places that fit alike are still refused
            res, T_est, view, reason, info["relock"] = self._relock_compare(
                src_res, view, res, T_est, reason, T_pred, widen, rot_sigma, t,
                extra_starts=None if T_start is None else [("today", T_today)])
            timings["relock"] = 1e3 * (time.perf_counter() - te)
            info["empty_frac"] = info["relock"].get("empty_frac")
            info["empty_counts"] = info["relock"].get("counts")
            kept = info["relock"].get("kept")
            if kept is not None and kept != "rest":
                name = info["candidate"] = kept  # the start the kept result came from
        elif rule:
            # the same measure on every registered frame while it is on, reported only (module docstring, "How
            # empty_frac is measured")
            te = time.perf_counter()
            info["empty_counts"] = {}
            info["empty_frac"] = self._empty_frac(src_res[-1][0], view, res.T_delta, info["empty_counts"])
            timings["empty_frac"] = 1e3 * (time.perf_counter() - te)
        if (lost and searched is None and p.relock_search_every
                and (reason is not None or lost >= int(p.relock_search_every))):
            # lost for long: a frame the starts above did not register is searched for in the space the jump gate allows
            # (every relock_search_every lost frames with depth), and a re-lock they found is compared with what that
            # search finds (module docstring, "A search after a long loss"; FusionParams.relock_search_every)
            ts = time.perf_counter()
            first = None if reason is not None else (res, T_est, view, src_res)
            searched = self._relock_search(src, T_pred, widen, rot_sigma, t, info, first=first)
            if "relock_search" in info:
                timings["relock_search"] = 1e3 * (time.perf_counter() - ts)
            if searched is not None:
                if searched[0] is not res:  # the search's own result (not the frame's re-lock)
                    src_res = src
                    name = info["candidate"] = "search"
                res, T_est, view, reason = searched
        if reason is None and lost == 0 and p.slip_check_mm is not None and res.trans_axis is not None:
            # a step that slid along the weakly held direction: registered again from other starts (module docstring,
            # "A frame that slides into another fit"; FusionParams.slip_check_mm)
            res, T_est, view, slip = self._slip_check(src_res, view, res, T_est, T_pred, rot_sigma)
            if slip is not None:
                info["slip_check"] = slip
                if slip["kept"] != "first":  # measured at the first result, not the one kept
                    info.pop("empty_frac", None)
                    info.pop("empty_counts", None)
                    timings.pop("empty_frac", None)
        timings["icp"] = 1e3 * (time.perf_counter() - tc)
        info["input"] = "alt" if used_alt else "main"
        D = invert_se3(T_pred) @ T_est
        info.update({
            "fitness": res.fitness, "rmse_mm": res.rmse, "n_inliers": res.n_inliers, "n_points": res.n_points,
            "n_model_px": view.n_valid, "iterations": res.iterations,
            "jump_mm": float(np.linalg.norm(D[:3, 3])), "jump_deg": rotation_angle_deg(D[:3, :3]),
            "min_eig_ratio": res.min_eig_ratio, "degenerate": res.min_eig_ratio < p.degenerate_eig_ratio,
            "weak": res.weak, "trans_strength": res.trans_strength,
        })
        info.update(stats)  # n_model_px: the registered view's pixels; n_full_px / n_small_px: each cast's
        axis_w = None
        if res.trans_axis is not None:
            info["trans_axis"] = [round(float(a), 4) for a in res.trans_axis]
            axis_w = view.T_wc[:3, :3] @ res.trans_axis
        gate_on = p.weak_strength is not None and self.model_backend in p.weak_models
        if p.weak_strength is not None:
            info["weak_gate"] = gate_on  # in force on this frame's model (FusionParams.weak_models)
            if not gate_on and not self._weak_off_logged:
                log.info("markerless: the weak-view gate is off on the %s tracking model (FusionParams.weak_models "
                         "%s)", self.model_backend, ", ".join(p.weak_models) or "none")
                self._weak_off_logged = True
        if (reason is None and gate_on and res.trans_vecs is not None
                and res.trans_strength < p.weak_strength):
            # a view too weak to hold the position, and the pose moved where it holds it weakly (module docstring, "A
            # view too weak to hold the position"; FusionParams.weak_strength)
            # from a picture start: measured from it only when the step's own evidence is strong (start_strong);
            # otherwise from today's own start, as without the picture start
            T_from = T_pred
            if T_start is not None:
                info["picture_start_weak"] = "trusted" if start_strong else "not_trusted"
                if not start_strong:
                    T_from = T_today
            c = (view.T_wc[:3, :3] @ res.trans_vecs).T @ (T_est[:3, 3] - T_from[:3, 3])
            info["weak_jump_mm"] = round(float(np.linalg.norm(c[res.trans_ratios < p.weak_strength])), 3)
            if info["weak_jump_mm"] > p.weak_jump_mm:
                reason = "weak_view"
        if reason is None and lost and self.imu_judge is not None:
            # a re-lock where the IMU does not carry the last poses: refused, the frame stays lost (ohs.track.accel_judge)
            info["imu_judge"] = self.imu_judge.judge(T_est, t)
            if info["imu_judge"]["vote"] == "refuses":
                reason = "imu_disagrees"
        if reason is not None:
            return self._lost_or_reseed(reason, t, info, t0, timings, depth, have_prior)
        weak = None if axis_w is None else (float(res.trans_strength), axis_w)
        ti = time.perf_counter()
        lag = self._fuse_lag()
        if lag or self._pending:
            # the newest frames held out of the model (FusionParams.fuse_lag): fused once the next ones registered
            self._pending.append((np.array(depth, dtype=np.float32, copy=True), T_est.copy()))
            while len(self._pending) > lag:
                self._integrate_cleaned(*self._pending.pop(0))
            info["fuse_lag"] = len(self._pending)
        else:
            self._integrate_cleaned(depth, T_est)
        timings["integrate"] = 1e3 * (time.perf_counter() - ti)
        if lost:
            log.info("markerless: relocalised after %d lost frames (%s, fitness %.2f)", lost, name, res.fitness)
        was, leave = self._sparse_mode, self._sparse_exit
        self._accept(T_est, t, consecutive=(lost == 0), weak=weak)
        full = self._full_border()
        if view.sparse is True and view.border_mm is not None and full is not None and view.border_mm < full:
            self._sparse_frames += 1  # accepted on the small border
            ratio = stats.get("sparse_ratio")  # this frame's own, when both borders were cast
            fragmented = (p.sparse_fragmented_ratio is not None and ratio is not None
                          and ratio < float(p.sparse_fragmented_ratio))
            if p.sparse_recheck_frames and not leave and (was or fragmented):
                # the memory: entered only by a frame whose model is fragmented; the next frames cast the small
                # border first, until a re-check ends it
                self._sparse_mode = True
                if not was:
                    self._sparse_since_check = 0
        if self._sparse_frames:
            info["sparse_frames"] = self._sparse_frames
        if self._guard_mm > 0:  # the velocity guard changed what this frame carries into the next prediction
            info["velocity_guard_mm"] = self._guard_mm
        if self._weak_mm > 0:  # a weakly held jump was not carried into the next prediction (FusionParams.weak_step_*)
            info["weak_step_mm"] = self._weak_mm
        return self._finish(TrackResult(T_est.copy(), True, info), t, t0, timings)

    def register(self, depth_mm: np.ndarray, T_start: np.ndarray, gyro: bool = True) -> tuple[np.ndarray | None, dict]:
        """Register one depth map against the model from ``T_start`` (its rotation held as a gyro rotation when
        ``gyro``), without fusing it or changing the tracker's state: ``(T_wc or None when a gate fails, info)``.
        The scan's start uses it (``ohs.app.pipeline``, "The scan's start").

        It has the sparse rules of :meth:`track` under the same limits (module docstring, "A sparse first model"),
        without the memory (one frame, no run of frames): the start registers its frames again against a model of
        the others, and a frame that :meth:`track` registered against the small border must be judged here as it
        was there, or it would fail and keep the pose it had."""
        p = self.params
        depth = self._clean_depth(depth_mm)
        T_start = np.asarray(T_start, dtype=np.float64)
        src = self._source_points(depth)
        if len(src[-1][0]) < self._min_src:
            return None, {"reason": "bad_depth"}
        view = self._raycast(T_start)
        if view is None or view.n_valid < p.min_model_px:
            return None, {"reason": "model_not_visible"}
        rot_sigma = np.radians(p.gyro_sigma_deg if gyro else p.rot_sigma_deg)
        res = self._icp(src, view, 1.0, rot_sigma, extra_coarse=False)
        T_est = view.T_wc @ res.T_delta
        reason = self._gate(res, T_start, T_est, 1.0)
        sparse = view.sparse
        stats, again = self._retry_small(src, view, T_start, 1.0, rot_sigma, False, reason)
        if stats is not None:
            sparse = again is not None
            if again is not None:
                res, T_est, view = again
                reason = None
        info = {"fitness": res.fitness, "rmse_mm": res.rmse, "n_inliers": res.n_inliers,
                "trans_strength": res.trans_strength, "reason": reason, "n_model_px": view.n_valid,
                "jump_mm": float(np.linalg.norm((invert_se3(T_start) @ T_est)[:3, 3]))}
        if sparse is not None:
            info.update(sparse_model=sparse, raycast_border_mm=view.border_mm)
        if stats is not None:
            info.update(stats)
        return (None if reason is not None else T_est), info

    def rebuild(self, frames: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Forget the model (not the trajectory) and fuse ``frames`` ``[(depth, T_wc), ...]`` into it again."""
        self._pending = []
        self._sparse_mode = self._sparse_exit = False
        self._sparse_since_check = 0
        if self._gpu is not None:
            self._gpu.reset()
        else:
            o3d, o3c = self._o3d, self._o3c
            p = self.params
            self._vbg = o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight"), attr_dtypes=(o3c.float32, o3c.float32), attr_channels=((1), (1)),
                voxel_size=float(p.voxel_mm), block_resolution=int(p.block_resolution),
                block_count=p.initial_block_count(), device=self.device)
            self._frag_room = 0
        self._n_integrated = 0
        for depth, T in frames:
            self._integrate_cleaned(self._clean_depth(depth), np.asarray(T, dtype=np.float64))

    def restart(self, frames: list[tuple[np.ndarray, np.ndarray, float | None]]) -> None:
        """The model and the state as if ``frames`` ``[(depth, T_wc, t), ...]`` (consecutive, the first the
        world's frame) had just been tracked at those poses: the model rebuilt from them, the last pose and the
        step to it carried into the next prediction, the trajectory those poses."""
        self.rebuild([(d, T) for d, T, _ in frames])
        self._initialized = bool(frames)
        self.trajectory = [(float("nan") if t is None else float(t), np.asarray(T, dtype=np.float64).copy(), True)
                           for _, T, t in frames]
        self._frame = len(frames)
        self._v_w = None
        self._last_step = None
        self._T_last = np.eye(4)
        self._t_last = None
        for k, (_, T, t) in enumerate(frames):
            self._accept(np.asarray(T, dtype=np.float64), t, consecutive=None if k == 0 else True)

    def _fuse_lag(self) -> int:
        """How many of the newest tracked frames stay out of the model (``FusionParams.fuse_lag``; module docstring,
        "The newest frame held out of the model"): 0 when off, or with ``fuse_lag_detail_only`` outside detail mode."""
        p = self.params
        if not p.fuse_lag or (p.fuse_lag_detail_only and not self.detail_mode):
            return 0
        return int(p.fuse_lag)

    def flush_pending(self) -> None:
        """Fuse the tracked frames still held out of the model (``FusionParams.fuse_lag``) now."""
        while self._pending:
            self._integrate_cleaned(*self._pending.pop(0))

    def _gate(self, res: _IcpOutput, T_pred: np.ndarray, T_est: np.ndarray, widen: float,
              min_inliers: int | None = None) -> str | None:
        """Failure reason of an ICP result, or ``None`` if it is acceptable. ``min_inliers``: at most the setting's."""
        p = self.params
        if not res.ok_numeric or not np.all(np.isfinite(T_est)):
            return "diverged"
        if res.n_inliers < (p.min_inliers if min_inliers is None else min(int(min_inliers), p.min_inliers)):
            return "few_inliers"
        if res.fitness < p.min_fitness:
            return "low_fitness"
        if res.rmse > p.max_rmse_mm:
            return "high_rmse"
        D = invert_se3(T_pred) @ T_est
        if np.linalg.norm(D[:3, 3]) > p.max_jump_mm * widen or rotation_angle_deg(D[:3, :3]) > p.max_jump_deg * widen:
            return "jump"
        return None

    def _slip_check(self, src: list[tuple[np.ndarray, np.ndarray]], view: _ModelView, res: _IcpOutput,
                    T_est: np.ndarray, T_pred: np.ndarray,
                    rot_sigma: float) -> tuple[_IcpOutput, np.ndarray, _ModelView, dict | None]:
        """``FusionParams.slip_check_mm`` (module docstring, "A frame that slides into another fit"): when the frame's
        step along its weakest translation leaves the prediction by more than the limit, the frame is registered again
        from ``slip_starts`` and the result the model agrees with best (:meth:`_agreement`) is kept, if it beats the
        first by more than ``slip_margin``. Returns ``(res, T_est, its view, what was done or None)``."""
        p = self.params
        axis_w = view.T_wc[:3, :3] @ res.trans_axis
        along = float((T_est[:3, 3] - T_pred[:3, 3]) @ axis_w)
        if not abs(along) > p.slip_check_mm:
            return res, T_est, view, None
        cands = [("first", res, T_est, view)]
        for name in p.slip_starts:
            if name == "rest":  # where the frame is without the carried step, turned by the gyro (as the prediction)
                T_s = self._T_last.copy()
                T_s[:3, :3] = T_pred[:3, :3]
                skip = 0
            else:  # "fine": the prediction, without the coarsest level (its wide gates are what slides)
                T_s, skip = T_pred, 1
            v = self._raycast(T_s, border_mm=view.border_mm)  # every candidate cast with the first view's border
            if v is None or v.n_valid < p.min_model_px:
                continue
            r = self._icp(src, v, 1.0, rot_sigma, extra_coarse=False, skip_coarse=skip)
            T = v.T_wc @ r.T_delta
            if r.trans_axis is not None and self._gate(r, T_pred, T, 1.0) is None:
                cands.append((name, r, T, v))
        costs = [self._agreement(src[-1], T, view.border_mm) for _, _, T, _ in cands]
        best = int(np.argmin(costs))
        keep = best if costs[best] < costs[0] - p.slip_margin else 0
        name, r, T, v = cands[keep]
        out = {"along_mm": round(along, 3), "kept": name,
               "costs": {c[0]: round(float(x), 4) for c, x in zip(cands, costs)},
               "moved_mm": round(float(np.linalg.norm(T[:3, 3] - T_est[:3, 3])), 3)}
        if keep:
            log.debug("markerless frame %d: slid %.1f mm along its weak direction; kept the %s start's result "
                      "(%.2f mm away)", self._frame, along, name, out["moved_mm"])
        return r, T, v, out

    def _agreement(self, src_fine: tuple[np.ndarray, np.ndarray], T_wc: np.ndarray,
                   border_mm: float | None = None) -> float:
        """How well the model agrees with the frame's finest-level points at ``T_wc`` (lower is better): the mean
        point-to-plane residual squared, truncated at the finest correspondence distance, over all the points, a
        point without a model point within that distance (or with a normal too different) counted at the cap. The
        model is ray cast at ``T_wc`` itself, with the border rule ``border_mm`` (the first result's view's; ``None``: the
        model's own rule), without the second cast, so results from different starts are judged alike."""
        p = self.params
        P, Ns = src_fine
        cap2 = float(p.icp_max_dist_mm[-1]) ** 2
        n = len(P)
        v = self._raycast(T_wc, border_mm=border_mm)
        if v is None or n == 0:
            return float("inf")
        K = v.K
        w, h = v.size
        z = P[:, 2]
        zs = np.where(z > 1e-6, z, 1.0)
        u = np.rint(K[0, 0] * P[:, 0] / zs + K[0, 1] * P[:, 1] / zs + K[0, 2]).astype(np.int64)
        vv = np.rint(K[1, 1] * P[:, 1] / zs + K[1, 2]).astype(np.int64)
        sel = np.flatnonzero((z > 1e-6) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h))
        pix = vv[sel] * w + u[sel]
        ok = v.valid[pix]
        sel, pix = sel[ok], pix[ok]
        Vt, Nt = v.at(pix)
        diff = P[sel] - Vt
        good = (np.einsum("ij,ij->i", diff, diff) < cap2) & (np.einsum("ij,ij->i", Ns[sel], Nt) > p.normal_cos)
        r = np.einsum("ij,ij->i", diff[good], Nt[good])
        return float(np.minimum(r * r, cap2).sum() + (n - len(r)) * cap2) / n

    # ------------------------------------------------------------------ relocalisation (FusionParams.relock_*)
    def _relock_starts(self, T_pred: np.ndarray, t: float | None) -> list[tuple[str, np.ndarray]]:
        """The extra starts of a relocalisation (``FusionParams.relock_velocity_starts``): the prediction ("rest", the
        last good pose turned by the gyro) moved by each fraction of the last good velocity carried through the time
        since that pose, ``v * tau * (1 - exp(-dt / tau))`` (``relock_velocity_tau_s``; 0: ``v * dt``), ``v`` at most
        :data:`VELOCITY_MAX_SPEED`. None without a velocity (the last good frame relocalised or started the scan, no
        frame times), and none closer than :data:`RELOCK_MIN_OFFSET_MM` to the prediction."""
        p = self.params
        if not p.relock_velocity_starts or self._last_step is None or t is None or self._t_last is None:
            return []
        R_s, t_s, dt_s = self._last_step
        dt = float(t) - float(self._t_last)
        if not dt_s or not dt_s > 0 or not dt > 0:
            return []
        v = (self._T_last[:3, :3] @ R_s.T) @ np.asarray(t_s, dtype=np.float64) / float(dt_s)  # world, mm/s
        speed = float(np.linalg.norm(v))
        if speed > VELOCITY_MAX_SPEED:
            v = v * (VELOCITY_MAX_SPEED / speed)
        tau = float(p.relock_velocity_tau_s)
        carry = tau * (1.0 - np.exp(-dt / tau)) if tau > 0 else dt  # seconds of the velocity carried
        out = []
        for f in p.relock_velocity_starts:
            d = float(f) * carry * v
            if float(np.linalg.norm(d)) < RELOCK_MIN_OFFSET_MM:
                continue
            T = np.array(T_pred, dtype=np.float64, copy=True)
            T[:3, 3] += d
            out.append((f"velocity_{float(f):g}", T))
        return out

    def _rule_aside(self, lost: int, t: float | None) -> str | None:
        """Why the free-space rule does not judge this frame's re-lock ("not judged: lost 5.12 s", or "... lost 51
        frames" when the frame or the last good one has no time), or None while it does: the loss is longer than
        ``relock_rule_max_lost_s`` (``relock_rule_max_lost`` without times; None: no limit)."""
        p = self.params
        if not lost:
            return None
        if p.relock_rule_max_lost_s is not None and t is not None and self._t_last is not None:
            lost_s = float(t) - float(self._t_last)
            return f"not judged: lost {lost_s:.2f} s" if lost_s > p.relock_rule_max_lost_s else None
        if p.relock_rule_max_lost is not None and lost > p.relock_rule_max_lost:
            return f"not judged: lost {lost} frames"
        return None

    def _relock_compare(self, src: list[tuple[np.ndarray, np.ndarray]], view: _ModelView, res: _IcpOutput,
                        T_est: np.ndarray, reason: str | None, T_pred: np.ndarray, widen: float, rot_sigma: float,
                        t: float | None,
                        extra_starts: list | None = None) -> tuple[_IcpOutput, np.ndarray, _ModelView, str | None, dict]:
        """A relocalisation (module docstring, "A relocalisation it can stand behind"): the frame's registration from
        the prediction (``res``, ``T_est``, ``reason``: what :meth:`track` found) and from each extra start
        (:meth:`_relock_starts`; each cast with the first view's border, gated from its own start and from the
        prediction with the same widening) compared, each with its :meth:`_empty_frac`. Clear: passes every gate and
        the free-space test (``relock_empty_max``; None: no test). Among the clear results, those within
        ``relock_equal_empty`` of the lowest ``empty_frac`` are equals and the highest fitness among them is kept.
        Refused: "relock_contradicts" when results pass the gates but none is clear and some was measured,
        "relock_unjudged" when none of them could be measured, "relock_unsure" when another equal is a different pose
        (``relock_agree_mm``, :data:`RELOCK_AGREE_DEG`) with a fitness within ``relock_unsure_fitness`` of the kept
        one's. Returns ``(res, T_est, view, reason, info["relock"])``; with no result that passes the gates, the
        first one's. ``extra_starts`` (a frame with the picture start): ``[(name, start pose)]`` in place of the
        velocity starts (today's own start), each only when :data:`RELOCK_MIN_OFFSET_MM` or more from the prediction."""
        p = self.params
        # (start name, start pose, ICP result, pose, view, gate reason, empty_frac); each measured before the next cast
        n0: dict = {}
        ef0 = self._empty_frac(src[-1][0], view, res.T_delta, n0)
        cands: list[tuple[str, np.ndarray, _IcpOutput | None, np.ndarray | None, _ModelView | None, str | None,
                          float | None, dict]] = [("rest", T_pred, res, T_est, view, reason, ef0, n0)]
        last = view
        if extra_starts is None:
            starts = self._relock_starts(T_pred, t)
        else:
            starts = [(n, np.asarray(T_s, dtype=np.float64)) for n, T_s in extra_starts
                      if float(np.linalg.norm(np.asarray(T_s)[:3, 3] - T_pred[:3, 3])) >= RELOCK_MIN_OFFSET_MM]
        for name, T_s in starts:
            if last.maps is not None:  # a GPU view lives in the staging buffer, which the next cast overwrites
                last.maps = last.maps.copy()
            v = self._raycast(T_s, border_mm=view.border_mm)
            if v is None or v.n_valid < p.min_model_px:
                cands.append((name, T_s, None, None, None, "model_not_visible", None, {}))
                continue
            last = v
            r = self._icp(src, v, widen, rot_sigma, extra_coarse=True)
            T = v.T_wc @ r.T_delta
            # gated from its own start and from the prediction: no start carries a result past the prediction's gate
            why = self._gate(r, T_s, T, widen) or self._gate(r, T_pred, T, widen)
            n_c: dict = {}
            cands.append((name, T_s, r, T, v, why, self._empty_frac(src[-1][0], v, r.T_delta, n_c), n_c))
        out: dict[str, Any] = {"candidates": []}
        for name, T_s, r, T, _, why, ef, n_c in cands:
            c: dict[str, Any] = {"start": name, "reason": why, "empty_frac": ef, **n_c,
                                 "start_mm": round(float(np.linalg.norm(T_s[:3, 3] - T_pred[:3, 3])), 2)}
            if r is not None and T is not None and np.all(np.isfinite(T)):
                c.update(fitness=round(float(r.fitness), 4), rmse_mm=round(float(r.rmse), 4),
                         moved_mm=round(float(np.linalg.norm(T[:3, 3] - T_s[:3, 3])), 2))
            out["candidates"].append(c)
        passed = [c for c in cands if c[5] is None]
        if not passed:
            out["empty_frac"], out["counts"] = ef0, n0
            return res, T_est, view, reason, out
        lim = p.relock_empty_max
        why = None
        if lim is None:
            clear = passed
        else:
            clear = [c for c in passed if c[6] is not None and c[6] <= lim]
        if clear:
            low = min(1.0 if c[6] is None else c[6] for c in clear)
            equals = [c for c in clear if (1.0 if c[6] is None else c[6]) <= low + p.relock_equal_empty]
            best = max(equals, key=lambda c: c[2].fitness)
            rivals = [c[0] for c in equals if c is not best and self._relock_apart(c[3], best[3])
                      and best[2].fitness - c[2].fitness <= p.relock_unsure_fitness]
            out["equals"] = [c[0] for c in equals]
            if rivals:
                why = "relock_unsure"
                out["rivals"] = rivals
        else:
            measured = [c for c in passed if c[6] is not None]
            why = "relock_contradicts" if measured else "relock_unjudged"
            best = min(measured, key=lambda c: c[6]) if measured else passed[0]
        name, _, r, T, v, _, ef, n_c = best
        out.update(kept=name, empty_frac=ef, counts=n_c)
        if why is not None:
            log.info("markerless frame %d: relocalisation from %s refused (%s): %s of the points in space the model "
                     "saw empty, fitness %.2f", self._frame, name, why, "?" if ef is None else f"{100 * ef:.1f} %",
                     r.fitness)
        return r, T, v, why, out

    # ------------------------------------------------------------------ a search after a long loss (relock_search_every)
    def _search_allowed(self, lost: int, t: float | None = None) -> bool:
        """A full search may run on this frame (``lost`` frames lost before it, at time ``t``): the loss has lasted
        ``FusionParams.relock_search_every`` frames, none ran in the last ``relock_search_every`` lost frames, and,
        when the last one scored too little to register anything after :data:`RELOCK_SEARCH_QUIET_AFTER_S` of loss,
        :data:`RELOCK_SEARCH_QUIET_S` has passed since it."""
        every = self.params.relock_search_every
        if not (bool(every) and lost >= int(every) and (self._search_at is None or lost - self._search_at >= int(every))):
            return False
        q = self._search_quiet_t
        return q is None or t is None or float(t) - q >= RELOCK_SEARCH_QUIET_S - 1e-9

    def _search_turn_deg(self, lost: int, lost_s: float | None) -> float:
        """How far the gyro's rotation can have drifted over this loss (deg): three sigmas of the tracker's own drift
        model (``gyro_sigma_deg`` per frame, a random walk), a residual bias of :data:`RELOCK_TURN_BIAS_DPS` over the
        seconds lost, and a scale error of :data:`RELOCK_TURN_SCALE` of the angle turned while lost; at least
        :data:`RELOCK_TURN_MIN_DEG`, at most :data:`RELOCK_TURN_MAX_DEG`."""
        d = (3.0 * float(self.params.gyro_sigma_deg) * np.sqrt(lost + 1.0)
             + RELOCK_TURN_BIAS_DPS * (lost_s or 0.0) + RELOCK_TURN_SCALE * self._loss_turn_deg)
        return float(min(RELOCK_TURN_MAX_DEG, max(RELOCK_TURN_MIN_DEG, d)))

    def _search_fit_floor(self) -> float:
        """The least fitness a place the search finds may have: :data:`RELOCK_SEARCH_FIT_SHARE` of the median fitness
        of the last :data:`RELOCK_SEARCH_FIT_FRAMES` tracked frames (0 before any). On the simulated blind stretch the
        true places fitted 0.58 to 0.64 where the tracked frames' median was 0.75 to 0.78 (0.75 to 0.82 of it: the
        floor at 0.5 leaves 0.2 to 0.3 of the median under them); the places the rival test now refuses fitted 0.39 to
        0.42 (0.6 of the median was the floor while a lone search could still take one)."""
        return RELOCK_SEARCH_FIT_SHARE * float(np.median(self._fit_hist)) if self._fit_hist else 0.0

    def _search_surface(self) -> np.ndarray | None:
        """World points (mm) of the model's surface the search scores against, made once per loss: the ray casts at up
        to :data:`RELOCK_SEARCH_VIEWS` of the last good poses (the last one first, then back along the trajectory, each
        at least :data:`RELOCK_SEARCH_VIEW_APART_MM` from those taken). A cast with ``border_mm=0.0`` keeps every pixel
        the model shows (no border rule)."""
        key = (len(self.trajectory) - self._n_lost, self._n_integrated)
        if self._search_cache is not None and self._search_cache[0] == key:
            return self._search_cache[1]
        poses = [self._T_last]
        for tt, T, ok in reversed(self.trajectory):
            if len(poses) >= RELOCK_SEARCH_VIEWS:
                break
            if ok and min(float(np.linalg.norm(T[:3, 3] - q[:3, 3])) for q in poses) >= RELOCK_SEARCH_VIEW_APART_MM:
                poses.append(T)
        pts = []
        for T in poses:
            v = self._raycast(T, border_mm=0.0)
            if v is None or v.n_valid == 0:
                continue
            V = v.V[v.valid]
            pts.append(V @ v.T_wc[:3, :3].T + v.T_wc[:3, 3])
        X = np.concatenate(pts) if pts else None
        self._search_cache = (key, X)
        self._search_cells_kept = {}  # its cells, made when first scored (_search_cells)
        return X

    @staticmethod
    def _grid_keys(g: np.ndarray) -> np.ndarray:
        g = g + (1 << 20)
        return (g[..., 0] << 42) | (g[..., 1] << 21) | g[..., 2]

    @classmethod
    def _cell_keys(cls, X: np.ndarray, cell: float) -> np.ndarray:
        return cls._grid_keys(np.floor(X / cell).astype(np.int64))

    def _search_cells(self, X: np.ndarray, cell: float) -> np.ndarray:
        """The sorted keys of the cells of ``cell`` mm that hold some of ``X`` or neighbour one (kept per surface)."""
        got = self._search_cells_kept.get(cell)
        if got is not None:
            return got
        k = np.unique(self._cell_keys(X, cell))
        m = (1 << 21) - 1
        g = np.stack([(k >> 42) & m, (k >> 21) & m, k & m], -1) - (1 << 20)
        d = np.array([[i, j, kk] for i in (-1, 0, 1) for j in (-1, 0, 1) for kk in (-1, 0, 1)], dtype=np.int64)
        occ = np.unique(self._grid_keys((g[None, :, :] + d[:, None, :]).reshape(-1, 3)))
        self._search_cells_kept[cell] = occ
        return occ

    def _search_scores(self, X: np.ndarray, P_w: np.ndarray, offsets: np.ndarray, cell: float) -> np.ndarray:
        """For each offset (M,3 mm, world), the share of the frame's points ``P_w`` (world, at the prediction) moved by
        it whose cell of ``cell`` mm, or a neighbouring one, holds some of the model's surface ``X``."""
        occ = self._search_cells(X, cell)
        out = np.empty(len(offsets))
        for a in range(0, len(offsets), 256):
            keys = self._cell_keys(P_w[None, :, :] + offsets[a:a + 256, None, :], cell)
            i = np.minimum(np.searchsorted(occ, keys), len(occ) - 1)
            out[a:a + 256] = (occ[i] == keys).mean(axis=1)
        return out

    @staticmethod
    def _best_first(scores: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """The order of ``offsets`` by score, best first; equal scores nearest the prediction (the smallest offset)
        first, then by the offset itself (a fixed order)."""
        o = np.round(offsets, 6)
        return np.lexsort((o[:, 2], o[:, 1], o[:, 0], np.linalg.norm(offsets, axis=1), -scores))

    def _search_seeds(self, X: np.ndarray, P_w: np.ndarray,
                      reach: float) -> tuple[list[tuple[float, np.ndarray]], int, float]:
        """The search's starts (offsets of the prediction's position, world mm) and how many offsets were scored: the
        offsets on a grid within ``reach`` scored (:data:`RELOCK_SEARCH_ROUNDS`, first round), their peaks taken over the
        whole reach (each at least :data:`RELOCK_SEARCH_SEED_APART_MM` from a better one, scoring at least
        :data:`RELOCK_SEARCH_SEED_FLOOR` of the best), each refined on the finer grid round it, and of those the best
        :data:`RELOCK_SEARCH_TRIES` more than ``relock_agree_mm`` apart; and the best first-round score. No starts when
        that is under :data:`RELOCK_SEARCH_SCORE_MIN` (no part of the model within reach)."""
        p = self.params
        g, cell, keep = RELOCK_SEARCH_ROUNDS[0]
        n = int(np.floor(reach / g))
        ax = g * np.arange(-n, n + 1, dtype=np.float64)
        O = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        O = O[np.linalg.norm(O, axis=1) <= reach + 1e-9]
        s = self._search_scores(X, P_w, O, cell)
        top = float(s.max()) if len(s) else 0.0
        if top < RELOCK_SEARCH_SCORE_MIN:
            return [], len(O), top
        seeds: list[np.ndarray] = []
        floor = RELOCK_SEARCH_SEED_FLOOR * float(s.max()) if len(s) else 0.0
        for i in self._best_first(s, O):
            if len(seeds) >= keep or s[i] < floor or s[i] <= 0:
                break
            if all(float(np.linalg.norm(O[i] - q)) >= RELOCK_SEARCH_SEED_APART_MM for q in seeds):
                seeds.append(O[i])
        cands: list[tuple[float, np.ndarray]] = []
        for g2, cell2, keep2 in RELOCK_SEARCH_ROUNDS[1:]:
            m = int(np.ceil(0.5 * g / g2))
            ax2 = g2 * np.arange(-m, m + 1, dtype=np.float64)
            D = np.stack(np.meshgrid(ax2, ax2, ax2, indexing="ij"), -1).reshape(-1, 3)
            for o in seeds:
                Q = o + D
                Q = Q[np.linalg.norm(Q, axis=1) <= reach + 1e-9]
                if not len(Q):
                    continue
                s2 = self._search_scores(X, P_w, Q, cell2)
                cands += [(float(s2[i]), Q[i]) for i in self._best_first(s2, Q)[:keep2]]
        cands.sort(key=lambda c: (-c[0], float(np.linalg.norm(c[1]))))
        starts: list[tuple[float, np.ndarray]] = []
        for sc, o in cands:
            if len(starts) >= RELOCK_SEARCH_TRIES:
                break
            if all(float(np.linalg.norm(o - q)) > p.relock_agree_mm for _, q in starts):
                starts.append((sc, o))
        return starts, len(O), top

    def _register_from(self, src: list[tuple[np.ndarray, np.ndarray]], T_s: np.ndarray, T_pred: np.ndarray,
                       widen: float, rot_sigma: float, c: dict) -> tuple[dict, Any, Any, Any]:
        """``src`` registered from the start ``T_s`` as a relocalisation is (cast with the model's own border, ICP with
        the extra coarse level, gated from its own start and from the prediction), ``c`` filled with what it gave
        (``reason``; ``fitness``, ``n_inliers``, ``moved_mm``; ``empty_frac`` when it passed). Returns ``(c, res,
        T_est, view)`` (None, None, None when the model is not visible from the start)."""
        p = self.params
        v = self._raycast(T_s)
        if v is None or v.n_valid < p.min_model_px:
            c["reason"] = "model_not_visible"
            return c, None, None, None
        r = self._icp(src, v, widen, rot_sigma, extra_coarse=True)
        T = v.T_wc @ r.T_delta
        c["reason"] = self._gate(r, T_s, T, widen) or self._gate(r, T_pred, T, widen)
        if np.all(np.isfinite(T)):
            c.update(fitness=round(float(r.fitness), 4), n_inliers=int(r.n_inliers),
                     moved_mm=round(float(np.linalg.norm(T[:3, 3] - T_s[:3, 3])), 2))
        if c["reason"] is None:
            c["empty_frac"] = self._empty_frac(src[-1][0], v, r.T_delta)
            if v.maps is not None:  # a GPU view lives in the staging buffer, which the next cast overwrites
                v.maps = v.maps.copy()
        return c, r, T, v

    @staticmethod
    def _turned(T: np.ndarray, pivot: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
        """The pose ``T`` turned by ``deg`` about ``axis`` (world, unit) through the world point ``pivot``."""
        R = so3_exp(np.radians(deg) * axis)
        out = np.array(T, dtype=np.float64, copy=True)
        out[:3, :3] = R @ T[:3, :3]
        out[:3, 3] = R @ (T[:3, 3] - pivot) + pivot
        return out

    def _search_out(self, info: dict) -> dict[str, Any]:
        out: dict[str, Any] = {}
        info["relock_search"] = out
        return out

    def _relock_search(self, src: list[tuple[np.ndarray, np.ndarray]], T_pred: np.ndarray, widen: float,
                       rot_sigma: float, t: float | None, info: dict,
                       first: tuple | None = None) -> tuple[_IcpOutput, np.ndarray, _ModelView, str | None] | None:
        """A search after a long loss (module docstring). ``first``: the re-lock the frame's own starts found (``(res,
        T_est, view, points)``, the points that registered it); None: the frame's own starts failed. A place is taken
        only after :data:`RELOCK_SEARCH_CONFIRM` frames in a row found it with no rival: the frame of a full search
        (:meth:`_search_full`, at most one in ``relock_search_every`` lost frames) and the re-checks of the frames after
        it (:meth:`_search_recheck`). After ``relock_search_every`` lost frames a re-lock from the frame's own start is
        never taken by itself: it is one of the results of a search or a re-check, else the frame is refused
        ("relock_unsure"). Returns ``(res, T_est, view, None)`` of the place taken, ``(.., reason)`` when the frame is
        refused ("relock_unsure", "relock_contradicts"), or None: nothing decided (the frame as without the search).
        What was done is ``info["relock_search"]``. Off (None) without the model's look-up: the free-space test is part
        of the proof."""
        p = self.params
        every = int(p.relock_search_every or 0)
        lost = int(info.get("lost_frames") or 0)
        if not every:
            return None
        cand = self._candidate
        if cand is not None and lost - cand["lost"] != 1:  # the re-checks run on frames in a row
            self._candidate = cand = None
        if cand is None and not self._search_allowed(lost, t):
            if first is not None and lost >= every:
                out = self._search_out(info)
                out["why"] = "between searches"
                self.search_counts["between"] += 1
                return first[0], first[1], first[2], "relock_unsure"
            return None
        if first is not None and first[2].maps is not None:  # a GPU view: the search's casts overwrite its buffer
            first[2].maps = first[2].maps.copy()
        out = self._search_out(info)
        if not self._can_sample():
            out["why"] = "no look-up"
            self._candidate = None
            if not self._search_off_logged:
                log.info("markerless: the search after a long loss is off: the %s tracking model has no look-up",
                         self.model_backend)
                self._search_off_logged = True
            return None
        if cand is not None:
            return self._search_recheck(src, T_pred, widen, rot_sigma, t, info, out, first, cand)
        return self._search_full(src, T_pred, widen, rot_sigma, t, info, out, first)

    def _search_own(self, first: tuple) -> tuple[dict, Any, Any, Any]:
        """The frame's own re-lock as one of the results (``offset_mm`` "own start")."""
        r0, T0, v0, src0 = first
        c0: dict[str, Any] = {"offset_mm": "own start", "reason": None, "fitness": round(float(r0.fitness), 4),
                              "n_inliers": int(r0.n_inliers),
                              "empty_frac": self._empty_frac(src0[-1][0], v0, r0.T_delta)}
        return c0, r0, T0, v0

    def _search_margin(self) -> float:
        """How much less a clear place may fit than the best one and still be its rival."""
        return max(float(self.params.relock_unsure_fitness), RELOCK_SEARCH_RIVAL_FITNESS)

    def _search_clear(self, x: tuple) -> bool:
        lim = RELOCK_SEARCH_EMPTY_MAX if self.params.relock_empty_max is None else float(self.params.relock_empty_max)
        return x[0].get("empty_frac") is not None and x[0]["empty_frac"] <= lim

    def _search_rivals(self, best: tuple, passed: list[tuple], src: list[tuple[np.ndarray, np.ndarray]],
                       T_pred: np.ndarray, widen: float, rot_sigma: float, turn_sigma: float) -> list[tuple]:
        """The results that passed clear at a different place from ``best`` with a fitness within
        :meth:`_search_margin` of it (or above it), each a place of its own: registered once more from where it ended
        (with the prior it was registered with: ``turn_sigma`` for a turned start) it passes again, still clear, still
        at a different place from ``best`` and still within the margin (a registration that stopped on its way back to
        ``best``, as a turned start can on a part with one weakly held turn, is no rival). A place in space the model
        saw empty is no rival (it is no place). The first rival ends the test (one refuses)."""
        margin = self._search_margin()
        for x in passed:
            if x is best or not self._search_clear(x) or not self._relock_apart(x[2], best[2]) \
                    or best[1].fitness - x[1].fitness > margin:
                continue
            if x[0].get("offset_mm") == "own start":  # the frame's own re-lock: registered as today, taken as it is
                return [x]
            c2: dict[str, Any] = {}
            sig = turn_sigma if x[0].get("turned") else rot_sigma
            c2, r2, T2, v2 = self._register_from(src, x[2], T_pred, widen, sig, c2)
            x[0]["again"] = {k: c2.get(k) for k in ("reason", "fitness", "moved_mm")}
            if (c2["reason"] is None and self._search_clear((c2,)) and self._relock_apart(T2, best[2])
                    and best[1].fitness - r2.fitness <= margin):
                return [x]
        return []

    def _remember(self, T_ref: np.ndarray, places: list[tuple]) -> None:
        """Keep, for the rest of this loss, every clear place of ``places`` at a different pose from ``T_ref`` (the
        place it was found beside) as the world move from ``T_ref`` to it, and the move back: on a repeating shape
        that move is the shape's own (one pitch along, one pitch turned), the same whichever copy the scanner is over
        and however the hand moved since. At most :data:`RELOCK_SEARCH_MEMORY`, the newest kept."""
        for x in places:
            if x[2] is None or not self._search_clear(x) or not self._relock_apart(x[2], T_ref):
                continue
            G = x[2] @ invert_se3(T_ref)
            for H in (G, invert_se3(G)):
                if all(self._relock_apart(H @ T_ref, A @ T_ref) for A in self._alts):
                    self._alts.append(H)
        del self._alts[:-RELOCK_SEARCH_MEMORY]

    def _register_alts(self, src: list[tuple[np.ndarray, np.ndarray]], T: np.ndarray, have: list[tuple],
                       T_pred: np.ndarray, widen: float, rot_sigma: float, turn_sigma: float) -> list[tuple]:
        """The remembered places (:meth:`_remember`) moved as the place ``T`` is, each registered (``offset_mm``
        "remembered"), but for those a result in ``have`` already lies at."""
        got = []
        for G in self._alts:
            T_s = G @ T
            if any(not self._relock_apart(T_s, x[2]) for x in have if x[2] is not None):
                continue
            turned = rotation_angle_deg(G[:3, :3]) > RELOCK_AGREE_DEG
            c: dict[str, Any] = {"offset_mm": "remembered", **({"turned": True} if turned else {})}
            got.append(self._register_from(src, T_s, T_pred, widen, turn_sigma if turned else rot_sigma, c))
        return got

    def _search_full(self, src: list[tuple[np.ndarray, np.ndarray]], T_pred: np.ndarray, widen: float,
                     rot_sigma: float, t: float | None, info: dict, out: dict,
                     first: tuple | None) -> tuple[_IcpOutput, np.ndarray, _ModelView, str | None] | None:
        """A full search (:meth:`_relock_search`): the offsets of the prediction's position within the reach scored
        against the model's surface, the starts taken from the peaks over the whole reach (:meth:`_search_seeds`) and
        registered; with ``first``, one of the results. A result that passes is clear when its share of points in space
        the model saw empty is at most ``relock_empty_max`` (else :data:`RELOCK_SEARCH_EMPTY_MAX`). The clear one with
        the highest fitness is the place unless another result passed at a different place with a fitness within
        ``relock_unsure_fitness``, among the starts and among the place turned both ways about each of the camera's
        axes by what the gyro can have drifted (:meth:`_search_turn_deg`; through the middle of the frame's points). A
        place with no rival becomes the candidate the next frames re-check (:meth:`_search_recheck`)."""
        p = self.params
        lost = int(info.get("lost_frames") or 0)
        self._search_at = lost
        self.search_counts["searches"] += 1
        te = time.perf_counter()
        lost_s = None if (t is None or self._t_last is None) else max(0.0, float(t) - float(self._t_last))
        reach = float(p.max_jump_mm * widen)
        if lost_s is not None:
            reach = min(reach, 20.0 + RELOCK_SEARCH_SPEED * lost_s)
        out["reach_mm"] = round(reach, 1)
        X = self._search_surface()
        P = src[0][0]
        if X is None or len(X) == 0 or len(P) == 0:
            out["why"] = "nothing to score"
            return None if first is None else (first[0], first[1], first[2], "relock_unsure")
        P = P[np.linspace(0, len(P) - 1, min(len(P), RELOCK_SEARCH_POINTS)).astype(np.int64)]
        P_w = P @ T_pred[:3, :3].T + T_pred[:3, 3]
        starts, n_scored, top = self._search_seeds(X, P_w, reach)
        out["offsets"] = n_scored
        out["score"] = round(top, 3)
        if top < RELOCK_SEARCH_SCORE_MIN:  # no part of the model within reach: nothing registered
            out["ms"] = round(1e3 * (time.perf_counter() - te), 1)
            out["why"] = "low score"
            if t is not None and lost_s is not None and lost_s >= RELOCK_SEARCH_QUIET_AFTER_S:
                self._search_quiet_t = float(t)  # the next search a second later (_search_allowed)
            return None if first is None else (first[0], first[1], first[2], "relock_unsure")
        self._search_quiet_t = None
        tried = []
        for sc, o in starts:
            T_s = np.array(T_pred, dtype=np.float64, copy=True)
            T_s[:3, 3] += o
            c: dict[str, Any] = {"offset_mm": [round(float(x), 1) for x in o], "score": round(sc, 3)}
            tried.append(self._register_from(src, T_s, T_pred, widen, rot_sigma, c))
        if first is not None:  # the frame's own re-lock, one of the results (index 0)
            tried.insert(0, self._search_own(first))
        lim = RELOCK_SEARCH_EMPTY_MAX if p.relock_empty_max is None else float(p.relock_empty_max)
        passed = [x for x in tried if x[0]["reason"] is None]
        clear = [x for x in passed if x[0]["empty_frac"] is not None and x[0]["empty_frac"] <= lim]
        if not clear:
            out["tried"] = [c for c, _, _, _ in tried]
            out["ms"] = round(1e3 * (time.perf_counter() - te), 1)
            out["why"] = ("relock_contradicts" if passed else "no start registered")
            if passed:
                self.search_counts["contradicts"] += 1
                log.info("markerless frame %d: the search after %d lost frames refused a place (relock_contradicts): "
                         "%s of the points in space the model saw empty", self._frame, lost,
                         ", ".join("?" if x[0]["empty_frac"] is None else f"{100 * x[0]['empty_frac']:.1f} %"
                                   for x in passed))
                x = min(passed, key=lambda y: 1.0 if y[0]["empty_frac"] is None else y[0]["empty_frac"])
                return x[1], x[2], x[3], "relock_contradicts"
            if self.search_counts["searches"] == 1 or self.search_counts["searches"] % 30 == 0:
                log.info("markerless frame %d: lost %d frames: searched %d starts within %.0f mm, none registered",
                         self._frame, lost, n_scored, reach)
            return None
        best = max(clear, key=lambda x: x[1].fitness)
        if first is not None and tried[0] in clear and not self._relock_apart(tried[0][2], best[2]):
            best = tried[0]  # the search agrees with the frame's own re-lock: that one
        self._remember(best[2], clear)
        floor = self._search_fit_floor()
        out["fit_floor"] = round(floor, 3)
        if best[1].fitness < floor:  # too weak a fit to stand behind: nothing taken, the loss goes on
            out["tried"] = [c for c, _, _, _ in tried]
            out["ms"] = round(1e3 * (time.perf_counter() - te), 1)
            out["why"] = "weak fit"
            c, r, T, v = best
            return r, T, v, "relock_unsure"
        turn = self._search_turn_deg(lost, lost_s)
        out["turn_deg"] = round(turn, 2)
        turn_sigma = max(float(rot_sigma), np.radians(turn))
        # the places earlier searches and re-checks of this loss found, moved as the place is: registered again here
        remembered = self._register_alts(src, best[2], passed, T_pred, widen, rot_sigma, turn_sigma)
        tried += remembered
        passed += [x for x in remembered if x[0]["reason"] is None]
        self._remember(best[2], remembered)
        rivals = self._search_rivals(best, passed, src, T_pred, widen, rot_sigma, turn_sigma)
        turned = []
        if not rivals:  # the place turned both ways about each camera axis by what the gyro can have drifted
            c, r, T, v = best
            pv = src[0][0]
            pivot = (pv @ T[:3, :3].T + T[:3, 3]).mean(axis=0) if len(pv) else T[:3, 3]
            for i in range(3):
                for sgn in (1.0, -1.0):
                    T_s = self._turned(T, pivot, T[:3, i], sgn * turn)
                    ct: dict[str, Any] = {"offset_mm": "turned", "turned": True, "axis": "xyz"[i],
                                          "deg": round(sgn * turn, 2)}
                    turned.append(self._register_from(src, T_s, T_pred, widen, turn_sigma, ct))
            rivals = self._search_rivals(best, [x for x in turned if x[0]["reason"] is None], src, T_pred, widen,
                                         rot_sigma, turn_sigma)
        tried += turned
        out["tried"] = [c for c, _, _, _ in tried]
        out["ms"] = round(1e3 * (time.perf_counter() - te), 1)
        c, r, T, v = best
        self._remember(T, turned)
        if rivals:
            out["why"] = "relock_unsure"
            self.search_counts["unsure"] += 1
            kinds = {x[0]["offset_mm"] for x in rivals if isinstance(x[0]["offset_mm"], str)}
            log.info("markerless frame %d: the search after %d lost frames refused %d places that fit alike "
                     "(relock_unsure)%s", self._frame, lost, 1 + len(rivals),
                     "".join(f" ({k})" for k in sorted(kinds & {"turned", "remembered"})))
            return r, T, v, "relock_unsure"
        out["candidate"] = out["tried"].index(c)
        # the other places that registered (clear or not) and every place this loss remembers, as world moves from
        # the place: the re-checks register them all again
        others = sorted((x for x in tried if x[0]["reason"] is None and x is not best
                         and self._relock_apart(x[2], T)), key=lambda x: -x[1].fitness)[:RELOCK_SEARCH_RIVALS]
        alts = list(self._alts)
        for x in others:
            G = x[2] @ invert_se3(T)
            if all(self._relock_apart(G @ T, A @ T) for A in alts):
                alts.append(G)
        self._candidate = {"lost": lost, "n": 1, "T": T.copy(), "T_pred": np.array(T_pred, dtype=np.float64),
                           "alts": alts, "turn_sigma": turn_sigma}
        return self._search_decide(r, T, v, c, out, info, lost, T_pred, first)

    def _search_decide(self, r: Any, T: np.ndarray, v: Any, c: dict, out: dict, info: dict, lost: int,
                       T_pred: np.ndarray, first: tuple | None) -> tuple[_IcpOutput, np.ndarray, _ModelView, str | None]:
        """The candidate found again with no rival on this frame: taken after :data:`RELOCK_SEARCH_CONFIRM` frames in a
        row, else the frame refused while it is being confirmed ("relock_unsure")."""
        cand = self._candidate
        out["confirmed"] = cand["n"]
        if cand["n"] < RELOCK_SEARCH_CONFIRM:
            out["why"] = "confirming"
            return r, T, v, "relock_unsure"
        self._candidate = None
        self.search_counts["found"] += 1
        out["kept"] = out["tried"].index(c)
        info["empty_frac"] = c["empty_frac"]
        log.info("markerless frame %d: the search after %d lost frames found the place %.0f mm from the last good pose "
                 "(fitness %.2f, %.1f %% in space the model saw empty; the same place on %d frames in a row, no rival)",
                 self._frame, lost, float(np.linalg.norm(T[:3, 3] - T_pred[:3, 3])), r.fitness,
                 100 * c["empty_frac"], cand["n"])
        return r, T, v, None

    def _search_recheck(self, src: list[tuple[np.ndarray, np.ndarray]], T_pred: np.ndarray, widen: float,
                        rot_sigma: float, t: float | None, info: dict, out: dict,
                        first: tuple | None, cand: dict) -> tuple[_IcpOutput, np.ndarray, _ModelView, str | None] | None:
        """The frame after a search's candidate (or after a re-check that kept it): the candidate, moved by the gyro's
        turn since its frame (and by its own step over the last frame once it has one), registered again, and so is every other place the search registered (moved with it);
        with ``first``, the frame's own re-lock is one of the results. The candidate stays when it registers within
        :data:`RELOCK_SEARCH_SAME_MM` of where it was carried, is clear, and has no rival on this frame; else it is
        dropped (the frame refused when anything registered)."""
        p = self.params
        lost = int(info.get("lost_frames") or 0)
        self.search_counts["rechecks"] += 1
        te = time.perf_counter()
        T_c = cand["T"] @ invert_se3(cand["T_pred"]) @ T_pred  # the gyro's turn since the candidate's frame ...
        if cand.get("step") is not None:  # ... and the candidate's own step over the last frame
            T_c[:3, 3] += cand["step"]
        c0: dict[str, Any] = {"offset_mm": "candidate"}
        place = self._register_from(src, T_c, T_pred, widen, rot_sigma, c0)
        tried = [place]
        for G in cand["alts"]:  # every other place, moved as the candidate is (a world move from it)
            turned = rotation_angle_deg(G[:3, :3]) > RELOCK_AGREE_DEG
            c: dict[str, Any] = {"offset_mm": "rival", **({"turned": True} if turned else {})}
            tried.append(self._register_from(src, G @ T_c, T_pred, widen,
                                             cand["turn_sigma"] if turned else rot_sigma, c))
        if first is not None:
            tried.append(self._search_own(first))
        out["recheck"] = cand["n"] + 1
        out["tried"] = [c for c, _, _, _ in tried]
        out["ms"] = round(1e3 * (time.perf_counter() - te), 1)
        lim = RELOCK_SEARCH_EMPTY_MAX if p.relock_empty_max is None else float(p.relock_empty_max)
        c, r, T, v = place
        same = (c["reason"] is None and c.get("moved_mm", np.inf) <= RELOCK_SEARCH_SAME_MM
                and c["empty_frac"] is not None and c["empty_frac"] <= lim and r.fitness >= self._search_fit_floor())
        passed = [x for x in tried if x[0]["reason"] is None]
        if not same:
            self._candidate = None
            out["why"] = "candidate lost"
            why = (c["reason"] or ("moved %.0f mm" % c["moved_mm"] if c.get("moved_mm", 0) > RELOCK_SEARCH_SAME_MM
                                   else "in space the model saw empty" if not (c["empty_frac"] is not None
                                                                              and c["empty_frac"] <= lim)
                                   else "fitness %.2f" % r.fitness))
            log.info("markerless frame %d: lost %d frames: the place the search found did not register again (%s)",
                     self._frame, lost, why)
            if passed:
                x = max(passed, key=lambda y: y[1].fitness)
                return x[1], x[2], x[3], "relock_unsure"
            return None
        self._remember(T, tried[1:])
        rivals = self._search_rivals(place, passed, src, T_pred, widen, rot_sigma, cand["turn_sigma"])
        if rivals:
            self._candidate = None
            self.search_counts["unsure"] += 1
            out["why"] = "relock_unsure"
            log.info("markerless frame %d: lost %d frames: the place the search found has a rival on this frame "
                     "(relock_unsure)", self._frame, lost)
            return r, T, v, "relock_unsure"
        cand.update(lost=lost, n=cand["n"] + 1, T=T.copy(), T_pred=np.array(T_pred, dtype=np.float64),
                    step=T[:3, 3] - cand["T"][:3, 3])
        return self._search_decide(r, T, v, c, out, info, lost, T_pred, first)

    def _empty_frac(self, P: np.ndarray, view: _ModelView, T_delta: np.ndarray,
                    counts: dict | None = None) -> float | None:
        """The share of the frame's points ``P`` (its camera frame, mm; the finest ICP level) that the registration
        ``T_delta`` (from ``view``'s camera, as :meth:`_icp` returns it) puts in space the model saw empty (module
        docstring, "How empty_frac is measured"): ``empty / (agree + behind + empty + band)`` over the points that fall
        on a model pixel of ``view``, each front point looked up in the model (:meth:`_sample_model`). None when there
        is nothing to classify or the model has no look-up. ``counts``, when given, gets ``n_near`` (agree and
        behind), ``n_empty`` and ``n_band`` (so a share of a small sample shows as one)."""
        if view is None or len(P) == 0 or not np.all(np.isfinite(T_delta)):
            return None
        X = P @ T_delta[:3, :3].T + T_delta[:3, 3]  # the points in the view's camera frame
        K = view.K
        w, h = view.size
        z = X[:, 2]
        zs = np.where(z > 1e-6, z, 1.0)
        u = np.rint(K[0, 0] * X[:, 0] / zs + K[0, 1] * X[:, 1] / zs + K[0, 2]).astype(np.int64)
        vv = np.rint(K[1, 1] * X[:, 1] / zs + K[1, 2]).astype(np.int64)
        sel = np.flatnonzero((z > 1e-6) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h))
        pix = vv[sel] * w + u[sel]
        ok = view.valid[pix]
        if not ok.any():
            return None
        sel, pix = sel[ok], pix[ok]
        # the model's depth along z at those pixels (the GPU maps hold it as it is)
        zm = view.dense[0][pix, 2] if view.dense is not None else view.maps[pix, 0].astype(np.float64)
        dz = z[sel] - zm
        n_near = int(np.count_nonzero(dz >= -EMPTY_TOL_MM))  # agree and behind
        front = sel[dz < -EMPTY_TOL_MM]
        n_empty = n_band = 0
        if len(front):
            Xw = X[front] @ view.T_wc[:3, :3].T + view.T_wc[:3, 3]  # their world positions
            looked = self._sample_model(Xw)
            if looked is None:
                if counts is not None:  # the front points could not be looked up: their classes unknown
                    counts.update(n_near=n_near, n_empty=None, n_band=None)
                return None
            ts, wt = looked
            seen = wt > 0
            n_empty = int(np.count_nonzero(seen & (ts >= EMPTY_TSDF)))
            n_band = int(np.count_nonzero(seen)) - n_empty
        n = n_near + n_empty + n_band
        if counts is not None:
            counts.update(n_near=n_near, n_empty=n_empty, n_band=n_band)
        return round(n_empty / n, 5) if n else None

    def _sample_model(self, Xw: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """``(tsdf, weight)`` of the tracking model at the voxels nearest the world points ``Xw`` (N,3 mm): the GPU
        volume through its kernel (:meth:`ohs.track.volume_gpu.GpuTsdfVolume.sample`), the Open3D grid through its
        block hash map (CPU device only). 0, 0 where nothing was observed. None: no look-up on this model, or it
        failed: an error (a GPU driver's, mid-scan) is logged once and the look-up stays off until the next reset
        (:meth:`_can_sample`); it never raises out of :meth:`track`."""
        if not self._can_sample():
            return None
        try:
            return self._look_up(Xw)
        except Exception as exc:  # noqa: BLE001 - an OpenCL / Open3D error must not end the scan
            self._sample_failed = True
            log.warning("markerless frame %d: the tracking model's look-up failed (%s: %s); the free-space measure is "
                        "off for this model until it is reset", self._frame, type(exc).__name__, exc)
            return None

    def _can_sample(self) -> bool:
        """The tracking model has a look-up (:meth:`_sample_model`) for this tracker as a whole: the GPU volume, or the
        Open3D grid on the CPU device; not after a look-up failed (until the next reset)."""
        if self._sample_failed:
            return False
        if self._gpu is not None:
            return True
        return self._vbg is not None and str(self.device).upper().startswith("CPU")

    def _look_up(self, Xw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_sample_model` on a model that has the look-up (it may raise)."""
        if self._gpu is not None:
            g = np.rint(Xw / self._gpu.voxel_mm).astype(np.int64)
            return self._gpu.sample(g)
        o3c = self._o3c
        p = self.params
        res = int(p.block_resolution)
        g = np.rint(Xw / float(p.voxel_mm)).astype(np.int64)
        keys = np.floor_divide(g, res)
        loc = g - keys * res
        ts, wt = np.zeros(len(g), np.float32), np.zeros(len(g), np.float32)
        if len(g) == 0:
            return ts, wt
        uk, inv = np.unique(keys, axis=0, return_inverse=True)
        buf, mask = self._vbg.hashmap().find(o3c.Tensor(np.ascontiguousarray(uk, dtype=np.int32)))
        buf = buf.cpu().numpy().astype(np.int64).reshape(-1)[inv.reshape(-1)]
        found = mask.cpu().numpy().astype(bool).reshape(-1)[inv.reshape(-1)]
        i = np.flatnonzero(found)
        if len(i):
            tsdf = self._vbg.attribute("tsdf").numpy()  # (blocks, res, res, res, 1), voxel [z, y, x]
            weight = self._vbg.attribute("weight").numpy()
            b, c = buf[i], loc[i]
            ts[i] = tsdf[b, c[:, 2], c[:, 1], c[:, 0], 0]
            wt[i] = weight[b, c[:, 2], c[:, 1], c[:, 0], 0]
        return ts, wt

    def _relock_apart(self, A: np.ndarray, B: np.ndarray) -> bool:
        """Two poses are different ones (``relock_agree_mm``, :data:`RELOCK_AGREE_DEG`)."""
        D = invert_se3(A) @ B
        return bool(np.linalg.norm(D[:3, 3]) > self.params.relock_agree_mm
                    or rotation_angle_deg(D[:3, :3]) > RELOCK_AGREE_DEG)

    def _accept(self, T_wc: np.ndarray, t: float | None, consecutive: bool | None,
                weak: tuple[float, np.ndarray] | None = None) -> None:
        self._guard_mm = 0.0
        self._weak_mm = 0.0
        if consecutive:
            D = invert_se3(self._T_last) @ T_wc
            dt = None if (t is None or self._t_last is None) else float(t - self._t_last)
            step = D[:3, 3].copy()
            accel = self._guard_accel()
            if accel and dt:
                step = self._guard_velocity(step, dt, accel)
            if weak is not None:
                step = self._weak_step(step, dt, *weak)
            self._last_step = (D[:3, :3].copy(), step, dt)
        else:
            self._last_step = None
            self._v_w = None
        self._T_last = np.asarray(T_wc, dtype=np.float64).copy()
        self._t_last = t
        if self.imu_judge is not None:
            self.imu_judge.confirm(t, self._T_last)
        self._R_acc = np.eye(3)
        self._uncovered, self._uncovered_s = 0, 0.0
        self._n_lost = 0
        self._lost_usable = 0
        self._search_at, self._candidate, self._loss_turn_deg = None, None, 0.0
        self._alts, self._search_quiet_t = [], None
        self._sparse_mode = self._sparse_exit = False  # track() sets the memory again after a small-border frame

    def _sparse_mode_view(self, pending: Any, T_wc: np.ndarray, small: float,
                          stats: dict) -> tuple[_ModelView | None, _ModelView | None]:
        """The memory (module docstring, "A sparse first model"): the frame's view cast with the small border first.
        Every ``sparse_recheck_frames`` frames the full border is cast too: when the model is no longer fragmented
        (``sparse_fragmented_ratio``) the memory ends after this frame. Returns ``(small view, full-border view)``,
        the second only at a re-check and when it shows ``min_model_px``: :meth:`track` registers the frame against
        it first. Fills ``stats``."""
        p = self.params
        if self._gpu is not None:
            if pending is None:
                return None, None
            maps = pending.wait()
            view = _ModelView(np.asarray(T_wc, dtype=np.float64).copy(), maps[:, 0] > 0, self._K_ray,
                              self._ray_size, rays=self._rays_ray, maps=maps, border_mm=small, sparse=True)
        else:
            view = self._raycast(T_wc, border_mm=small)
            if view is None:
                return None, None
        stats["sparse_mode"] = True
        stats["n_small_px"] = view.n_valid
        self._sparse_since_check += 1
        if self._sparse_since_check < int(p.sparse_recheck_frames):
            return view, None
        self._sparse_since_check = 0
        if view.maps is not None:  # the staging buffer is the next cast's too
            view.maps = view.maps.copy()
        v_full = self._raycast(T_wc, border_mm=self._full_border())
        n1, n2 = (0 if v_full is None else v_full.n_valid), view.n_valid
        ratio = n1 / max(n2, 1)
        stats.update(n_full_px=n1, sparse_ratio=round(ratio, 4))
        if p.sparse_fragmented_ratio is None or ratio >= float(p.sparse_fragmented_ratio):
            self._sparse_exit = True
            stats["sparse_mode_exit"] = True
        return view, (v_full if n1 >= p.min_model_px else None)

    def _guard_accel(self) -> float | None:
        """The velocity guard's acceleration (m/s^2), or None when it is off: ``velocity_max_accel`` on the Open3D
        model; on the GPU model only with ``gpu_velocity_guard`` (then :data:`VELOCITY_MAX_ACCEL` where it is None)."""
        p = self.params
        if self._gpu is None:
            return p.velocity_max_accel or None
        if not p.gpu_velocity_guard:
            return None
        return float(p.velocity_max_accel) if p.velocity_max_accel else VELOCITY_MAX_ACCEL

    def _guard_velocity(self, step: np.ndarray, dt: float, accel: float) -> np.ndarray:
        """The velocity guard (module docstring): the frame's translation ``step`` (mm, in the previous
        frame's camera frame, over ``dt`` s) as it is carried into the next prediction, its velocity
        changed from the last one by at most ``accel * dt`` (``accel`` in m/s^2). Sets :attr:`_guard_mm`."""
        R_last = self._T_last[:3, :3]
        v = R_last @ step / dt  # mm/s, world
        accel_lim = float(accel) * 1000.0 * dt  # mm/s
        if self._v_w is None:  # the first velocity of a run of frames: the scanner's speed is not known, only bounded
            # (from rest with FusionParams.velocity_from_rest)
            ref, lim = np.zeros(3), accel_lim if self.params.velocity_from_rest else VELOCITY_MAX_SPEED
        else:
            ref, lim = self._v_w, accel_lim
        dv = v - ref
        n = float(np.linalg.norm(dv))
        if n > lim:
            v = ref + dv * (lim / n)
            self._guard_mm = (n - lim) * dt
            step = R_last.T @ v * dt
        self._v_w = v
        return step

    def _weak_step(self, step: np.ndarray, dt: float | None, strength: float, axis_w: np.ndarray) -> np.ndarray:
        """``FusionParams.weak_step_*`` (module docstring, "A weakly held step"): the frame's translation ``step``
        (mm, in the previous frame's camera frame, before :attr:`_T_last` moves on) as it is carried into the next
        prediction. Where the frame held its weakest translation (``axis_w``, world) less than
        ``weak_step_strength`` and its step along it differs from the last carried one (scaled to this frame's
        time) by more than ``weak_step_mm``, that difference is not carried ("hold"), or is taken back from the
        next prediction too ("undo"). Sets :attr:`_weak_mm` (how far the carried step moved)."""
        p = self.params
        if p.weak_step_strength is None or not strength < p.weak_step_strength or self._last_step is None:
            return step
        R_s, s_prev, dt_prev = self._last_step
        R_last = self._T_last[:3, :3]
        prev_w = (R_last @ R_s.T) @ s_prev  # the last carried step, in the world
        if dt and dt_prev:
            prev_w = prev_w * (float(dt) / float(dt_prev))
        a = np.asarray(axis_w, dtype=np.float64)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        s_w = R_last @ step
        d = float((s_w - prev_w) @ a)
        if not abs(d) > p.weak_step_mm:
            return step
        f = 2.0 if p.weak_step_mode == "undo" else 1.0
        self._weak_mm = abs(f * d)
        return R_last.T @ (s_w - f * d * a)

    def mark_lost(self, reason: str) -> None:
        """Put the tracker into its lost state without a frame: the caller knows the camera may have moved unobserved
        (live processing was off for a while). The next frame then registers as a relocalisation (the widened gate, the
        relocalisation rules when they are on), never as an ordinary next frame.

        As a lost frame does: the lost count (at least 1), the sparse memory off. Beyond that, because time passed that
        nothing observed: the velocity forgotten (no constant-velocity prediction, no velocity start, no guard or weak
        step carries a stale step), the gyro rotation gathered so far marked as not covering the gap (the next frame
        relocalises around the last good pose without it, ``rot_sigma_deg``; it is dropped at the next accepted frame)
        and the previous call's time cleared. Nothing is fused; the model, the trajectory, the frames held for fusion
        (``fuse_lag``) and the frame count stay. The usable-lost count (``reseed_after_lost``) does not move: no frame
        with depth was seen. The weak-view gate and the free-space rule keep no state of a step. Before the first frame
        there is nothing to lose: a no-op. Already lost: the gap is marked all the same. One log line per call."""
        if not self._initialized:
            return
        was = self._n_lost
        self._n_lost = max(self._n_lost, 1)
        self._sparse_mode = self._sparse_exit = False
        self._last_step = None
        self._v_w = None
        self._guard_mm = 0.0
        self._weak_mm = 0.0
        self._uncovered += 1
        self._t_call = None
        if self.imu_judge is not None:
            self.imu_judge.cut()
        log.info("markerless: marked lost after frame %d (%s)%s: the next frame relocalises around the last good pose",
                 self._frame, reason, f", already lost {was} frames" if was else "")

    def _fail(self, reason: str, t: float | None, info: dict, t0: float, timings: dict) -> TrackResult:
        self._sparse_mode = self._sparse_exit = False  # a lost frame ends the memory: the next one starts afresh
        info = dict(info)
        if self._initialized:
            self._n_lost += 1
        info["reason"] = reason
        info["lost_frames"] = self._n_lost
        log.debug("markerless frame %d failed: %s", self._frame, reason)
        return self._finish(TrackResult(self._T_last.copy(), False, info), t, t0, timings)

    def _lost_or_reseed(self, reason: str, t: float | None, info: dict, t0: float, timings: dict, depth: np.ndarray,
                        have_prior: bool) -> TrackResult:
        """A frame with usable depth that failed ``reason``: lost (:meth:`_fail`), or, when the model is young and
        has stayed lost long enough (``FusionParams.reseed_max_frames``, ``reseed_after_lost``; module docstring,
        "A sparse first model"), the start of a new model seeded with this frame (:meth:`_reseed`)."""
        p = self.params
        self._lost_usable += 1
        if (p.reseed_max_frames and p.reseed_after_lost and self._lost_usable >= int(p.reseed_after_lost)
                and self._n_integrated + len(self._pending) <= int(p.reseed_max_frames)):
            return self._reseed(reason, t, info, t0, timings, depth, have_prior)
        return self._fail(reason, t, info, t0, timings)

    def _reseed(self, reason: str, t: float | None, info: dict, t0: float, timings: dict, depth: np.ndarray,
                have_prior: bool) -> TrackResult:
        """Forget the young model (not the trajectory) and seed a new one with ``depth`` at the last good pose turned
        by the gyro rotation since then (``have_prior``; else the last good pose held). The frame is reported as a
        first frame is (``ok``, ``info["first_frame"]``) and ``info["reseeded"]`` says why."""
        n_old, n_lost = self._n_integrated + len(self._pending), self._lost_usable
        T = self._T_last @ make_se3(self._R_acc) if have_prior else self._T_last.copy()
        self.rebuild([])
        ti = time.perf_counter()
        self._integrate_cleaned(depth, T)
        timings["integrate"] = 1e3 * (time.perf_counter() - ti)
        log.info("markerless frame %d: the model of %d frame(s) stayed lost for %d frames with depth (%s): "
                 "started again from this frame", self._frame, n_old, n_lost, reason)
        self._accept(T, t, consecutive=False)
        out = {"first_frame": True, "reseeded": True, "reseed_dropped": n_old, "reseed_lost": n_lost,
               "reseed_reason": reason, "gyro_prior": have_prior, "n_valid_px": info.get("n_valid_px")}
        for k in ("input", "sparse_model", "raycast_border_mm", "n_model_px", "start"):
            if k in info:
                out[k] = info[k]
        return self._finish(TrackResult(T.copy(), True, out), t, t0, timings)

    def _finish(self, res: TrackResult, t: float | None, t0: float, timings: dict) -> TrackResult:
        timings["total"] = 1e3 * (time.perf_counter() - t0)
        res.info["timings_ms"] = timings
        self._t_call = None if t is None else float(t)
        self.trajectory.append((float("nan") if t is None else float(t), res.T_wc.copy(), bool(res.ok)))
        if self.params.relock_search_every and res.ok and res.info.get("fitness") is not None:  # _search_fit_floor
            self._fit_hist.append(float(res.info["fitness"]))
            del self._fit_hist[:-RELOCK_SEARCH_FIT_FRAMES]
        self.last_result = res
        return res

    def integrate(self, depth_mm: np.ndarray, intensity: np.ndarray | None, T_wc: np.ndarray,
                  t: float | None = None) -> None:
        """Fuse a depth frame at an externally supplied pose (e.g. from the marker tracker).

        The pose also becomes the tracker's last good pose, so :meth:`track` can continue from it.
        If ``t`` is given the pose is appended to :attr:`trajectory`.
        """
        depth = self._clean_depth(depth_mm)
        T = np.asarray(T_wc, dtype=np.float64).reshape(4, 4)
        self.flush_pending()
        self._integrate_cleaned(depth, T)
        self._initialized = True
        self._accept(T, t, consecutive=False)
        if t is not None:
            self.trajectory.append((float(t), T.copy(), True))

    def _weight(self, weight_threshold: float | None) -> float:
        thr = self.params.extract_weight_threshold if weight_threshold is None else float(weight_threshold)
        # Open3D keeps voxels whose weight is strictly above the threshold: cap it below the number
        # of fused frames, otherwise a young model (< 4 frames) extracts nothing and Open3D raises
        return float(min(thr, max(self._n_integrated - 1, 0)))

    def _grid_for_extraction(self) -> Any:
        """The Open3D grid to mesh: the model itself, or a CPU copy of the GPU volume's observed bricks."""
        self.flush_pending()
        if self._gpu is not None:
            return self._gpu.to_open3d(self._o3d, self._o3c) if self._n_integrated else None
        return self._vbg if self.n_blocks else None

    def extract_mesh(self, weight_threshold: float | None = None,
                     ordered: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Marching-cubes mesh of the TSDF: ``(V (N,3) mm, F (M,3) int64, N (N,3) outward normals)``.

        GPU backend: only what is inside the rolling cube (a CPU copy of it is meshed by Open3D).
        ``ordered`` (default): in the fixed order of :func:`ohs.mesh.order.order_mesh` (Open3D lists the
        same mesh in another order on every call); False: Open3D's own order, unsorted (for a mesh that
        is only drawn, where the order matters to nobody and the sort would cost time).
        """
        vbg = self._grid_for_extraction()
        if vbg is None:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
        mesh = vbg.extract_triangle_mesh(weight_threshold=self._weight(weight_threshold))
        V = mesh.vertex.positions.cpu().numpy().astype(np.float64)
        if len(V) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
        F = mesh.triangle.indices.cpu().numpy().astype(np.int64)
        N = mesh.vertex.normals.cpu().numpy().astype(np.float64)
        if not ordered:
            return V, F, N
        from ohs.mesh.order import order_mesh

        # Open3D lists the same mesh in another order on every call: put it in one fixed order
        V, F, N = order_mesh(V, F, N)
        return V, F, N

    def extract_points(self, weight_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Zero-crossing points of the TSDF with normals: ``(P (N,3) mm, N (N,3))`` (GPU: inside the cube)."""
        vbg = self._grid_for_extraction()
        if vbg is None:
            return np.zeros((0, 3)), np.zeros((0, 3))
        pcd = vbg.extract_point_cloud(weight_threshold=self._weight(weight_threshold))
        if pcd.is_empty():
            return np.zeros((0, 3)), np.zeros((0, 3))
        P = pcd.point.positions.cpu().numpy().astype(np.float64)
        N = pcd.point.normals.cpu().numpy().astype(np.float64)
        return P, N
