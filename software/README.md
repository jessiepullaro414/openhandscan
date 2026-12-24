# OpenHandScan software: user guide

`ohs` is the command-line tool for the OpenHandScan handheld scanner. It checks the hardware,
prints the calibration targets, calibrates the scanner, scans with live feedback, and turns
recordings into meshes (STL/PLY, millimetres). You can try all of it without hardware on simulated
data (section 9).

**Looking for the desktop app?** The illustrated [user guide](../docs/guide/README.md) explains OpenHandScan
Studio page by page, with pictures. This file covers installing the software and the command line.

The hardware, parts list and assembly are in the [main README](../README.md). The design and
conventions are in [ARCHITECTURE.md](ARCHITECTURE.md).

```
ohs app                      the desktop app, OpenHandScan Studio (section 1, "Desktop app")
ohs devices                  find the camera and the Pico
ohs selftest                 check camera, IMU, clock, emitters and trigger
ohs printables print/        calibration board, AprilTag stickers, LED projector mask
ohs calibrate stereo         then: ohs calibrate lasers, ohs calibrate imu
ohs scan --process           scan (the trigger starts and stops), then build the final mesh
ohs process <recording>      (re)make the final mesh (--quality standard or best)
ohs bench                    how fast this PC processes (CPU against GPU)
```

Every command has `--help`.

---

## 1. Install

You need Python 3.10 or newer (3.11+ recommended), and Git or a copy of this repository.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv C:\venvs\ohs
C:\venvs\ohs\Scripts\Activate.ps1
cd <repository>\software
pip install -e .[fusion]
ohs --version
```

**Linux**

```bash
python3 -m venv ~/.venvs/ohs
source ~/.venvs/ohs/bin/activate
cd <repository>/software
pip install -e ".[fusion]"
sudo usermod -aG dialout $USER     # access to the Pico's serial port; log out and in again
```

* `[fusion]` installs Open3D, which `ohs scan` and `ohs process` need. Everything else (devices,
  self-test, preview, printables, calibration, recording, simulation) works without it.
* `[fast]` installs numba. It only matters for a build with four line lasers: one step of finding
  the laser lines then runs as compiled code and a frame gets shorter (by a sixth to a fifth at
  full resolution on the two PCs it was measured on). The results are the same without it. The first scan after installing
  starts a few seconds later, once, while that step is compiled. `OHS_NUMBA=0` turns it off.
* **Windows path length:** Windows limits paths to 260 characters (MAX_PATH) by default, and
  Open3D and OpenCV install deep folder trees. Keep the virtual environment at a **short path**
  such as `C:\venvs\ohs`, not inside a deeply nested project or OneDrive folder, or installation
  fails with confusing "file not found" errors. (Enabling Windows long-path support also works.)
* Python 3.10 only: `pip install tomli` to read the settings file (3.11+ has `tomllib` built in).

### Desktop app (OpenHandScan Studio)

Studio is the point-and-click way to scan. It has projects, a live 3D view while you scan,
rewind, one-click meshing, and a viewer with measuring. It runs entirely on this PC: a local
server (`ohs.server`) plus a window that shows the UI. Install the app extras and build the UI
once. Building needs [Node.js](https://nodejs.org) 20 or newer.

```powershell
pip install -e .[fusion,app]
cd ui
npm install
npm run build        # writes the UI to ohs/server/static/
cd ..
ohs app
```

* `ohs app` opens the window. With no scanner yet, click **Try the simulator demo**: it builds a
  simulated scan once (about a minute) and then behaves like a connected scanner.
* **Setup** in the sidebar is the first-run wizard. Its steps:
  1. Connect the scanner.
  2. Run the self-test.
  3. Print the calibration board, tags and LED mask, and check the print's scale with calipers.
  4. Calibrate the stereo cameras: views are taken by themselves once the board is steady, a live
     coverage map shows what's still missing, and the result comes in plain words.
  5. Calibrate the laser planes.
  6. Calibrate the IMU.
  7. Run the 2-minute check.

  On the simulator, a virtual board moves in front of a virtual scanner, so you can try every step
  before the hardware arrives. Its results go to a sandbox, and your real calibration is never
  touched.
* After each connect the app quietly checks whether the calibration still fits the cameras. It
  only speaks up when the cameras seem to have moved.
* `ohs app --no-window --open-browser` uses your web browser instead of the window.
* `--port` and `--host` change where the server listens (default `127.0.0.1:8765`; settings
  `[app]`). `--host 0.0.0.0` also serves phones and tablets on your network. There is no
  password, so only do that on a network you trust.
* Projects are saved in `~/OpenHandScan/projects` (setting `paths.projects_dir`): one plain folder
  per project with its recordings and results. Deleting a project in the app moves it to
  `.trash` in that folder.
* Other places:
  * printables go to `~/OpenHandScan/printables` (`paths.printables_dir`);
  * the wizard's state goes to `~/.ohs/studio` (`paths.data_dir`);
  * calibration captures go to `<scans_dir>/calibration/`, like `ohs calibrate`.
* UI development: `npm run dev` in `ui/` serves the UI with hot reload on
  http://localhost:5173 and talks to a running `ohs app`. `npm run dev:mock` needs no backend.
* The design and the API are in [docs/DESKTOP_APP_PLAN.md](docs/DESKTOP_APP_PLAN.md) and
  [docs/APP_API.md](docs/APP_API.md).

## 2. Flash the Pico firmware

The Pico runs MicroPython plus two files from `firmware/`. Follow
[firmware/README.md](../firmware/README.md): flash the MicroPython `.uf2` once, then copy
`main.py` and `lsm6dsox.py` with `mpremote`. It also has a manual serial-terminal test and the
pin map.

## 3. First run

1. Plug in the stereo camera and the Pico. Check the laser kill toggle on the back cover.
2. Find the devices:

   ```
   ohs devices
   ```

   It lists the camera indices (the stereo camera usually shows a wide default mode such as
   2560x800 and is marked "side-by-side stereo?") and the Pico's serial port. Sizes shown are each
   camera's *default* mode; `ohs` asks for `camera.width x camera.height` (2560x800).
3. If the camera is not index 0, or several Picos/serial devices are attached, create a settings
   file and set them:

   ```
   ohs config --init          # writes ~/.ohs/config.toml with every setting commented
   ohs config --show          # prints the settings actually in use
   ```

   Edit `[camera] index = 1` or `[pico] port = "COM5"`.
4. Run the self-test with the scanner pointed at a wall 20-40 cm away:

   ```
   ohs selftest
   ```

   | Check | PASS means |
   |---|---|
   | camera, camera fps, camera image | 2560x800 frames at the requested rate, image neither black nor saturated, left and right differ |
   | pico | the firmware answers HELLO (`ohs-fw`) |
   | imu rate, imu values | the IMU streams at 416 Hz and reads about 9.8 m/s^2 at rest |
   | clock sync | round trip under 2 ms, so timestamps are good to better than 1 ms |
   | vertical / horizontal line laser, dot projector | each switched on for 1 s **(confirm visually)**; PASS also needs the camera to see it light up |
   | trigger | press and release the trigger when asked |

   The summary ends with `Overall: PASS`, `WARN` or `FAIL`; the exit code is 1 on FAIL. Options:
   `--seconds N` (measuring time), `--no-camera`, `--no-pico`, `--no-emitters`.
5. Look at the live image:

   ```
   ohs preview
   ```

   Without a calibration you see the raw left | right images. Keys: `1`/`2`/`3` toggle the
   vertical laser, horizontal laser and dot projector, `SPACE` all emitters, `+`/`-` exposure, `s`
   swap left/right, `l` laser-line overlay, `d` depth colour map (needs a calibration), `r` raw or
   rectified, `g` guide grid (for aligning the lasers; in rectified images a feature must lie on
   the same row in both halves), `q` quit.

## 4. Settings

`~/.ohs/config.toml` (TOML). Use `--config PATH` or the `OHS_CONFIG` environment variable for
another file. Every setting is optional; a missing file means "all defaults". Unknown keys print a
warning with a "did you mean" hint and are ignored. Wrong types stop with an error that names the
key. Use `"auto"` for an optional value (exposure, port, voxel sizes) or leave it out.

| Section | Main settings |
|---|---|
| `[paths]` | `calibration` (default `~/.ohs/calibration.json`), `scans_dir` (default `~/OpenHandScan/scans`) |
| `[camera]` | `index`, `backend` (`auto`/`dshow`/`msmf`/`v4l2`), `width`, `height`, `fps`, `fourcc`, `exposure` (left out: the app switches automatic exposure on at every open), `calib_exposure` (-6: the laser calibration and check set this short exposure while they run, stepped by the paper's brightness between -8 and -4, and put `exposure` back when they end; `"off"` leaves the camera alone; not used with V4L2), `gain`, `swap_lr` |
| `[pico]` | `port`, `imu_rate_hz` (104/208/416/833), plus advanced timing |
| `[emitters]` | `auto_level` (off by default, because the dimming can disturb the control board's USB link on some builds; on: the app's laser calibration and check dim the line lasers while the lines are overexposed and raise them when too faint, never above the profile level; nothing is saved), `markers_dot_level` (25 %), `[emitters.profiles]`: `[vertical, horizontal, dots]` in percent per profile (`scan`, `stereo`, `lasers`, `imu`, `check`, `lines`, `dots`, `off`, plus your own) |
| `[live]` | `scale` (0.5 = 640x400), `depth_min_mm` / `depth_max_mm` (150-450), `voxel_mm` (auto = 2 mm), `max_waiting_mb` (1024 = 1 GB, at least 64) and `max_waiting_seconds` (20, at least 1): the recorder's budget of frames waiting for the disk; past it the recording stops and keeps every frame written |
| `[process]` | `voxel_mm` (auto = 1 mm at 1280x800), `frame_step`, `standard_frame_rate` (30: frames per second of scanning that Standard quality processes; Best processes every frame), `frame_motion_deg` (0 = off: pick frames by the gyro's rotation) and `frame_max_gap` (4), `thin_walls` (`auto`: keep thin walls and edges from swelling in scans without markers; `on` / `off` force it; also on the app's Settings page), `keep_depth` (on: Make mesh keeps each frame's depth on disk, about 1.5 MB a frame, until the mesh is done, so that later steps need not measure it again; the same mesh, sooner with a graphics card), `self_calibrate` (on: before a mesh is made, the scan's own laser lines correct small errors of the calibration, when that clearly fits better; the stored calibration is not changed; not at Preview quality), `relock_search` (off: when on, Make mesh searches for where the camera is after it has been lost for a while and carries on from there; the stretch it brings back can sit a few millimetres off the surface scanned before it, which is why it is off; not at Preview quality), `straighten_lasers` (off: when on, Straighten also fits the camera path to the scan's laser lines, together with the tracking and the depth, and uses it only when laser lines left out of the fit say it is clearly better), `laser_shape` (on: Refine with lasers also takes the surface's fine shape from the laser lines, for bare metal that comes out lumpy, only where lines from different moments of the scan agree), `poisson`, `export` (`ply`, `stl`, `obj`), `repeatable_edits` (off: when on, the app's mesh edits give the same result for the same mesh whatever order it lists its points in; equally good choices go by position, nothing measured changes) |
| `[board]` | ChArUco board (11 x 8 squares, 20 mm squares, 15 mm markers, `DICT_5X5_100`) and `paper` (`letter`/`a4`) |
| `[markers]` | `tag_mm` (20): side of the black square of the printed AprilTags |
| `[lasers]` | `lines`: the build's line lasers, default `["vertical", "horizontal"]`; the 4-laser build is `["vertical", "horizontal", "vertical_2", "horizontal_2"]` (vertical ones from right to left, horizontal ones from top to bottom). Also "Line lasers" on the app's Settings page. Calibrate the lasers again after a change |
| `[compute]` | `device`: `auto` (the GPU if there is one), `cpu`, or part of a GPU's name such as `RTX`; the `OHS_COMPUTE` environment variable overrides it (section 8) |

The global options `--config PATH`, `--calib PATH` (another calibration file) and `-v` / `-vv`
(log output) work before or after the command name.

## 5. Print the targets

```
ohs printables print/
```

writes:

* `charuco_board.pdf` / `.png`: the calibration board, with a 100 mm scale bar;
* `apriltags.pdf` / `.png`: 48 AprilTag stickers (tag36h11, 20 mm) for marker mode;
* `projector_mask/`: the mask for the LED pattern projector option (see below).

How to print:

* **Print at 100 % / "actual size"**. Turn off "fit to page" / "shrink to fit". Then **check the
  100 mm scale bar** with calipers or a good ruler. If it is not 100.0 mm, fix the printer
  settings and print again. Do not compensate in the settings.
* **Glue the board flat to glass**, for example the glass of an 8.5 x 11 in picture frame (spray
  adhesive, no bubbles). The calibration assumes a perfectly flat board; a wavy sheet of paper
  gives a bad calibration. Matte paper avoids glare.
* Print the AprilTags on **matte removable label paper** and cut along the dashed lines.
* On A4 paper use `--paper a4` and set `[board] paper = "a4"`: the laser calibration uses the white
  page margin around the board.
* Options: `--dpi` (300), `--tag-mm` (default `markers.tag_mm`), `--tags N` (number of stickers).

**Two projector options.** The dot pattern that gives stereo texture on plain surfaces comes from
one of two projectors (hardware details in the [main README](../README.md)):

* **laser + DOE**: a 650 nm dot laser and a 10,000-dot diffractive element;
* **LED + printed mask**: an LED, a diffuser, a printed random-dot mask and an M12 lens.

The software does not care which one is fitted: both are switched by the Pico's dots channel
(GP6), and every setting and command treats them the same. For the LED option, print
`projector_mask/projector_mask_sheet.pdf` at 100 % on laser transparency film (1200 dpi), or send
the Gerber file (`projector_mask_film.gbr`) to a photoplot service for a sharper film. Options:
`--mask-dpi` (1200), `--mask-dot-um` (42, the printed dot size), `--no-mask`. Generating the
sheet takes about 20 s.

## 6. Calibrate

Calibrate once after assembly, then again whenever something moved: lens focus, a laser was
re-aimed, the faceplate was opened. Run the quick **check** before an important scan, because
heat in a car can shift the focus.

Order: **stereo -> lasers -> imu**. Each step captures a recording with a live overlay, runs the
calibration, prints a report and updates `~/.ohs/calibration.json`. The previous file is kept as
`calibration.json.bak`.

| Step | Emitters | Capture | Guidance |
|---|---|---|---|
| `ohs calibrate stereo` | all off | SPACE or trigger per view | **15-25 views, 200-500 mm, tilts 20-45 deg, cover corners and edges** |
| `ohs calibrate lasers` | lines on, dots off | SPACE or trigger per pose | **5-10 poses: two near (about 200 mm), two far (about 420 mm), one between, +-30 deg tilt, both lines crossing the white page margin** |
| `ohs calibrate imu` | all off | continuous: SPACE or trigger starts and stops | **hold still 2 s, then rotate about all axes for 20-60 s** |
| `ohs calibrate check` | lines on, dots off | SPACE or trigger per view | 3-5 views at different distances; reports, never writes |

Keys: `SPACE` / trigger capture (imu: start/stop), `q` finish and calibrate, `ESC` abort,
`+`/`-` exposure.

**Stereo.** Hold the glass board (or keep it fixed and move the scanner). The overlay shows the
detected corners in both images, an 8 x 8 **coverage map** (green cells already have corners
from captured views), the board distance and its tilt. Tilt the board 20-45 deg in different
directions, and move it so that, over all views, the corners reach the image corners and edges.
Hold still when you press: motion blur raises the error. A view is only taken when both cameras
see at least 8 common corners. Good results: `rms` below 0.5 px, coverage above 60 %. The verdict
line says what to improve.

A new stereo calibration **invalidates the laser planes and the IMU calibration**: they are
expressed in the old rectified camera frame. They are dropped, with a warning, unless you pass
`--keep`. Re-run `lasers` and `imu` afterwards.

**Lasers.** Needs the stereo calibration. The two line lasers are on and the view is rectified.
Each pose needs the board pose (corners found) and **both laser lines crossing the white page
margin** around the printed pattern. Lines on the black-and-white squares are biased; the HUD counts the
line points on the page and warns when a line misses it. Take two poses near (about 200 mm), two far
(about 420 mm) and one between, at different tilts (up to +-30 deg): with poses at one distance only
a small error in a plane's angle does not show, and it grows with the distance. With four line lasers (`[lasers] lines`,
above) every pose needs all four lines on the margin. In the 4-laser build the two vertical lines
cross each other about 250 mm from the scanner and cannot be told apart at that distance, so spread
the poses over nearer and farther distances; the two horizontal lines stay apart. The calibration
works out which line belongs to which laser from the planes it finds.

**IMU.** Needs the stereo calibration and the Pico. Put the board where the camera sees it, press
SPACE or the trigger, **hold still for 2 s** (the HUD counts down), then **rotate the scanner
about all three axes** (roll, pitch, yaw; +-20-40 deg, about once per second) for 20-60 s,
keeping the board in view. Press again to stop (it stops by itself after 62 s, `--seconds`).

**Options.** `--views N` finishes after N views. `--from REC` skips the capture and calibrates an
existing recording, for example one from `ohs record --profile imu`. `--no-save` only prints the
result. `--step N` uses every N-th frame. `--out DIR` chooses the capture folder (default
`~/OpenHandScan/scans/calibration/<step>-<time>`). The full report is saved as
`calib_report_<step>.json` in the capture recording.

## 7. Scan

```
ohs scan                     # markerless (default)
ohs scan --mode markers      # with AprilTag stickers
ohs scan --process           # also build the final mesh afterwards
```

The window shows the rectified left image with the laser lines (red = vertical, green = horizontal),
a depth inset (top right), **TRACKING OK / LOST** with the reason, the live and camera frame rates,
the laser point count, the recording time and the emitter levels. **The trigger (or SPACE) starts
the scan**: the emitters switch on and the raw stream is recorded. **Press it again to stop**;
`q`, `ESC` or closing the window also stop and save. Ctrl-C stops too, and the recording is still
closed properly. Recordings go to `~/OpenHandScan/scans/scan-<date>-<time>` (`--out DIR` to choose).

**Markerless or markers?**

* **Markerless** (default) tracks the scanner against the model built so far, using stereo depth
  on the dot pattern plus the gyro. It is good for parts with shape: brackets, trim pieces,
  engine-bay components, interiors.
* **Markers** is for large, smooth, featureless areas (a whole door, a hood, a roof) where
  markerless tracking can slide. Stick the 20 mm AprilTags (`ohs printables`) 5-10 cm apart, so
  that at least 2-3 are always in view, and don't move them during the scan. In live marker mode
  the dot projector runs dimmed (`emitters.markers_dot_level`, 25 %). AprilTags are not detected
  at the live 640x400 resolution under full-brightness dots; the final processing at full
  resolution copes with them.

**Prepare the surface.** Glossy paint, dark plastic, chrome and glass reflect or swallow the dots
and the laser lines. Spray them with **AESUB Blue** (it evaporates within hours), or another
matte scanning spray.

**Technique.**

* Keep the scanner **200-350 mm** from the surface. The laser lines cross on the centre axis at
  about 250 mm, the sweet spot. The live depth range is 150-450 mm.
* Move **slowly**, in **overlapping sweeps**, like spray painting. Keep the laser "+" on the
  surface and part of the already scanned area in view.
* If the HUD says **TRACKING LOST**, go back slowly to an area that was already scanned and hold
  it there until it says OK again.

**Live versus final quality.** The live view processes half-resolution images (640x400, 2 mm
voxels) only to give feedback, and drops frames when the PC falls behind. Every raw frame, the IMU
and the trigger events are recorded at full resolution, with a copy of the calibration. The final
model comes from `ohs process` at full resolution (1 mm voxels, laser points at 0.2 mm). You can
reprocess a recording later with other settings.

`ohs record <folder>` makes a raw recording without live processing (`--profile NAME` picks the
emitter levels from `[emitters.profiles]`), for example to calibrate or process later.

## 8. Process and export

```
ohs process ~/OpenHandScan/scans/scan-20261108-141500
```

writes to `<recording>/result/` (`--out DIR` to choose):

| File | Content |
|---|---|
| `mesh.ply`, `mesh.stl` (`mesh.obj` with `export = ["ply", "stl", "obj"]`) | the fused surface |
| `laser_points.ply` | the laser-line points, the most accurate data |
| `trajectory.csv` | the scanner pose of every frame |
| `report.json` | frame counts, tracking failures, timings, mesh statistics (and the error against the ground truth for simulated recordings) |

**All units are millimetres.** Set the import units to mm in your CAD or mesh tool (MeshLab,
CloudCompare, Blender, Fusion). The coordinate frame is the camera at the first tracked frame
(markerless) or at the frame that started the marker map (markers).

**Quality.** `--quality standard` (the default, as in the app) processes 30 frames per second of
scanning: every 2nd frame of the 60 fps camera, every frame of a 30 fps recording.
`--quality best` processes every frame: less noise on smooth surfaces (VALIDATION.md, "Processing
fewer frames after a scan"), about twice the wait. `[process] standard_frame_rate` sets the 30.

Options: `--mode` (default: the recording's mode), `--voxel MM` (smaller = finer, slower, more RAM),
`--step N` (at least every N-th frame, at both qualities), `--motion DEG` with `--max-gap N` (pick frames by the gyro: the
next frame once the scanner turned DEG degrees, or after N recorded frames; a scanner that slides without
turning is caught by the gap alone), `--poisson` (watertight Poisson mesh), `--start` / `--stop`
(frame range). The calibration comes from the recording itself; `--calib PATH` overrides it.

### Import a scan from another scanner

A mesh or point cloud made by another 3D scanner (for example exported from Creality Scan,
Revopoint or Einstar) can become a scan of a Studio project. On the project page press
**Import scan**, pick or drop the file (PLY, OBJ or STL, up to 100 MB) and choose its unit:

- **Auto** (the default): the numbers are read as millimetres when that makes the part's longest
  side 10 mm to 2 m. Otherwise the app does not guess: it says how large the part would be in each
  unit, and asks you to choose.
- **mm, cm, m, inch**: when you know the unit; it is used whatever size it gives. Most scanners
  save in millimetres.

After the import the app always says the part's size in mm and the unit it read, in the message,
in the scan's notes and in its report. Check that size: files do not say their unit.

The imported scan can be opened, measured, aligned with other scans, compared with a CAD model,
edited and exported like any other. It has no recording, so its mesh cannot be made again, and it
cannot be merged with other scans (a merge works from the scans' recordings); the app says so
where it applies.

Nothing thin is lost: points are joined only where the file gives them exactly the same
position, and only triangles with exactly no area (a line or a point) are left out, so a plate a
fraction of a millimetre thick keeps both its sides. Whatever is left out is counted in the scan's
notes. A file of points only (no faces) is made into a surface; walls thinner than about two of
its detail steps may come out closed, and the app says that size in mm. Import a mesh when you
have one. A file of points may hold up to 1,000,000 points with directions (normals), 400,000
without; a larger one is refused, not thinned out. The colours of a PLY mesh are kept; those of an
OBJ file or of a file of points are not, and the notes say so.

### The GPU and `ohs bench`

Processing uses the GPU when the PC has one: NVIDIA, AMD or Intel, discrete or integrated, through
OpenCL (`pip install -e .[gpu]` installs PyOpenCL; the graphics driver provides OpenCL). Stereo
depth then runs on the GPU, about twice as fast as on the CPU at full resolution, and more
accurately on simulated scans: fewer wrong pixels, no depth bias, and no depth where no projected
dot falls. Without a GPU everything runs on the CPU, as before. `[compute] device = "cpu"` (or
`OHS_COMPUTE=cpu`) turns the GPU off; part of a GPU's name (`"RTX"`) picks one of several.

`ohs bench` measures how fast this PC processes, and how accurately:

```
ohs bench                          # CPU and GPU, full and preview quality: a few minutes
ohs bench --device gpu --quality full --frames 30
```

It processes a standard simulated scan (a sphere on a table, 90 frames at 1280x800 with the
realistic lens model), simulated the first time (about 2 minutes) and kept in `~/.ohs/bench`
(`--dir` or `OHS_BENCH_DIR` to move it). The table shows the milliseconds per frame of every stage (mean and median), frames per
second, the GPU speed-up, the trajectory error against the simulator's truth, and the depth error
on every 10th frame. The full result, with the GPU, CPU, OS and software versions, is saved as JSON
in `~/.ohs/bench/results/` (and `--json PATH`), so two machines can be compared. Without a GPU the
CPU part runs and the bench says why there is no GPU.

## 9. Try it without hardware

```
ohs sim demo                 # simulated scan: 60 frames at 1280x800, about 1 minute
ohs process demo             # final mesh in demo/result/, report with the error vs. ground truth
ohs scan --replay demo       # the live view, replaying the recording in real time
ohs preview --replay demo    # raw/rectified view, laser overlay (l), depth (d)
```

Scenes: `--scene sphere_on_plane | car_panel | bracket`. `--size 640x400` and `--frames 30` are
faster. `--realistic` adds lens distortion and imperfect stereo geometry. Simulated recordings
contain their true calibration, so no calibration is needed. Replay never uses the Pico: the IMU
data comes from the recording.

## 10. Troubleshooting

**Camera not found, wrong camera, low frame rate.** Run `ohs devices` and set `camera.index`.
Close other programs that use the camera. 2560x800 needs MJPG (`fourcc = "MJPG"`). A USB 2 hub or
an overloaded port lowers the frame rate, and so does a long exposure. `ohs selftest` shows the
mode and fps actually delivered.

**Windows camera backend and exposure.** `backend = "auto"` tries Media Foundation (`msmf`) first
and then DirectShow (`dshow`). Media Foundation gives each frame the camera's own time and shows
lost frames as gaps in the frame numbers; DirectShow frames are timed when they arrive, which
jitters by a few milliseconds. (Media Foundation opens in about a second because `ohs` switches
OpenCV's hardware transforms off; a script of your own that imports `cv2` before `ohs` gets an
80 s open.) **Exposure is log2 of the exposure time in seconds**, in whole steps, on both:
`-5` = 1/32 s, `-7` = 1/128 s (7.8 ms), `-8` = 3.9 ms, `-9` = 2 ms, `-10` = about 1 ms. Short
exposures avoid motion blur but darken the image. Try values live with `+`/`-` in `ohs preview`,
then write the one you like into `[camera] exposure = -8`. On Linux (V4L2) the unit is 100 us
(`50` = 5 ms). Leave `exposure` out to keep the camera's automatic setting.

**Pictures upside down (`upside_down`).** If both cameras sit upside down in the scanner, set `[camera] upside_down = true` (or
the switch in Settings, Cameras). Only the app's display turns: measuring, recordings and the calibration stay as they are. `ohs preview`
still shows the pictures as the cameras send them.

**Left and right swapped (`swap_lr`).** Symptoms: no depth at all in `ohs preview` (key `d`),
nothing tracks, or stereo calibration fails or gives a strange baseline. In the raw preview, a
near object must appear further *right* in the left half than in the right half. Press `s` in
`ohs preview` to try swapping. If depth works afterwards, set `[camera] swap_lr = true`, then
recalibrate stereo.

**Tracking lost.** The HUD shows why:

* `no_depth` / `bad_depth`: too close or too far (stay at 200-350 mm), or a shiny or dark surface
  (spray it), or the dot projector is off (kill switch, `ohs selftest`).
* `few_inliers` / `low_fitness` / `jump`: moving too fast, or pointing at something new. Slow
  down and go back to the scanned area.
* Smooth, flat, featureless areas let the scanner "slide": use marker mode.
* Without an IMU calibration there is no gyro prior: run `ohs calibrate imu`.

**Laser focus and roll alignment.** In `ohs preview`, switch on one line (`1` vertical, `2`
horizontal) and the overlay (`l`) against a flat wall at about 25 cm. Focus each laser module
until the line is thin and sharp at that distance. Then turn the module in its bore until the
right-hand laser's line is exactly vertical and the top laser's line exactly horizontal (use the
guide grid, `g`). Tighten the pinch screw gently. After any change of focus or roll, run
`ohs calibrate lasers` again.

**AprilTags not detected (marker mode).** Check that they were printed at 100 % and that
`markers.tag_mm` is the measured side of the black square. Use matte paper, avoid glare, and keep
at least 2 tags in view, close enough to look sharp. The live view dims the dots for detection
(`emitters.markers_dot_level`); if the live view still loses tags, dim them further. The full-
resolution offline processing (`ohs process`) detects tags much better than the live view.

**Pico.** "no Pico found": use a data USB cable, check `ohs devices` and set `pico.port`. "no
HELLO reply": the firmware is not running (see the firmware README). `imu=NONE`: check the IMU
wiring (SDA GP4, SCL GP5). Emitters that switch off by themselves after 1.5 s mean the PC stopped
talking to the Pico; that is the safety watchdog doing its job.

**Calibration quality.** A high `rms` usually comes from motion blur (hold still, shorter
exposure), soft focus, or a board that is not flat. Low coverage: add views near the image corners.

**Processing.** "this needs Open3D": `pip install -e .[fusion]`. "calibration is for WxH": the
camera mode changed since calibration; use the calibration of that mode. Out of memory: use a
larger `--voxel`.

## 11. Laser safety

The two line lasers are **Class 3R**, and so is the dot laser of the laser + DOE projector.

* **Never look into a beam**, and never point the scanner at anyone's eyes, including pets'.
  Beware of specular reflections from chrome, glass and mirrors.
* Use the **kill toggle** on the back cover whenever you are not scanning. Optional 650 nm safety
  glasses (OD 2+) are listed in [PARTS.md](../PARTS.md).
* The software switches the emitters on only while scanning or recording, when you set them on
  the Device page or press the trigger to aim in the app (the trigger's light switches off by
  itself after 2 minutes, and when a calibration or the self-test starts), during the laser
  calibration and check, for 1 s each in the self-test, and when you press `1`/`2`/`3`/`SPACE`
  in the preview. It switches them off at the end, on errors, on Ctrl-C and when the window
  closes. The firmware also switches them off 1.5 s after the PC stops talking to it.
* With no program talking to the board (none since it was plugged in, or none for 10 s), the
  firmware itself lights every laser and the dots at full power when you press the trigger, as a
  test that the scanner works before any software (firmware 1.4.0 or later). The next press, 2
  minutes, or the first line from a program switches them off.
* The LED + printed mask projector is not a laser, but it is bright: don't stare into it.

## 12. Reference

**Commands**

| Command | Purpose |
|---|---|
| `ohs devices` | list cameras and the Pico's serial port |
| `ohs selftest` | hardware check with a PASS/WARN/FAIL summary |
| `ohs config --init` / `--show` | write the commented settings template / print the settings in use |
| `ohs printables DIR` | board, AprilTags and LED projector mask to print |
| `ohs preview` | live raw/rectified view with laser overlay and depth |
| `ohs record DIR` | raw recording; the trigger or SPACE starts and stops it |
| `ohs calibrate stereo/lasers/imu/check` | interactive calibration (`--from REC` to reuse a recording) |
| `ohs scan` | live scan, always recording (`--mode`, `--process`, `--replay`, `--no-gui`, `--max-frames`) |
| `ohs process REC` | the final mesh (`--quality standard` or `best`), laser points and trajectory |
| `ohs sim DIR` | simulated scan recording |
| `ohs bench` | processing speed and accuracy, CPU against GPU (`--frames`, `--quality`, `--device`, `--json`) |

**Live keys**

| Window | Keys |
|---|---|
| preview | `1` `2` `3` emitters, `SPACE` all emitters, `+` `-` exposure, `s` swap L/R, `l` lines, `d` depth, `r` raw/rectified, `g` guides, `q` quit |
| scan, record | `SPACE` start/stop (same as the trigger), `+` `-` exposure, `q` / `ESC` stop and quit |
| calibrate | `SPACE` capture (imu: start/stop), `q` finish and calibrate, `ESC` abort, `+` `-` exposure |

`--no-gui` replaces the window with a status line per second (the trigger still works; a
calibration capture then finishes with `--views N`), and `--no-pico` runs without emitters, IMU
and trigger. A recording is a plain folder (raw PNG frames,
`imu.csv`, `events.csv`, `meta.json`, `calibration.json`), described in ARCHITECTURE.md section 6.

**Exit codes:** 0 success, 1 error (or a failed self-test or calibration check), 2 wrong usage,
130 interrupted.
