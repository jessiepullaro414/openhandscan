# OpenHandScan

An open-source handheld 3D scanner for car parts that you can build at home: off-the-shelf electronics, a 3D-printed housing and a desktop app that turns what the scanner sees into a mesh you can measure, print or take into CAD. Everything is under the MIT license: the hardware design, the firmware, the software and the docs.

<p>
<img src="docs/images/scanner-lit.jpg" width="49%" alt="The white 3D-printed scanner lying on its calibration board with its four red line lasers and the projector switched on">
<img src="docs/images/scanner-off.jpg" width="49%" alt="The same scanner with the lasers off: two camera lenses in the middle and four laser holders around them">
</p>

*The first unit, printed in ASA: two cameras in the middle, four line lasers around them, a projector at the top and a trigger on the grip.*

> **Status, December 2026: a work in progress.** The first unit is built and scans real parts. The scans below are what it does today, gaps included. See [Where it stands](#where-it-stands).

## What you get

- **A scanner you can build** for roughly $230–300 in parts plus filament: a parts list with links ([PARTS.md](PARTS.md)), print-ready STLs, a wiring drawing and a step-by-step build guide ([docs/BUILD.md](docs/BUILD.md)).
- **No stickers needed.** The scanner follows the part by its shape. Printed marker stickers are an option for large smooth panels such as a door or a hood.
- **OpenHandScan Studio**, the desktop app: calibrate the scanner, watch the scan grow live, make the mesh, clean it, measure on it, compare it with a CAD model, put several scans together, and export STL, PLY, STEP of fitted shapes, or sections as DXF and SVG.
- **Runs on what you have.** It uses a graphics card from NVIDIA, AMD or Intel when there is one and the processor when there is not.
- **Try it without hardware.** The app has a simulator, so you can go through a whole scan before you build anything.

The illustrated [user guide](docs/guide/README.md) covers the app page by page.

## Real scans

<p>
<img src="docs/images/manifold-part.jpg" width="49%" alt="An aluminium intake manifold with four throttle bodies on a shop towel">
<img src="docs/images/manifold-scan.jpg" width="49%" alt="The finished scan of the intake manifold on screen in Studio">
</p>

*An intake manifold with four throttle bodies, and its scan in Studio: 17,841 frames over 5 minutes 14 seconds.*

<p>
<img src="docs/images/cover-scan-detail.jpg" width="32%" alt="A close-up of an engine front cover scan showing the water pump pulley, a hose neck and cast detail">
<img src="docs/images/pulley-scan.jpg" width="32%" alt="The pulley on its own after the rest of the scan was removed">
<img src="docs/images/piston-scan.jpg" width="32%" alt="A shaded render of the scan of two stacked pistons, with gaps where the scanner saw nothing">
</p>

*An engine front cover with its water pump, the pulley cut out of that scan in the app, and two stacked pistons. Nothing in these is filled in or smoothed for the picture.*

More pictures and the story of the build: [Building OpenHandScan, and its first real scans](https://www.jessiescars.com/research/openhandscan-first-scans).

## The app

<p>
<img src="docs/guide/images/scanning-live-view.png" width="49%" alt="Studio during a live scan: the model growing in green, the scanner's position, the camera picture and the distance gauge">
<img src="docs/guide/images/measuring-distance.png" width="49%" alt="Studio's result viewer with two distances measured on a scan">
</p>

*Scanning live and measuring on the result (both on the built-in simulator).*

To install and start it (Python 3.10 or newer; details and Linux in [software/README.md](software/README.md)):

```powershell
py -3.13 -m venv C:\venvs\ohs
C:\venvs\ohs\Scripts\Activate.ps1
cd <repository>\software
pip install -e .[fusion]
ohs app
```

## Where it stands

- **Built and scanning.** The first unit has scanned real engine parts on a bench; the pictures above are from it.
- **Size:** on a stack of two pistons the scanned height agrees with the measured one (about 145 mm), while the upper piston's skirt reads 82.0 mm across against 83.5 mm with calipers: round surfaces come out about 0.7 mm small on each side. That is the main accuracy fault being worked on.
- **Tracking on bare metal:** without stickers the scanner can still lose its place on shiny or plain surfaces, and getting back after that is being improved now.
- **The LED dot projector did not work on the first build.** It lights, but its dots are too dim to show at scanning distance, so every scan here was made without it, from the part's own shape and the laser lines. [docs/BUILD.md](docs/BUILD.md#brighter-led-projector) describes a brighter version (more current, a faster lens); it has not been tried on hardware yet.
- **Checked on a simulator first:** every change to the processing is measured on simulated scans with a known true shape and then on recorded real scans. [software/VALIDATION.md](software/VALIDATION.md) has the numbers (long and technical).

Questions, ideas and bug reports are welcome in the issues.

---

# Building one

![front](renders/front_led.png)

*The design in CAD (two-laser version). Every dimension is a setting in one OpenSCAD file.*

## How it works

| Sensor | Job |
|---|---|
| **Hardware-synced stereo pair** (2× OV9281 global shutter, one USB cable) | Dense depth on every frame, for markerless tracking and fusion |
| **Random-dot pattern projector**, two options: **A** 650 nm dot laser + 10,000-dot DOE, or **B** red LED + printed random-dot mask + 3.6 mm M12 lens | Puts texture on plain surfaces (painted panels, plastic trim) so stereo can match |
| **Cross of line lasers** (vertical sheet at right, horizontal sheet at top) | Laser-plane triangulation for sub-mm accuracy along the "+" |
| **IMU** (6-axis, on the back cover) | Motion prior, which keeps tracking alive through fast moves and featureless spots |
| **Pico microcontroller** | Turns lasers and projector on/off, reads the trigger and the IMU |

**Modes**
- **Markerless (default):** stereo depth plus ICP tracking against a fused model. Fine for parts, brackets, interiors, engine-bay components.
- **Marker-assisted:** stick printed AprilTag stickers (20 mm, made with `ohs printables`) on large smooth areas such as a whole door or hood. They lock out drift over long panels. Same hardware, different software setting.

Laser-sheet geometry: both sheets cross on the centre axis 250 mm in front of the faceplate. The useful range is about 150–400 mm.

![pattern](renders/laser_pattern.png)

---

## Parts to order

**The order list with links is in [PARTS.md](PARTS.md).**

Summary:
- **Optics/electronics:** ELP synced OV9281 stereo camera, 2 line lasers and 1 dot laser (650 nm 5 mW, Ø12 mm), Lasermate DOE-RD10K650, Raspberry Pi Pico, Adafruit LSM6DSOX IMU, 16 mm momentary button, MTS-102 toggle, 3× PN2222 + 3× 1 kΩ (the optional 4-laser variant needs 4 line lasers and two more PN2222 and 1 kΩ: see [4-laser variant](#4-laser-variant-optional)), silicone wire, heat-shrink, micro-USB data cable.
- **Hardware:** 18× M3×5.7 heat-set inserts. **M3×8 flat-head (countersunk)** ×10 for the faceplate and back cover, so they sit flush. Socket-head screws: **M3×10** ×6 (grip→head: 2 from above, 4 through the yoke), **M3×16** ×2 (grip halves). **M2×10** ×3 (laser pinch; ×5 for the 4-laser variant). Also M2×8 ×4 (camera), M2×5 ×4 (Pico) and M2.5×5 ×4 (IMU).
- **Consumables:**
  - **ASA** filament (~350 g). A closed car reaches 70–80 °C; PLA warps and PETG is marginal.
  - **AESUB Blue** vanishing spray, for glossy paint, chrome and black trim.
  - Removable label paper for AprilTag stickers.
  - A Letter frame with real glass for the calibration board.
  - Calipers.

**Tools:** soldering iron (also used to press in the inserts), hex keys, small screwdriver, flush cutters.

**Rough total:** $230–300 plus filament.

---

## Stereo board measurements

ELP doesn't publish the lens spacing or mounting holes, so the **faceplate** is a separate part, and it's the only part that depends on them. Measured on the real board (2026-11-12) and set at the top of `hardware/scanner.scad`:

- PCB 80 × 16.5 mm (`st_board`)
- Lenses 60 mm centre to centre (`st_base`), 14 mm across, 16 mm above the PCB
- Four M2 holes, one per corner, their edges 0.8 mm in from the board edges (`st_holes`)
- Posts 10 mm tall (`st_standoff_h`), so the lenses stand about 2 mm proud of the faceplate and can be turned to focus
- Each lens holder's square base reaches to about 1.1 mm from the centres of the two holes at its end of the board (`st_base_gap`, estimated from a photo) and is about 2.5 mm tall (`st_base_h`). The posts are notched there and stretched away from the lens

If your board differs, edit those values and re-export `faceplate.stl`. The head, grip and back cover accept a board up to about 104 × 38 mm.

---

## Printed parts

STLs are in `stl/` and already oriented for printing. **No supports needed.**

| Part | Orientation | Notes |
|---|---|---|
| `head.stl` **or** `head_led.stl` | front face down | Projector option A or B. ~166 × 138 mm footprint, 36 mm tall. 5 walls, 40 % gyroid. The two cheeks under the camera block (the yoke) clamp the top of the grip. |
| `led_cartridge.stl` | front face down | Option B only: holds the mask, the LED star and the lens holder |

**The build currently follows option B (the LED projector):** print `head_led.stl` and `led_cartridge.stl`. Option A stays available. On the first real build this projector was too dim to be of use (see [Where it stands](#where-it-stands)); the scanner works without it.

Option B parts come in two versions:
- `head_led.stl` + `led_cartridge.stl` fit the **Arducam metal M12 holder** (20 mm hole spacing, 10 mm tall).
- `head_led_cla020.stl` + `led_cartridge_cla020.stl` fit the **Commonlands CLA020** holder.

For a holder of a different height, set `holder_h` in `scanner.scad` and re-export.

The 4-laser variant has its own head files; see [4-laser variant](#4-laser-variant-optional).

| `faceplate.stl` | front face down | Made for the measured ELP board (see above). Four camera posts and two alignment pins point up |
| `back_cover.stl` | outside face down | IMU standoffs and two alignment pins point up; the name is sunk into the first layers |
| `grip_left.stl`, `grip_right.stl` | outer face down | The right half has two pins that locate the left half |

The faceplate and back cover are countersunk for flat-head screws. To keep socket-head screws there, set `flush_screws = false` in `scanner.scad` and re-export those two parts.

**Alignment pins:** the faceplate, the back cover and the right grip half carry printed pins (3 mm and 4 mm) that drop into holes in the mating part, so each part finds its place before the screws go in. One hole of each pair on the head is a short slot, so a slightly shrunk print still fits. If a pin is tight, ream the hole with a 3 mm or 4 mm drill bit by hand.

ASA settings: 0.2 mm layers, enclosure on, no part-cooling fan (or ≤20 %), brim on the head.

---

## Wiring (Raspberry Pi Pico)

**Drawn out in [docs/wiring.html](docs/wiring.html):** the schematic, where each part sits, the pinouts of the transistors, the MOSFET, the toggle and the board, and a checklist to tick off while soldering. It has switches for two or four lasers and for the Pico or the ESP32-S3-Pico. Open the file in a browser. In it, the IMU's ground goes to pin 8, the GND pin next to its SDA and SCL pins.

```
                     ┌── toggle (back cover) ──┬── V-laser  red
Pico VBUS (pin 40) ──┘                         ├── H-laser  red
                                               └── dot-laser red
V-laser black ── C  Q1 PN2222A  E ── GND     B ── 1kΩ ── GP2 (pin 4)
H-laser black ── C  Q2 PN2222A  E ── GND     B ── 1kΩ ── GP3 (pin 5)
Dot-laser black─ C  Q3 PN2222A  E ── GND     B ── 1kΩ ── GP6 (pin 9)
Trigger button: GP15 (pin 20) ── button ── GND (pin 18)    (internal pull-up)
IMU (LSM6DSOX): VIN ── 3V3 (pin 36)  GND ── GND  SDA ── GP4 (pin 6)  SCL ── GP5 (pin 7)
```

- **No Pico at hand?** A Waveshare ESP32-S3-Pico takes the same firmware and the same wiring, on the same pin numbers (see [firmware/README.md](firmware/README.md), "ESP32 instead of a Pico"). Not yet tried on a real board.
- PN2222A pinout is **E-B-C** with the flat face toward you and the legs down. Check the datasheet for the part you actually receive; some "2N2222" parts are C-B-E.
- **Projector option B (LED):** the LED replaces the dot laser and its transistor.
  - VBUS → toggle → LED **+**; LED **−** → 8.2 Ω 3 W resistor → IRLB8721 drain; source → GND.
  - Gate → GP6 directly, plus a 10 kΩ pull-down from gate to GND.
  - The Pico's USB port then supplies ≈0.45 A in total.
  - On the first real build this projector was too dim to show its dots at scanning distance. A 3.9 Ω 5 W resistor and a faster lens should make it brighter (not tried on hardware yet): see [Brighter LED projector](docs/BUILD.md#brighter-led-projector).
- Solder the transistor circuits on a small perfboard scrap, or dead-bug them with heat-shrink, and tuck it inside the grip. The 8.2 Ω resistor gets warm (~1 W), so give it air.
- Wires from the head to the grip run through the slot under the camera: camera USB, 1× +5 V, 3× laser returns, 4× IMU.
- A 6 mm slit joins that slot to the head's back edge. With the back cover off, the wires slide out to the back one at a time, so the head can be swapped for a reprinted one without desoldering anything. The back cover has no bottom-centre screw because the slit runs there. `cable_slit = 0` in `scanner.scad` closes it again.

---

## Assembly

**The full step-by-step guide is [docs/BUILD.md](docs/BUILD.md):** tools, a screw table, what to test before you solder, the wiring order, first power-up, focusing and aiming. The steps below are the short version.

1. **Inserts:** press M3 inserts into the head (6 front, 5 back), into each grip-half ledge (2 + 2 from above, 2 + 2 from the sides), and into the left grip half's bottom bosses (2).
2. **Grip:** screw the Pico onto the standoffs in the right half, with USB pointing down. The 16 mm trigger button sits in the split front hole. Spin its nut down to leave a ~2.5 mm gap under the bezel, then close the halves around it; the right half's two pins find the left half.
3. **Grip → head:** join the halves at the bottom with M3×16 and slide the top of the grip up between the head's two cheeks (the yoke). Drop an M3×10 screw through the pocket floor, behind the cable slot, into each half's ledge (in front of the slot the floor is open for the camera's USB-C plug). Then put 4× M3×10 through the cheeks from the sides. These side screws are what stops the head rocking on the grip.
4. **Line lasers:** slide them in from the back. Focus each one sharp at about 25 cm. Rotate the right laser until its line is exactly **vertical** and the top laser until its line is exactly **horizontal**. Snug the M2×10 pinch screws; don't over-tighten.
5. **Pattern projector, option A (laser + DOE):** drop the DOE disc down the top-arm bore from the back with tweezers so it sits in the recess behind the front lip. Slide the dot laser in until it stops, then pinch. You should see a field of dots on the wall.

   **Pattern projector, option B (LED + mask):**
   1. Cut the cleanest mask from the printed sheet. Lay a 10×10 mm piece of diffusion film in the cartridge's front recess, and put the mask on top of it.
   2. Screw the M12 lens holder over both films from the cartridge's back; this clamps them. Use 2× M2×6 for the Arducam holder, or M1.6×6 for the Commonlands one. If the holder's holes aren't threaded, add nuts on the holder side. Then thread in the 3.6 mm lens.
   3. Slide the cartridge into the projector bay from the back, lens first, and fix it with 4× M2×8 into the ledge.
   4. Solder the two leads to a **+** and a **−** pad on the star's front face (the LED side), on two lobes next to each other. Drop the star into the cartridge's back pocket, LED side first, with those two lobes over the recess beside the notch and the leads out through the notch. Press the heatsink onto it with its thermal tape.
   5. Turn the lens until the dots are sharp on a wall 25 cm away.
6. **Camera:** screw the stereo board to the faceplate standoffs, focus both lenses at about 25 cm, lock them with a dab of nail polish, seat the faceplate on its two pins and screw it on (M3×8 flat-head).
7. **Back cover:** mount the IMU and the kill toggle, wire everything per the diagram, seat the cover on its two pins and close with M3×8 flat-head.

## 4-laser variant (optional)

The standard build has two line lasers. This variant has four: it adds a second vertical-line laser on the **left** of the cameras (the mirror of the right one) and a second horizontal-line laser **low on the right**, beside the grip's yoke, 56 mm below the camera centre. The left vertical line crosses the centre line 250 mm in front of the faceplate, like the right one (it is the exact mirror of it). The low horizontal line points slightly down (5 degrees below straight ahead) and stays below the top one: the two horizontal lines would lie on top of each other on any surface near the point where they meet, so they are aimed not to meet inside the working range (they would meet only about 640 mm out). Build it if you have four laser modules and want about twice the laser points per frame. A line from the left also lights walls that a line from the right leaves in shadow. Other builders can keep two lasers; nothing else changes.

**Two layouts.** The 4-laser head comes in two layouts (`layout4` in `hardware/scanner.scad`); everything else is the same:

| Layout | Head (width × height) | Where the two extra lasers are | Accuracy | Printed? |
|---|---|---|---|---|
| **Wide** (the default, described above) | about 212 × 164 mm | vertical lasers 92 mm beside the camera centre; the second horizontal laser low on the right, beside the grip | the best the four lasers give | its two extra blocks not yet confirmed on a print (below) |
| **Compact** | about 172 × 138 mm | both vertical lasers closer in, 72 mm beside the camera centre (still crossing at 250 mm); the second horizontal laser **above** the cameras, left of the projector, pointing 21 degrees **down** | the vertical lines' points about 6-20 % noisier; the second horizontal line's about 1.3-1.4 times as noisy as on the wide head, about as noisy as the top laser | **not printed yet** |

What the compact head costs: a laser point is where a camera's ray meets the laser's sheet of light, and it is the more exact the farther the sheet runs from the camera that measures it. Moving the vertical lasers 20 mm in shortens that distance: their points are about 6-20 % noisier. The second horizontal laser sits 56 mm above the cameras and points 21 degrees down, more steeply than the top one, so its line always lies below the top line (39 mm apart at 150 mm, 48 mm at 250 mm, 66 mm at 450 mm; the two never meet in front of the scanner) and falls in the lower half of the picture, on the near surfaces. Its sheet runs closer to the cameras than the wide head's low laser does, so its points are about 1.3-1.4 times as noisy (on the simulator, median 0.29-0.32 mm against 0.21-0.26 mm at 640 x 400), with somewhat more of them. A laser on top aimed 5 degrees up, the mirror image of the low one, was tried first and gave a quarter of the points: its line lay high in the picture, on far surfaces. Choose the compact head for a smaller, lighter scanner with nothing hanging beside the grip; choose the wide one for the best accuracy. The app and the calibration need no setting for the layout: the calibration measures where each laser's sheet is.

**Software.** The app and the engine work with four lasers. Before the laser calibration, open **Settings → Line lasers** in the app and choose **Four** (or set `[lasers] lines` in the config file, see [software/README.md](software/README.md)). The calibration then finds one plane for each of the four lasers, and scans use all four. With each laser on its own Pico pin (below; firmware 1.2.0 or later) the calibration lights the lasers one at a time for each view, and **Settings → Line lasers** gives each laser its own brightness. The first real unit is a four-laser build and scans with all four; the accuracy numbers so far are from the simulator: [software/VALIDATION.md](software/VALIDATION.md), "Four line lasers", has the numbers and the limits.

The housing has been printed in ASA and dry-fitted (2026-11-16, see [docs/BUILD.md](docs/BUILD.md)). This variant's two extra laser blocks have not been confirmed on a print yet: their fit is as designed, not as tried. The compact head has not been printed at all.

**Print** the 4-laser head instead of the normal one. The faceplate, back cover, grip halves and `led_cartridge.stl` are the same as in the standard build, for both layouts. Orientation and print settings are the same too.

| Your build | Head file: wide layout | Head file: compact layout |
|---|---|---|
| Option B, Arducam metal holder (the build this guide follows) | `head_led_4laser.stl` | `head_led_4laser_compact.stl` |
| Option B, Commonlands CLA020 holder | `head_led_4laser_cla020.stl` (with `led_cartridge_cla020.stl`) | `head_led_4laser_compact_cla020.stl` (with `led_cartridge_cla020.stl`) |
| Option A (laser + DOE) | `head_4laser.stl` | `head_4laser_compact.stl` |

**Wiring.** Each laser gets its own PN2222A, its own 1 kΩ base resistor and its own Pico pin. Add these to the diagram above:

```
V2-laser black ── C  Q4 PN2222A  E ── GND     B ── 1kΩ ── GP0 (pin 1)
H2-laser black ── C  Q5 PN2222A  E ── GND     B ── 1kΩ ── GP1 (pin 2)
```

- This needs firmware 1.2.0 or later (`firmware/main.py`): its `EMIT` command takes a level per laser. On the ESP32-S3-Pico the same pins 1 and 2 are GPIO11 and GPIO12.
- Why its own pin: each laser can then have its own brightness, and the laser calibration lights one laser at a time, which separates the two lines of a kind without guessing (on the simulator about twice as accurate: [software/VALIDATION.md](software/VALIDATION.md), "Four lasers, one at a time").
- An earlier build of this variant joined Q4's 1 kΩ to GP2 and Q5's to GP3. That still works: in **Settings → Line lasers** switch off **Each laser has its own wire**, and the two lasers of a kind are then lit and calibrated together, as before.

- V2 is the left vertical laser, H2 the second horizontal one (low on the right on the wide head, top left on the compact one, below the top line in the picture on both). Their red wires join the toggle's output with the others, in the head.
- That is two more PN2222A and two more 1 kΩ resistors: 5 of each with option A, 4 of each with the LED projector (option B), where a MOSFET drives the LED in place of Q3. Solder Q4 and Q5 on the same perfboard scrap as the others.
- Each laser draws a few tens of mA, so the two extra ones add that much on top of the ≈0.45 A given above for option B.
- Two more laser return wires run from the head to the grip through the slot under the camera. The guide's count of 3× laser returns becomes 5×.

**Assembly.** Do steps 1 to 7 as above, with these differences in step 4:
- **Left vertical laser:** slide it in from the back, like the right one. Pinch it with an M2×10 screw from the **top**. Turn it until its line is exactly vertical.
- **Low horizontal laser:** it sits in the block that hangs below the camera block on the right, next to the yoke. Slide it in from the back and pinch it with an M2×10 screw from the **outside** (from the right). Turn it until its line is exactly horizontal.
- The wire channels on the back face lead each new laser's wires to the stereo opening and on to the slot.
- **Long hex driver:** the right yoke cross screws (the two M3×10 on the right side) now sit behind the low laser block. Their tunnel runs on through that block, and the screw heads are about 52 mm inside it. You need a 2.5 mm hex driver with at least 55 mm of shaft. The left side is unchanged.

![front, 4 lasers](renders/front_led_4laser.png)
![rear, 4 lasers](renders/rear_led_4laser.png)

## In-car notes

- Store the scanner in a bag in the trunk or footwell, not on the dash.
- Heat cycles can shift lens focus slightly, so re-run the 1-minute calibration check before an important scan.
- Use AESUB Blue on glossy or dark surfaces. On whole doors or hoods, add a few AprilTag stickers and use marker mode.

## Files

- `hardware/scanner.scad`: single parametric source for every part (all dimensions are at the top). `projector = "led"` (option B) is the default; set `projector = "laser"` for option A. `lasers = 4` makes the 4-laser variant, and `layout4 = "compact"` its compact head (see above).
- `stl/`: print-ready parts
- `renders/`: previews
- `docs/guide/`: the [user guide](docs/guide/README.md) of the desktop app, with pictures
- `docs/codemap/`: a map of the code for finding and fixing a fault. Open `codemap.html` in a browser; `node docs/codemap/build.mjs` builds it again after the code changes

License: MIT (see [LICENSE](LICENSE)). It covers the hardware design, firmware, software and docs.
