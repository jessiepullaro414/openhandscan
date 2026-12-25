# Set up and calibrate the scanner

This page walks through the Setup wizard step by step: connecting the scanner, testing it, printing the targets and calibrating it. It also covers the calibration status the app shows after each connect, and the Device page.

On this page:

- [What setup and calibration are](#what-setup-and-calibration-are)
- [The Setup overview](#the-setup-overview)
- [Step 1: Connect](#step-1-connect)
- [Step 2: Self-test](#step-2-self-test)
- [Step 3: Print targets](#step-3-print-targets)
- [How the calibration steps work](#how-the-calibration-steps-work)
- [Step 4: Cameras](#step-4-cameras)
- [Focus the lasers (optional)](#focus-the-lasers-optional)
- [Step 5: Lasers](#step-5-lasers)
- [Step 6: Motion sensor (IMU)](#step-6-motion-sensor-imu)
- [Step 7: Calibration check](#step-7-calibration-check)
- [Calibrate in one recording (new)](#calibrate-in-one-recording-new)
- [Read a calibration result](#read-a-calibration-result) and [go back to the previous calibration](#go-back-to-the-previous-calibration)
- [Done: scan your first object](#done-scan-your-first-object)
- [The calibration status after connecting](#the-calibration-status-after-connecting)
- [The Device page](#the-device-page) and [replay a recording](#replay-a-recording)
- [Messages on this page](#messages-on-this-page)

## What setup and calibration are

**Calibration** measures your scanner's own geometry: exactly how its two cameras sit and how their lenses bend the picture, where each laser line lies, and how the motion sensor is mounted. The app needs it to turn pictures into millimetres. You calibrate once after building the scanner, and again when something moved (a knock, a lens refocused, a laser re-aimed).

The wizard has seven steps. Open it with **Setup** in the sidebar.

| Step | What it is for | About |
|---|---|---|
| **Connect** | Studio needs to see the scanner's cameras and its control board (Pico or ESP32) before anything else. | 1 min |
| **Self-test** | A short hardware check catches wiring and camera problems before they spoil a calibration. | 1 min |
| **Print targets** | Calibration measures against the printed board, so the print must be exactly the right size. | 5 min |
| **Cameras** | Calibrates the two cameras: the base of every millimetre the scanner measures. | 5 min |
| **Lasers** | The laser lines give precise extra points, even on black and glossy paint. | 3 min |
| **Motion sensor (IMU)** | The motion sensor keeps tracking steady on fast sweeps and plain surfaces. | 2 min |
| **Calibration check** | A two-minute check that the saved calibration is still valid after a knock or a hot day in the car. | 2 min |

There is also a new way that does steps 4, 5 and 6 together: [Calibrate in one recording](#calibrate-in-one-recording-new). Use whichever you like.

You can scan once the **Cameras** step is done. The other steps make scans better. Every step can be redone on its own.

You can run the whole wizard with the simulator first (see [getting-started.md](getting-started.md#try-the-simulator)). While the simulator is connected, the wizard shows a **Simulator** chip: it calibrates the virtual scanner into a file of its own, and your real scanner's calibration is never touched.

## The Setup overview

**Setup** in the sidebar opens the overview, titled **Set up your scanner**.

![The Setup overview with the step list on the left, the progress ring and the seven step cards](images/setup-overview.png)

*The Setup overview before any step is done: 0 of 7 steps, about 19 minutes.*

On the left, a list of the steps stays in view on every Setup page, with the state of each step; click one to open it. The overview itself shows:

- a ring with how many steps are done, how many are left and about how long they take, and the next step with why it matters;
- **Start setup** or **Continue setup**, which opens the first step still to do. When every step is done it shows **Scan your first object** and **Run the check** instead;
- the calibration status strip (see [The calibration status after connecting](#the-calibration-status-after-connecting));
- **The steps**: one card per step with its state and a button (**Start**, **Continue**, **Redo**, **Fix** or **Open**);
- **Calibrate in one recording**: a new way to do steps 4, 5 and 6 together (see [below](#calibrate-in-one-recording-new));
- **Calibration file**: where the calibration is saved, when, the previous version, which parts are calibrated, the image size, the distance between the cameras, and the board;
- **Reminder**: the switch **Show the setup card on Home**;
- **Advanced: the same steps from the command line**: the `ohs` command for each step, with a copy button.

A step's state is one of:

| State | Meaning |
|---|---|
| **Done** | The step is complete. |
| **To do** | Not done yet. |
| **Needs attention** | Done, but with a problem: for example a self-test with warnings, or a calibration check that failed. |
| **Optional** | Not needed here. **Print targets** is optional with the simulator, whose board is virtual. |

Each step page has a footer with a back button named after the step before it (for example **Back: Connect**; on the first step, **Overview**), and a next button named after the step after it (for example **Next: Self-test**), or **Skip for now** while the step is not done. You can come back to a skipped step any time.

## Step 1: Connect

This step finds the scanner and connects it.

![The Connect step with the scanner connected, the cameras found and the control board](images/setup-connect.png)

*The Connect step with the cameras found and the control board connected.*

**Check the scanner works first, without the app.** With firmware 1.4.0 or later, plug the control board in, keep Studio and every other program off the board (after closing one, wait 10 s; right after plugging in the test works at once), point the scanner at a wall (never at a face: the lasers are Class 3R) and press the trigger. Every laser and the dots light at full power; press again and they go off (they also go off by themselves after 2 minutes). If nothing lights, check the kill toggle on the back cover first. As soon as Studio connects it switches them off and takes over the trigger.

1. Plug the scanner's camera cable into a USB 3 port, and the control board into any USB port.
2. Press **Connect the scanner** (or **Switch to the scanner** if the simulator or a replay is connected).
3. Check the three rows under **Your scanner**:
   - **Cameras**: the camera name, its size and frame rate;
   - **Control board firmware**: the firmware version and its serial port;
   - **Motion sensor (IMU)**: **Streaming** when it works.
4. If something is wrong, fix it and press **Reconnect**.

Under **Cameras found** the app lists every camera of the computer. The scanner's stereo camera shows one wide side-by-side picture (2560 × 800) and is marked **Looks like the scanner's cameras**. If the wrong camera is in use, press **Use this camera** on the right one; the chosen camera shows **Selected**. Press **Refresh** to look again.

**Swap left and right**: turn this on only if the camera calibration says left and right are swapped. It takes effect on the next connect.

**Pictures upside down?** If both cameras sit upside down in your scanner, turn on **The cameras are mounted upside down** in [Settings, Cameras](settings.md#cameras). The two pictures then swap places and are shown upright, and the hints of the calibration steps say left, right, up and down as you see them. Do not use **Swap left and right** for this.

Studio saves the camera you pick and the swap setting to the settings file (`~/.ohs/config.toml` by default). After a change, a box says **Reconnect to use the new camera settings**.

Under **Control board (Pico or ESP32)** you see the serial port and the firmware. If the board is missing or answers with the wrong firmware, open **Flash or update the firmware**. It explains how to install MicroPython, copy the two firmware files with `mpremote`, and connect again. The full guide is [firmware/README.md](../../firmware/README.md).

**With an ESP32 board.** The flashing steps in the app are for a Raspberry Pi Pico only (the `.uf2` file, the BOOTSEL button, the `RPI-RP2` drive). For an ESP32 follow "ESP32 instead of a Pico" in [firmware/README.md](../../firmware/README.md): you flash MicroPython with `esptool` instead, then copy the same two firmware files with `mpremote`. The wiring uses the same physical pins as on a Pico, but the GPIO numbers differ. The self-test's wiring hints give the physical pin first (pin 6, pin 7, pin 20), with the Pico's name beside it; a message that gives only a name (GP4, GP5 and so on) means the Pico's. The firmware README notes that the ESP32 has so far been tested only with a simulated board.

**No hardware yet? Try the simulator.** The card at the bottom connects the simulator with **Use the simulator**.

## Step 2: Self-test

The self-test checks the cameras, the control board and motion sensor, the lasers and dots, and the trigger.

> **Laser safety.** The test turns each laser on. Point the scanner at a wall 200 to 400 mm away and never look into the beams. See [scanning.md](scanning.md#laser-safety).

1. Connect the scanner (or the simulator) first.
2. Point the scanner at a wall 200 to 400 mm away.
3. Press **Run self-test**. It takes about 25 s with the scanner, a few seconds with the simulator.
4. Watch the wall: each laser and the dots turn on for a second.
5. When the panel says **Your turn**, do what it asks, for example press and release the trigger.

The simulator has no lasers, control board or trigger, so the test skips them there.

![The self-test results with each check grouped by part](images/setup-self-test.png)

*Self-test results, grouped by part: here the demo's run, with two warnings.*

The result's heading is one of:

| Heading | Meaning |
|---|---|
| **Everything works** | Every check passed. |
| **Works, with warnings** | At least one check has a warning. |
| **Something needs fixing** | At least one check failed. |

Each check has a status: **PASS**, **WARN**, **FAIL**, **SKIP** (not tested here) or **INFO**. The checks are grouped under **Cameras**, **Control board and motion sensor**, **Lasers and dots** and **Trigger**. A check with a problem has **How to fix**; it opens by itself for a failed check. After a fix, press **Run the self-test again**.

## Step 3: Print targets

The calibration measures your scanner against a printed board, so the print must be exactly the right size.

1. Choose the paper size: **Letter** or **A4**.
2. Press **Make the printables**. The app makes, as PDFs at their true size:
   - the calibration board (a ChArUco board with a 100 mm scale bar);
   - the AprilTag stickers, for scanning in marker mode (see [scanning.md](scanning.md#tags-for-large-plain-parts));
   - the LED projector mask, only for option B, the dots made by an LED and a printed mask;
   - the same mask as a Gerber file (**Projector mask film**), for a photoplot service that makes a sharper film mask.
3. Press **Download** on each file, or **Open folder**. **Make again** makes the files anew.
4. Print following the rules under **Before you print**:
   - **Print at 100 %, "actual size"**. Never "fit to page" or "shrink to fit".
   - **Matte paper**. Use matte label paper for the tags.
   - **Glue the board flat** to glass (a picture-frame glass) or a flat tile, with no bubbles.
5. Measure the 100 mm bar under the board with calipers, between its outer edges.
6. Type the reading under **Your calipers read** and press **Check**.

Within ±0.3 % (99.7 to 100.3 mm) the print is fine: the box says **The print is the right size**. If it is off, the box shows how far (for example **+1.2 % off**) and offers:

- **Reprint at 100 %**: the cleaner fix;
- **Use my measurement** (only for a small error): the app scales the board for calibration only; printing stays as it is.

Making the files for another paper size also sets the board's paper size for the laser calibration. With the simulator this step is optional.

## How the calibration steps work

Steps 4 to 7 all work the same way.

> **Let the scanner warm up first.** Connect it and let it run for 20 to 30 minutes before you calibrate. The cameras warm the scanner by a few degrees in that time, and a calibration made cold does not fit the scanner warm. The cameras also cool within minutes: after a break with the scanner disconnected, give it 10 to 15 minutes again, and scan in the same state you calibrated in. If you start the camera step, the laser step or the check while the scanner is still warming up, or just after connecting, the app tells you how long to wait. You can carry on anyway.

1. The step page shows **How it works** and **You need:**. Read them, then press the start button.
2. A capture screen opens with the live camera picture (both cameras' pictures for the camera calibration), a side panel and a strip of the views taken so far.
3. You show the printed board to the scanner. A **view** is one captured picture of the board.
4. When you have enough views, press **Finish & calibrate** (or **Finish & check**). The app works out the calibration.
5. The result shows a grade and plain advice. You save it, add views, or start over.

![The Cameras step while capturing: both pictures with the board, the coverage map, the blue box in one picture, and the side panel with the checklist What a good result needs](images/setup-cameras-capture.png)

*Capturing views for the camera calibration in the demo. The checklist on the right shows what is already good.*

### The capture screen

The live picture shows the corners the app finds on the board. A coloured **coverage map** shows which parts of the picture already have board corners from earlier views; you can hide it with the grid button at the top.

For the camera calibration both pictures count the same. A blue box shows where to put the board next. It can be in the left or the right picture: it goes where a picture lacks views most. When only one picture lacks that place, the hint names it, for example **Move the board to the top-left corner of the right picture**. When one picture shows less of the board than the other, that picture says **Part of the board is missing here**.

Below the picture a line tells you what to do:

| Line | Meaning |
|---|---|
| **Show the board to the camera** | No board is found. |
| **Move the board to a new spot** | The board is found, but this spot is already covered. |
| **Good spot: hold still to capture** | Hold the board still; with auto-capture on, the view is taken by itself. |
| **Hold still… the view is taken when the ring is full** | Auto-capture is counting down. |
| **Good spot: press Space to capture** | Auto-capture is off: press **Capture**, Space or the trigger. |
| **Plenty of views: press Enter to calibrate, or keep adding** | You have the recommended number of views. |

When the app knows why the board cannot be captured where it is, the line gives that reason instead, for example **Hold still**, **Too close to view 3: move or tilt the board** or **View 4 captured: move the board to a new place**. (The demo's wording differs a little, for example **Hold still: the board is moving**.)

The line turns green, and the ring fills, only at a spot that would give a new view. At a spot too close to a view you have, the line says so and nothing is taken. Move or tilt the board.

The side panel shows:

- **Views**: how many you have against the recommended range. **Finish unlocks at** the minimum. The label changes from **Usable** to **Enough** to **Plenty**.
- **What a good result needs** (camera calibration only): a checklist with the rows the result is graded on, and the same limits. See [The checklist of the camera step](#the-checklist-of-the-camera-step).
- **Laser lines** (lasers and check only): for each laser line, how many points lie on the white paper and whether it is **on margin** or **missing**. Each line needs 15 or more points on the white paper around the squares.
- **Coverage**: the share of each picture that had board corners in at least one view. Aim for more than 60 %. The lens edges distort most, so they need views too.
- **Variety**: how many views you have per tilt (**Flat**, **Left**, **Right**, **Up**, **Down**) and per distance (**Near**, **Mid**, **Far**). A dashed amber chip is still missing. For the camera calibration a view counts as tilted from 20°.
- **Board**: the board's distance in mm, its tilt, and how many corners both cameras see. The bar shows the distance to aim for. For the camera calibration the tilt turns green from 20°.

The controls:

| Control | Key | What it does |
|---|---|---|
| **Auto-capture** | | When on, a view is taken when the board is steady at a new spot. When off, you press **Capture** per view. |
| **Capture** | Space, or a short press of the trigger | Takes a view now, if it can be used. |
| **Finish & calibrate** / **Finish & check** | Enter, or a long press of the trigger | Works out the calibration from the views. |
| **Undo last** | Backspace | Deletes the last view. |
| **Cancel** | Esc | Ends the session, after asking. Captured views stay on disk. Your saved calibration does not change. |
| **Keyboard shortcuts** | ? | Shows the keys. |

To delete any other view, press × on it in the strip at the bottom. A speaker button at the top turns the click on each capture on or off.

If a view is refused, a note says **Not captured:** and why.

### The checklist of the camera step

**What a good result needs** lists the rows the camera calibration is graded on:

| Row | Green when |
|---|---|
| **How well the corners fit** | Under 0.5 px. |
| **Coverage, left camera** | The board corners reached more than 60 % of the left picture. |
| **Coverage, right camera** | The same for the right picture. |
| **Views used** | 12 or more views were usable in both pictures. |
| **Largest tilt** | At least one view is tilted 20° or more. |
| **Left/right height mismatch** | Under 0.3 px. |
| **Scale error** | Within ±0.5 %. When it cannot be measured, it does not stop a good result. |

From 4 views on, the app works the calibration out again after every view you take or delete. This takes under a second. Until it is done, the rows are estimates: they are dimmed and never count as green. The line under the checklist then says **Working out what the views so far give…**.

When every row is green, the line says **Everything is green: the result will be good. Press Enter, or keep adding views.** This is a promise: a result with every row green is graded good or excellent. Before that, the line says **When every row is green, the result will be good.**

Some rows wait:

- Before 4 views, **How well the corners fit**, **Left/right height mismatch** and **Scale error** say **after 4 views**.
- On a first camera calibration the app does not know your lenses yet. The tilt is then shown only from the first working out, at 4 views. Until then the **Largest tilt** row says **after 4 views** and the board's tilt is shown as –.
- If the views do not give a calibration yet, the rows say **not worked out yet**. Add views at new places and tilts.

If the cameras are swapped, the checklist has one more row, **Left and right cameras**, in red. The hint then says **Left and right cameras are swapped: turn on “Swap left and right” in Setup, Connect, connect again and start over**.

The hint follows the checklist. Once you have 4 views and none is tilted 20° or more, the hint asks for the tilt first, for example **Tilt the top of the board away from the scanner, about 30° (4 tilted views to go, one per direction)**. While a row is red, the hint says what to do for that row. For a coverage row it names the place and the picture, for example **Move the board to the top-right corner of the left picture: its corners have not reached there yet**.

The views in the strip at the bottom are checked too:

- A view that fits much worse than the others is marked bad as soon as the app has worked the views out. The hint says **View 4 fits much worse than the others, perhaps blurred: remove it with its × in the row of views below**.
- A view taken with Space while the board or the scanner moved carries the warning **The board or the scanner was moving when this view was taken, which can blur it**. The view is kept. Remove it if the checklist turns red.
- A view where one picture shows less of the board carries **Part of the board is missing in the right picture** (or left).

## Step 4: Cameras

The camera calibration (also called stereo calibration) measures the two cameras. Every other step builds on it.

You need the printed board, glued flat to glass. The lasers and dots stay off.

1. Press **Start camera calibration**.
2. Hold the board 200 to 500 mm in front of the scanner, facing it.
3. Follow the blue box in either picture: it shows where to put the board next.
4. Tilt the board when asked, about 30°: top away, bottom away, left side farther, right side farther.
5. Hold still: the ring fills and the view is taken by itself (or press Space).
6. Cover every corner and edge of both pictures, near and far.
7. When every row of **What a good result needs** is green, press Enter (**Finish & calibrate**). The result will be good. You can keep adding views first, up to 25.

> **Saving a new camera calibration keeps the lasers and the motion sensor.** Both are measured from the cameras, so the app works them out again with the new cameras, from the views you recorded in the Lasers step and the recording of the Motion sensor step. This adds up to a minute to **Finish & calibrate**. The result page says for each what was done, for example "The laser calibration was carried over to the new camera calibration: it was worked out again from your laser views of 23:22 and came out usable." When a part cannot be carried over (its recording is gone or no longer gives a usable result, and the cameras changed too much to move it over), the result page says so, the step shows **To do** again, and the Scan page reminds you before you start a scan. Notes that need nothing done are shown as information; a note that asks for a step again (for example "Calibrate the lasers again (step 5)") is shown as a warning with a button to that step.

## Focus the lasers (optional)

Sharp, thin laser lines measure better. This page helps you turn each laser's lens until its line is as thin as it gets. In the step list it sits between **Cameras** and **Lasers** as **Focus the lasers**, marked **Optional**: it has no number and is not one of the seven steps. The Lasers step also offers it, in the note **Lines thick or fuzzy? Focus the lasers first**.

You need the real scanner with its control board, a sheet of plain paper and your fingers on each laser's lens. No calibration is needed first. Allow about 1 minute a laser. Do it before the Lasers step, or redo the Lasers step afterwards: focusing moves the lines a little.

> **Laser safety.** The lasers switch on, one at a time. They are Class 3R: aim the scanner at a plain matte surface about 30 cm away, never at eyes or anything shiny.

1. Lay a sheet of plain white paper flat, or use a matte wall, about 30 cm in front of the scanner. Hold the scanner still and keep the paper where it is. The paper must be blank: on a printed pattern, such as the calibration board, the app reads no width and says **The surface is not plain: aim the line at blank white paper**.
2. Press **Start focusing**. One laser lights, and the panel says which, for example **Laser 2 of 4, a level line** (or **an upright line**). The name tells you the direction the line draws, so you can find the laser that makes it.
3. Turn the lens at the front of that laser slowly. **Width now** shows the width of its line in pixels of the camera's picture, with **Best** and **First** under it. Watch the width, or just listen: a tone rises as the line gets thinner. **Mute the tone** switches it off.
4. When the panel says you passed the best, turn back a little. Then press **Next laser**, or the trigger. To go back to a laser, click it in the list **The lasers**.
5. On the last laser the button reads **Finish**. The end screen, **Focusing is over**, lists each laser's **First** and **Best** width and how much thinner it got. A note under the title says what the scanner reported about its lasers: normally **The scanner confirmed the lasers are off**.
6. Do the two things under **Before you scan**: fix each focus ring so it can't turn (a small dab of hot glue or nail polish where the lens meets the laser), then redo the [Lasers step](#step-5-lasers).
   Look at each line's direction too while its laser is lit: a laser beside the cameras must draw an upright line, a laser above or below them a level line. If one is turned the wrong way, loosen its clamp screw and rotate the whole laser in its holder.

There is no width to reach: the thinnest line your lasers give is the goal. As an example, on one scanner the lines went from 11 to 14 px wide to about 4 px.

While the step runs:

- A hand in the beam shows **Line hidden**. That is not an error; the width comes back when the line is on the paper again.
- The picture is dark, as in the Lasers step, so the line stands out. If the line floods the picture the camera is turned down by itself: give it a moment.
- **Stop: every laser off**, the Esc key, leaving the page and closing the app all end the step with every laser off. Left alone for 10 minutes it ends by itself (**Laser focusing ended by itself after 10 minutes without a press.**).
- Enter does the same as **Next laser**.
- Opening another calibration step meanwhile shows **Laser focusing is running**, with **Open it** and **Stop it and start** the other step. One step runs at a time; stopping switches every laser off, and the focus you set stays.

If the end screen says **The lasers may still be on** or **Check that the lasers are off**, or stopping fails with **Couldn't stop laser focusing**, look at the scanner. If a laser still shines, flip the kill toggle on the back cover or unplug the scanner's USB cable.

With the simulator the page opens, but the simulator draws every line at one width, so the width never changes there. Try the step on the real scanner.

## Step 5: Lasers

The laser calibration finds where each laser line lies, so its points can be measured in millimetres. It needs the camera calibration.

> The line lasers switch on during this step. They are Class 3R: never look into the beams, and keep them pointed at the board.

1. Press **Start laser calibration**.
2. Hold the board so every laser line crosses the white paper around the squares (the margin). Lines on the black and white squares are not used.
3. Take two views near (about 200 mm, 8 in) and two far (about 420 mm, 16 in), each at a different tilt, and one in between. The near and far views are what makes the depth right: with views at one distance only, a small error in a laser's tilt does not show.
4. **Views per laser** in the side panel lists each laser with its views near, in the middle and far, and after 4 views with its line how far off its depth may be. Nothing there stops you: it shows which laser would gain from another view.
5. At 5 to 10 views, press Enter. At 10 views the line at the top still names a near or far view that is missing, and a view there is taken by itself.

The result is **Good** only when every laser was seen near and far and its views agree. If one end is missing it says **Not enough views yet**: press **Add more views** and take the view it asks for, or save it anyway. Lasers calibrated with an older version are judged again when Setup opens. If it says **Judged again with today's stricter check: poor**, do the Lasers step again. You can still scan until then.

Close up, the board may sit anywhere in the picture. If a laser line misses the white margin there, tilt the board a little.

You may hold the scanner in your hand for this step, with the board lying on the table. When the line says **Hold still**, keep the scanner steady for a moment: a slow sway of the hand is fine, a quick move is not.

With the 4-laser build (see [settings.md](settings.md#line-lasers)) every view needs all four lines on the margin. When each laser has its own wire, a capture then lights the lasers one at a time for a moment. A small drift of the hand meanwhile is fine, but every line must stay on the margin. If a line leaves the margin while the lasers take turns, the view is refused, for example **Not captured: the laser switched on as second vertical showed no line on the white margin while it was lit alone.** Keep every line on the paper around the pattern until the view is captured. If the scanner or the board moved far meanwhile, for example because the scanner was still coming to rest, the view is refused with **Not captured: the scanner or the board moved while the lasers took turns.** A quick move or a shake meanwhile would blur the lines, so it is refused too (**...moved too fast while the lasers took turns**). Each line is named by the direction it draws, not by the wire it is on: if your lasers are wired in another order than the settings say, the app tells you once (**The lasers are wired in another order than the settings say**) and calibrates them right. Which direction each wire draws is fixed by the first view: a later view where a line reads as the other direction (the scanner held on its side, say) is refused with **Not captured: a laser line was read as the other direction this time**; hold the scanner level and capture again. Two lasers draw lines in the same direction: the app counts them during capture and tells them apart after this calibration. The side panel may say that two lines run into each other at a certain distance; if one goes missing there, hold the board a little nearer or farther.

The picture gets darker while this step runs. That is intended: the app sets a short camera exposure, so the laser lines stand out on the white paper (under the camera's automatic exposure the paper is nearly white and the lines cannot be read). While you capture, the app makes the exposure a little shorter when the paper is too bright and a little longer when it is too dark. If the board stays too dark even at the longest exposure the step uses, a notice says **The board is too dark even at the longest exposure the laser step uses. Switch on more light in the room.**, and while the board is not found the line says **Too dark: switch on more light**. When the step ends in any way (saved, cancelled, or the scanner stopped), the camera goes back to its usual exposure, so your scans are not dark. The exposure is the setting `[camera] calib_exposure` in the configuration file (`-6` by default; `"off"` leaves the camera alone).

The app can also dim the lasers when the lines are overexposed, but this is off by default, because the fast switching it uses can disturb the control board's USB link on some builds. To switch it on, set `[emitters] auto_level = true` in the configuration file. It then dims the lasers when the lines are wide bright bands and brightens them again if they get too faint, never above their usual level. A notice says so once, for example **Laser brightness set to 12 % for this step so the lines are not overexposed.** The brightness it sets holds for the rest of this step, and nothing is saved. If the control board switches the lasers off by itself, or you change their levels during the step, the app stops setting the brightness for the rest of the step.

If no view is taken, the app may name the cause instead of the margin:

- **2 vertical laser lines are in view, but the app is set up for 1**: your scanner has more lasers than the setting says. If it has four line lasers, set **Line lasers** to **Four** in [Settings](settings.md#line-lasers), then start this step again.
- **The vertical laser line is too wide to measure: out of focus** (with `auto_level = true`): the line stays wide even at the lowest brightness, or it is wide without being overexposed. Focus the laser with [Focus the lasers](#focus-the-lasers-optional), or by eye: turn its focus ring until its line on a wall 25 cm away is thinnest (build guide, step 14).
- **The laser lines are too faint against the paper: there is too much light on the board** (with `auto_level = true`): the lasers are at their full level and the paper is nearly white in the picture, so the lines cannot stand out. Dim the room lights or shade the board.
- With `auto_level = false` (the default), a wide line is **too wide to measure: too bright or out of focus**. Cancel this step, lower the laser's **Brightness** in [Settings](settings.md#line-lasers) (4-laser build; it cannot change during a calibration), then start the step again. If the line stays wide, focus the laser as above.

When the step is done, the result also says whether each laser can measure depth at all. A laser beside the cameras must draw an upright line, and a laser above or below them a level line: a line that runs along the row of the two cameras looks the same from both, so it fixes no depth. The result is then **Poor**, with a red row for that laser and the sentence **The horizontal laser's line runs level with the cameras, so it cannot measure depth. Loosen its clamp screw, rotate the whole laser (not its lens) a quarter turn in its holder so its line is upright, tighten the screw, then calibrate the lasers again.** The clamp screw is the small pinch screw beside the laser; the lens at the front is the focus, leave it alone. The Setup page's laser step shows the same warning. Until you fix it, scans take no points from that laser (the other lasers work as before), and a scan's report lists it as left out. A laser whose sheet passes close to the cameras without running through them gets a tip that it measures depth less precisely.

The result also says when a laser's views do not agree with each other. Every view must find the laser's line on the same sheet of light. When two or more of a laser's views, and at least a fifth of them, have most of their points off the sheet the other views share, the result is **Poor** and the advice names the laser and the views: **The second horizontal laser's line did not stay on one sheet between views: in views 1, 2, 3 and 4 it lies on a sheet turned 3.0° against the one the other 9 views share. These views cannot tell which sheet is right, so the second horizontal laser is not calibrated well. Do the Lasers step again.** When the views that are off do not share one sheet of their own, the advice reads **The vertical laser's views do not agree on where its sheet is** instead, with the same views named. Press **Start over** and take the views again. Two things to look at first: that the laser cannot turn in its holder, and that its line does not run along the edges of the board's squares in the views. A single view that does not fit is not counted here: it gets the advice **Drop the 1 view that did not fit and calibrate again.** as before.

A view can also be taken with the warning **More laser lines are in view than the app is set up for**: your scanner lights four lines but **Line lasers** is set to **Two**. If it has four line lasers, set **Line lasers** to **Four** in [Settings](settings.md#line-lasers) and take the views again.

## Step 6: Motion sensor (IMU)

The motion sensor (IMU, on the control board) measures how the scanner turns. Calibrating it lets the app use it to keep tracking steady. It needs the camera calibration and the control board. Tracking works without it, so you can skip this step.

1. Put the board where the camera sees it: propped on a table is fine.
2. Press **Get ready**. The screen says **Put the board in view, then press Start**.
3. Press **Start** (or Space, or the trigger) and hold the scanner still. A countdown says **Hold still** for 2 seconds.
4. When it says **Rotate slowly about all three axes, ±20–40°**, turn the scanner slowly about all three axes, keeping the board in view.
5. **Stop** unlocks after the minimum time shown on the ring. Press **Stop**, or wait: it stops by itself at the end of the ring.
6. Press **Calibrate** (or Enter), or **Record again**.

While you record, the side shows:

- **Board seen**: the share of frames with the board in view. Keep it above 80 %; the app compares the motion sensor with it.
- **Turn rate**: **Still**, **Moving: hold still**, **Rotate a bit more**, **Good pace** or **A little slower**.

## Step 7: Calibration check

The check compares the saved calibration with what the scanner sees now. It never changes the calibration; it only reports. Run it before an important scan, or after a knock or a hot day in the car.

> The line lasers switch on during this step.

As in [Step 5](#step-5-lasers), the picture gets darker while the check runs: the app sets a short camera exposure so the laser lines can be read, and puts the usual exposure back when the check ends.

1. Press **Start calibration check**.
2. Show the board at 3 to 5 different distances, with every laser line on its white margin.
3. Press Enter (**Finish & check**).

The result is one of four:

| Result | Meaning | What to do |
|---|---|---|
| **Calibration valid** | The cameras and the lasers match the saved calibration. | Nothing: scan away. |
| **Usable: Make mesh can correct the height between the cameras** | Everything passed, except that the left and right pictures are 0.3 px to under 0.6 px apart in height. Make mesh corrects this from each scan's own laser lines when the scan shows enough of them (not at Preview quality). The live view and live tracking still use the stored calibration. The calibration status then shows **Check recommended for the cameras**, not **Recalibration required**. This needs a horizontal laser calibrated and `self_calibrate` on (in `config.toml` under `[process]`, on by default). From 0.6 px, without those two, or when anything else fails in the same check, the check fails as before. If the lasers were not checked as well, the result reads **Height mismatch, lasers not checked**: run the check again with the lasers on. | Nothing, or redo the Cameras step when you want the live view and live tracking at their best. |
| **The calibration needs attention** | Something moved. The advice says which step to redo. | Follow the advice. |
| **Cameras fine, lasers not checked** | The cameras match the saved calibration, but the check saw no laser point, so it could not judge the lasers. This is neither a pass nor a failure. The calibration's age is not reset, and no **Recalibration required** appears for it. | Turn the lasers on, hold the board so each laser line crosses the white margin around the pattern, and run the check again. |

Press **Done** to close the result, or **Run the calibration check again**. A check result cannot be saved, because nothing changes. On the Setup overview, the check step then reads that the cameras were fine and the lasers were not checked, with the same advice.

## Calibrate in one recording (new)

Instead of taking views one by one you press **Record** and move the scanner slowly over the board, doing the one thing the screen says. The app picks the pictures it needs and works out the cameras, the lasers and the motion sensor from the same recording. It is the card **Calibrate in one recording** under the steps on the Setup overview, and **In one recording** in the step list.

> **New, and tested on simulated recordings only so far.** The steps above stay as they are. Until you have saved a new calibration, the one you use now does not change, and the result says how the new one compares with it.

You need the printed board from [Print targets](#step-3-print-targets), a flat table with good light, about 2 minutes, and a few minutes more for the computer. Let the scanner warm up first, as for the other steps. Without the control board only the cameras are calibrated.

> **Laser safety.** The lasers flash on and off, a little more than once a second, while you record. They are Class 3R: keep the scanner pointed at the board, never at eyes or anything shiny.

1. Lay the board **flat** on the table. A sheet that curls or is wavy spoils the calibration, and the app cannot always tell: fix it to something flat, such as a piece of glass.
2. Press **Start**. The pictures appear; no laser is lit yet. Point the scanner at the board from about 35 cm (14 in).
3. Press **Record**, the space bar or the trigger. Hold the scanner quite still for 2 seconds.
4. Move slowly and do what the big hint says, one thing at a time: to a place, closer, farther away, tilted to one side. The arrow shows the way to move or tilt the scanner, as you see it.
5. At the end it asks you to turn the scanner quicker in all directions for a few seconds, for the motion sensor. Then it stops by itself. **Stop**, the space bar or the trigger stop it sooner.
6. Put the scanner down while the app works it out. You can leave the page meanwhile.

![Recording: the hint "Move the scanner to the right and towards you" with an arrow, the left camera's picture with a blue box where the board should get to, the ticks for places, tilts, distances and laser lines, and the Stop button](images/setup-one-recording.png)

*Recording in the demo. The blue box is where the board should get to in the picture.*

The hints are read aloud, so you can watch the board and not the screen. The app uses only a voice that is on your computer, and nothing goes to the internet; without an English voice a soft tone marks each new hint. The speaker button at the top mutes both and is remembered. The ticks only show what is done: there is nothing to work through yourself.

### The result

| It says | What to do |
|---|---|
| **Good calibration** | Press **Save**. |
| **Almost there** | Something is still missing, and the text says what. **Record again** makes a short recording that adds to the first. The save button beside it keeps the parts that are good already. |
| **The cameras and lasers are good** (or other parts) | One part does not fit. Save keeps the good ones. **Record again** measures only the other part anew. If it fails a second time, the app names the step of its own to use instead. |
| **Record it again** | The cameras do not come out well, and the text says what to check. The next recording starts afresh. |

**Save anyway** also saves parts that are not good. It asks first and says what that costs. Parts that are not saved keep their older calibration where it can be carried over to the new cameras.

Good to know:

- Leaving the page while recording stops the recording, switches the lasers off and works out what there is. With under 3 seconds recorded it just ends. Closing the app ends the calibration.
- The recordings stay on the disk, in `~/OpenHandScan/scans/calibration/`, and can be over 1 GB each. The app never deletes them.
- If the screen says **The lasers may still be on**, look at the scanner. If a laser still shines, flip the kill toggle on the back cover or unplug the scanner's USB cable.

## Read a calibration result

![A camera calibration result with its grade, the numbers and the advice](images/setup-camera-result.png)

*A camera calibration result with the simulator.*

The top card gives a grade, a headline and a verdict in plain words. The grade says how well the board was measured; it does not promise how accurate a scan will be.

| Grade | Meaning |
|---|---|
| **Excellent** | As good as the board allows. Save it. |
| **Good** | No step needs redoing. Save it. |
| **Usable** | It works, but scans will be less accurate than they could be. Follow the advice if you have a few minutes. |
| **Poor** | Scans would be inaccurate. Follow the advice before you save. |
| **Not yet** | The calibration could not be worked out from these views. Your views are kept: follow the advice. |

A camera calibration reads **Good** only from 12 views, with at least one tilted 20 degrees or more. With fewer views, or with every view flat on to the cameras, it reads **Usable**, and the advice says which to add.

Below the card:

- **The numbers**: each measured value with a mark for good or not. Hover over or focus the **?** for what each one means.
- **To make it even better** or **What to do**: advice, each with a button such as **Add more views**, **Drop and recalibrate**, **Start over**, **Redo the cameras**, **Go to Print targets** or **Check the board**.
- **Against the true calibration** (simulator only): how close the result is to the virtual scanner's true calibration.
- The strip of views.

The buttons at the bottom:

| Button | What it does |
|---|---|
| **Save calibration** | Saves the result. The previous file is kept as a backup. |
| **Add more views** | Goes back to capturing, keeping the views you have. |
| **Start over** | Starts the step again. |
| **Download full report** | Saves the full result as a JSON file. |

If you save a result graded below the bar, the app asks **Save a calibration below the quality bar?** You can press **Save anyway**; you can redo the step any time.

A step saved with **Save anyway** keeps its grade, and the Setup overview says so afterwards:

- **Saved as usable: ...** with what was short of good. The step counts as done.
- **Saved as poor: ... Do the Lasers step again.** (or the Cameras or Motion sensor step). The step shows as a warning, and the calibration status reads **Check recommended for the lasers** with the reason **The laser calibration was saved as poor, below the quality bar, with Save anyway. Doing the Lasers step again clears this.** Only doing that step again clears it: the 2-minute check does not measure what made the step poor.

When you redo the Cameras step and the lasers are carried over unchanged, the Lasers step keeps the grade it was saved at.

After saving, the page says where the file went (`~/.ohs/calibration.json` by default for the real scanner) and offers **Next step:** and **Calibrate again**. A new calibration loads by itself when you save it.

### Go back to the previous calibration

Each save first copies the file it replaces to `calibration.json.bak` beside it, and the page says **The previous version is kept as** with its path. The file `calibration.json.bak` is replaced by the next save. Each save also keeps a dated copy of the file it replaces, `calibration.json.<time>.bak` (the time is when that file was last changed), and the app never deletes the old copies: you can go back to an earlier calibration from them, and delete the ones you no longer need yourself. The app has no button to go back. To go back by hand:

1. Stop any scan, and close any calibration that is open in Setup.
2. In the folder of the calibration file (`~/.ohs/` by default; the Setup overview shows the path under **Calibration file**), copy `calibration.json` somewhere safe if you may want it again.
3. Copy `calibration.json.bak` (or the dated copy you want) over `calibration.json`.
4. Connect the scanner again (on the Connect step, **Reconnect**). The app reads the calibration when the device connects.

Remember that a camera calibration and the lasers and motion sensor calibrated after it belong together: the backup holds the parts as they were before that one save. Run the [calibration check](#step-7-calibration-check) afterwards.

## Done: scan your first object

The last page says **Your scanner is ready**, or **Almost there** with **Some steps are still open**. It lists what is set up.

**Scan your first object** creates a project called "My first scan" and opens the Scan page with a short guide. A mug or a coffee can is a good first object: point the scanner at it from about 250 mm (a short press of the trigger switches the lasers and dots on to aim), press **Start scan**, and move slowly all the way around. Continue in [scanning.md](scanning.md).

## The calibration status after connecting

Each time a device connects, the app quietly compares the left and right camera pictures with the calibration (the **start-up check**). It only speaks up when the cameras seem to have moved. The app also judges the calibration as a whole from the calibration check and from scans made with it.

The status is one of three states:

| State | Meaning | Button |
|---|---|---|
| **Calibration valid** | Nothing to do. | |
| **Check recommended** | Something may have changed. | Usually **Check the calibration** |
| **Recalibration required** | A part needs calibrating again. | **Redo the cameras**, **Redo the lasers** or **Redo the motion sensor** |

The status may name the part (for example **Check recommended for the lasers**) and gives one sentence of reason. It appears:

- in the device status in the top bar, with the button next to it;
- on the Setup overview, as a strip under the progress ring;
- on the Scan and Device pages, as a line with the button.

The status warns; it never blocks a scan. Parts that could not be judged yet are named as **Not judged yet:**. The app also notes that the limits are provisional until the real scanner has been measured.

If the start-up check finds drift, you see **The calibration may have drifted.** with **Run the calibration check** or **Check the calibration**. Run [the calibration check](#step-7-calibration-check): it tells you whether to recalibrate.

## The Device page

**Device** in the sidebar chooses where frames come from: the scanner, a recording, or the simulator.

![The Device page with the Source cards, Hardware and Calibration](images/setup-device-page.png)

*The Device page with the scanner connected and no calibration yet. The Lasers and dots box is further down.*

Under **Source**, pick one card:

| Source | What it is | Button |
|---|---|---|
| **Camera** | The handheld scanner: its cameras, with the control board for the lasers and dots, the trigger and the motion sensor. | **Connect camera** |
| **Replay a recording** | Plays back a recorded scan as if it were live, to tune settings or demo without the scanner. Type the **Recording folder** and choose **Loop** to start over at the end. | **Start replay** |
| **Simulator** | A simulated scanner over a sphere on a plane, with true calibration. | **Start simulator** |

### Replay a recording

A replay plays a recording back as if the scanner were sending it live. Use it to try settings on a scan you already made, or to show the app without the scanner.

1. Choose **Replay a recording**.
2. Under **Recording folder**, type the folder the scanner recorded into. That is the `recording` folder inside a scan's folder in its project (for example `…\OpenHandScan\projects\<project>\scans\<scan>\recording`; the project page's **Open the project folder** takes you there), a recording made with `ohs scan` in the recordings folder (`~/OpenHandScan/scans`), or one the simulator made.
3. Turn **Loop** on to start over at the end. Without it, the replay plays once and then disconnects; a scan running at that moment is stopped and saved.
4. Press **Start replay**, then **Go to scan**.

What to know:

- A scan you start during a replay is a new scan in the chosen project, made from the replayed frames. It uses the replayed recording's own calibration, the one it was recorded with. A recording without a calibration cannot be scanned from.
- A replay has no lasers, dots or trigger to control: it carries its own levels. The motion sensor data comes from the recording.
- The Setup wizard does not work with a replay: the self-test and the calibration steps need the scanner or the simulator.
- If the recording's folder is moved or deleted while it plays, the connection ends with **The recording could not be read any more (its folder was moved or deleted).**

### Switch and disconnect

When another source is connected, the button says **Switch to …**; the current device disconnects first. Once connected, **Go to scan** opens the Scan page, and **Disconnect** at the top disconnects and switches the lasers and dots off. You cannot change the device while a scan records.

The other boxes:

- **Hardware**: whether the cameras and the control board are connected, the camera's details, the firmware version, and the motion sensor's temperature when there is one.
- **Calibration**: the calibration in use (**Calibration loaded**, **Demo calibration**, or **No calibration**), its file, image size, the distance between the cameras, which laser lines are calibrated, and whether the motion sensor is calibrated. Without a calibration, **Open Setup** starts the wizard.
- **Lasers and dots** (camera only): a slider for the **Vertical line laser**, the **Horizontal line laser** and the **Dots**, in percent, and the buttons **Scan**, **Lines only**, **Dots only** and **All off**. The lasers and dots stay off until a scan starts or you turn them on here. Never look into the lasers.

## Messages on this page

| Message | What it means | What to do |
|---|---|---|
| **This engine has no setup wizard yet** | The engine is older than the app's pages: the wizard needs OpenHandScan engine 0.2 or newer. | Update the engine and restart `ohs app` (see [getting-started.md](getting-started.md#update-the-app)). Meanwhile `ohs calibrate stereo` works from a terminal. |
| **Couldn't load the setup** | The engine did not send the wizard's state. | Press **Try again**. The lines under the title say why. |
| **Couldn't list the cameras** | Looking for cameras failed. | Press **Try again**, or **Refresh**. |
| **Couldn't read the printables** | The list of printable files could not be read. | Read the reason, then press **Make the printables** again. |
| **Couldn't read the calibration session** | The engine did not answer about the open calibration. | Press **Try again**. |
| **Couldn't start the …** (a calibration step) | The engine refused to start the step. | Read the reason; the buttons under it lead to the step that fixes it. |
| **Camera settings saved. Connect the camera again to use them.** | You changed the camera or the swap setting while the camera is connected. | Press **Reconnect**. |
| **No camera found** | No camera is visible to the computer. | Plug the camera cable into a USB 3 port (blue inside), close other apps that use a camera, then **Refresh**. |
| **Control board not answering** | No reply on any serial port. | Flash the firmware, or try a data USB cable. Open **Flash or update the firmware**. |
| **Unexpected firmware** | Something answers, but not the OpenHandScan firmware. | Flash the OpenHandScan firmware. |
| **No control board found** | No serial port looks like the control board. | Check the cable; flash the firmware. |
| **The firmware finds no motion sensor: check the wiring** | The control board answers, but finds no IMU. | Check the IMU wiring (on a Pico: SDA GP4, SCL GP5, 3V3, GND). On an ESP32 the physical pins are the same but the GPIO numbers differ: see "ESP32 instead of a Pico" in [firmware/README.md](../../firmware/README.md). |
| **The motion sensor (IMU) didn't start: tracking runs without it.** | The IMU stream did not start. | Reconnect; check the wiring. You can still scan. |
| **Reconnect to use the new camera settings** | You changed the camera or the swap setting. | Press **Reconnect**. |
| **Connect the scanner first** | The step needs a device. | Press **Go to Connect**. |
| **A replay is connected** | Self-test and calibration need the scanner or the simulator. | Connect the scanner or the simulator. |
| **Calibrate the cameras first** | Lasers, motion sensor and check build on the camera calibration. | Press **Go to Cameras**. |
| **A scan is running** | A scan and a calibration never run together. | Stop the scan first. |
| **The motion sensor step needs the control board** | The IMU is on the control board. | Connect it, or skip this step. |
| **It had stopped already. Press again to record.** | You pressed the trigger just after the recording had stopped by itself. | Nothing, or press again to add a recording. |
| **Press Record on the screen to record again.** | The recording could not be worked out, so the trigger does not start another one. | Read what the page says, then press **Record**. |
| **That was too short to use. Press Record and move for about a minute.** | Fewer than 3 seconds were recorded. | Press **Record** and go on until it stops by itself. |
| **The control board disconnected. If the lasers are still lit after 2 seconds, unplug the scanner.** | The app lost the board and cannot know what the lasers do. The board switches them off by itself after about 1.5 seconds. | Look at the scanner. Check the USB cable, then press **Connect** again. |
| **The … calibration is in progress** / **Your … result isn't saved yet** | Another calibration session is open. One runs at a time. | Press **Review it** or **Continue …**, or discard it and start this one. |
| **Not captured:** … | The view could not be used. | Follow the reason, for example move or hold the board still. |
| **Too close to view 3: move or tilt the board** | The board is where a view already is. Nothing is taken there. | Move or tilt the board to a new spot. |
| **Part of the board is missing here** / **Part of the board is missing in the right picture** | One picture shows less of the board than the other. | Move the board so both pictures show all of it, unless you are filling the edge of that picture. |
| **The board or the scanner was moving when this view was taken, which can blur it** | A view taken with Space while the corners moved. | Hold still before pressing Space. Remove the view if the checklist turns red. |
| **View 4 fits much worse than the others, perhaps blurred: remove it with its × in the row of views below** | One view does not fit the others. | Press × on that view. |
| **Left and right cameras are swapped: turn on “Swap left and right” in Setup, Connect, connect again and start over** | The right camera's picture arrives as the left one. | Do as it says. |
| **Left and right still do not match in height: hold the board still for each view, and if this row stays red, press Finish & calibrate and remove the worst views on the result page, or start the step over** | You have the views wanted, but the left/right height row is still red. | Do as it says. |
| **Not yet: here's why** | The calibration could not be worked out from the views. | Follow the advice and add views. |
| **Left and right cameras are swapped** | The right camera's picture arrives as the left one. | Turn on **Swap left and right** on the Connect step, reconnect, and start the camera calibration over. |
| **Save a calibration below the quality bar?** | The result is graded below the bar. | Follow the advice, or **Save anyway**. |
| **Saving a new camera calibration keeps the lasers and the motion sensor when they still fit** | The app works the laser and motion sensor calibration out again with the new cameras. | Nothing. When one must be redone, the result page says so and has a button to that step. |
| **The calibration session was closed** | The device disconnected, or the session was cancelled elsewhere. | Start the step again. The captured views are kept on disk. |
| **The calibration didn't finish** | Working out the calibration failed. | Try again; your views are kept. |
| **Class 3R lasers** | The step turns the lasers on. | Point the scanner at a wall or the board. Never look into the beams. |
| **The calibration may have drifted.** | The start-up check found the cameras may have moved. | Run the calibration check. |
| **Check recommended** / **Recalibration required** | The calibration status is not valid. | Press the button next to it. |
| **Calibrate the scanner** (Device page) | No calibration is loaded. | Press **Open Setup**. |
| **Enter the recording folder first.** (Device page) | **Replay a recording** is chosen with no folder. | Type the recording folder. |
| **Couldn't start the replay** (Device page) | The engine refused the folder, for example because it is not a recording. | Check the folder: it must be a scan's `recording` folder or another recording. |
| **The recording could not be read any more (its folder was moved or deleted).** | The replayed folder went away. A running scan was stopped and saved. | Put the folder back, or choose another one. |
| **Control board not found** (Device page) | The lasers and dots, the trigger and the motion sensor are unavailable. | Check the cable, or flash the firmware: press **Show the firmware steps**. |

Next: [start scanning](scanning.md). For problems not listed here, see [troubleshooting.md](troubleshooting.md).
