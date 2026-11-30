# Squat: design notes and error research

Implementation: [`physiopal/exercises/squat.py`](../physiopal/exercises/squat.py)
(helpers: `squat_math.py`, `squat_filters.py`). Tests: `tests/test_squat.py`, `tests/test_squat_helpers.py`.

## Camera view: lateral (side-on)

The squat is designed for a **side-on** webcam with the whole body in frame. The lateral view
makes four of the five starter errors checkable and gives a clean rep signal: the 2D hip-knee-ankle
angle. From the front that angle is foreshortened and barely changes.

**Telling the views apart.** `view_ratio` = shoulder width / torso length (both from `pose.px()`),
smoothed over time. Side-on this is about 0.3; face-on it is 0.6 or more. Above 0.45 the exercise
shows "Turn sideways to the camera" and does not count. If the shoulders or hips aren't visible, it
assumes side-on rather than blocking.

## How a rep is counted

Smoothed knee angle (time-constant filter on pixel coordinates, so frame rate doesn't matter)
drives four phases: standing, descending, bottom, ascending.

| Rule | Value (`SquatConfig`) |
|---|---|
| Leave standing when knee angle drops below | 145 deg |
| Back to standing when knee angle reaches | 155 deg (the 10 deg gap is hysteresis: wobbles at the top do nothing) |
| Armed before a rep can start | standing upright (knee >= 145 deg) in view for 300 ms |
| Deep enough to count | 100 deg or lower |
| Reversal margin (jitter rejection) | 8 deg |
| Minimum rep duration | 600 ms (from `pose.timestamp_ms`) |
| Gap in good frames that aborts a rep | 1000 ms |

A rep can only start once the person is "armed": upright and fully in frame (feet inside the image) for 300 ms. This stops setup movement, like walking into frame and crouching near the camera, from being counted. A rep is counted only on return to standing, and only if it reached depth and lasted long enough.
Losing the person or the leg landmarks freezes the machine; a long gap aborts the rep silently,
so walking out of frame mid-squat can't add a phantom rep.

Thresholds are **starting values**. They were set from the geometry (parallel is about 90 deg at
the knee) and then adjusted on one real recording: the standing knee angle there sat around
160 deg rather than 170, so the standing thresholds were lowered to 155/145. They still need
testing on more people and clips.

## Errors: considered, implemented, dropped

Each implemented check only fires mid-rep, must persist (250 ms; 400 ms for heels) before a message
appears, and clears 400 ms after the fault is gone. Form faults never block the rep count.

| Error | Decision | How / why |
|---|---|---|
| Insufficient depth | **Implemented** | Rep minimum knee angle above 100 deg: rep not counted, "Squat deeper" for 2.5 s or until a rep counts. |
| Excess forward trunk lean | **Implemented** | Hip-to-shoulder line vs vertical above 50 deg: "Chest up". Natural lean grows with femur length, so a stricter version would compare against shin angle. |
| Knees travel too far past toes | **Implemented, as a caution** | Knee x ahead of toe x by more than 0.10 shank lengths (scale-free, direction taken from heel-to-toe while standing): "Sit hips back". Needs heel and toe visible. See note below. |
| Heels lifting | **Implemented** | Foot pitch (heel-to-toe line) rises more than 10 deg above the standing baseline: "Keep heels down". Heel landmarks are noisy, hence the longer debounce. |
| Knees caving inward | **Not implemented (follow-up)** | Frontal-view only; incompatible with the chosen view. A frontal mode would also need a different rep signal (hip drop relative to standing leg length). |
| Feet too wide / stance width | **Not implemented (follow-up)** | Frontal only. |
| Lateral torso bend, hip shift, left/right asymmetry | **Not implemented (follow-up)** | Frontal only. |
| Descending too fast / bouncing | **Not implemented** | Cheap from timestamps but not safety-critical; left out to keep the message set small. |
| Lumbar flexion ("butt wink"), rounded back | **Dropped** | Not resolvable from 33 sparse landmarks on a single webcam. |
| Foot rotation, ankle pronation, arch collapse | **Dropped** | Landmarks too coarse at this scale. |
| Head / neck position | **Dropped** | Face landmarks are noisy; low safety value. |

**On knees past toes.** This is a contested rule: the squat biomechanics literature (for example
Fry, Smith and Schilling, 2003, *J Strength Cond Res*) reports that restricting forward knee travel
shifts load from the knee to the hips and back, rather than showing forward knee travel to be
inherently harmful for healthy people. It is kept because it matters for knee rehab patients, and the
threshold is deliberately lenient. *Check this citation and the other references before quoting them.*

## Handling bad input

- **Low visibility:** the required landmarks are hip, knee and ankle of the better-seen side
  (`pose.visible`). If missing, the HUD keeps the rep count and phase and shows "Move so your whole
  side is in view". Shoulder, heel and toe are optional: only the checks that need them are skipped.
- **No person (`None`):** `Exercise.update` doesn't call `step`; the next frame's timestamp jump
  triggers the abort above. See the note under Known limitations.
- **`reset()`** clears reps, phase, rep log, tracked side, all smoothing filters, debounce flags,
  facing and the heel baseline.

## Datasets and sources

Referenced from the issue, for threshold sanity checks only (nothing committed; `data/` is gitignored;
REHAB24-6 and REHAB26 are CC BY-NC 4.0):

- EC3D: <https://arxiv.org/html/2208.03257>
- REHAB26-ViewAngles: <https://arxiv.org/html/2609.35726v2>
- ALEX-GYM-1

> **Not yet done:** thresholds have not yet been compared against any of these datasets, only
> exercised against synthetic poses in the tests. Do that, and record the results here, before
> trusting the numbers.

## Known limitations

- `Exercise.update(None)` (in `base.py`) returns a fresh result with `reps=0`, so the HUD shows
  "Reps: 0" on frames with no detection, and `run.py`'s headless summary reads the last frame's
  result. A clip that ends on an undetected frame will report `reps: 0` even though the exercise
  holds the real count. Not changed here (shared interface file); worth fixing separately.
- Lateral view only. Everything frontal is listed above as a follow-up.
- Thresholds need tuning on real recordings of more than one body type.
