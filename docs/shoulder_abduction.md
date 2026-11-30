# Shoulder abduction

This exercise supports either real arm independently, or both together. Use a
front-facing camera with shoulders, elbows and hips in view; wrists and ears
enable the corresponding form checks. All geometry uses `pose.px()` so image
aspect ratio does not distort angles.

## Target and measurement

The target is **90°**, with the arm at shoulder height. [NISMAT's shoulder
abduction exercise](https://nismat.org/patient-care/patient-education/injury-prevention/exercise-programs/upper-body-strengthening-program-exercises/)
prescribes a controlled lateral raise to 90° and return. This implementation
follows that shoulder-height rehab variant, rather than an overhead mobility
exercise. The [Merck Manual](https://www.merckmanuals.com/professional/injuries-poisoning/sports-injury/rotator-cuff-injury-subacromial-bursitis)
describes a painful arc around 60–120° with rotator-cuff injury/subacromial
bursitis. Reaching 90° is therefore not a guarantee of pain-free or safe movement;
the prescribed range depends on the person and their clinician. The 120° warning
is a coaching threshold, not a clinical safety boundary.

Elevation is `180° - angle(hip → shoulder, shoulder → elbow)` on the same side.
Taking the supplement is necessary because the upward torso vector and a hanging
arm point in opposite directions. Thus down = 0°, shoulder height = 90°, and
in-plane trunk lean does not change elevation. A timestamp-based EMA with a
100 ms time constant smooths elevation for phase transitions only.

## Errors considered

[REHAB26-ViewAngles, Table 1](https://arxiv.org/html/2609.35726v2#S3.T1)
includes forward arm position, shoulder elevation, head tilt, elbow flexion and
wrong arm positioning. [ExeCheck, Table 1](https://arxiv.org/html/2412.10573v1#S4.T1)
adds unequal arm lifting, compensatory head tilt and hunching shoulders for
shoulder abduction. These are reference taxonomies, not validation of our
thresholds. We also considered trunk lean, excessive range, arm rotation and
fast/jerky motion.

| Error | Decision and measurement |
| --- | --- |
| Bent elbow | Implemented: shoulder–elbow–wrist angle below 160° while raised. |
| Head tilt | Implemented: ear line differs from shoulder line by more than 12°. |
| Shrugging | Implemented: shoulder-to-ear distance / shoulder width drops by more than 20% from that side's resting baseline while raised. |
| Excessive range / wrong height | Implemented: elevation above 120° prompts stopping at shoulder height. Partial raises below the top threshold earn no rep. |
| Trunk lean | Implemented: shoulder-midpoint to hip-midpoint line differs from upward image vertical by more than 10° while raised. Only lean visible in the image plane is measured. |
| Unequal arm height | Implemented: more than 15° difference, only when both visible arms exceed 30°. A single-arm raise is valid. |
| Arm too far forward / wrong movement plane | Dropped: a frontal image cannot reliably distinguish abduction from forward motion or scaption. Webcam z is too noisy for this check. |
| Arm rotation | Dropped: axial humeral rotation is ambiguous from projected joints and needs reliable depth/orientation information. |
| Moving too fast or jerkily | Deferred: differentiating landmark jitter from acceleration needs recorded examples and a validated timing/smoothness threshold. EMA is noise filtering, not a speed assessment. |

The depth-related omissions are consistent with the [REHAB26 paper's discussion
of monocular ambiguity](https://arxiv.org/html/2609.35726v2#S2); they are engineering
decisions for this webcam implementation. Thresholds are tunable constants,
not clinically validated cutoffs.

## Phases, counting and visibility

Each arm follows `DOWN → RAISING` above 30°, `RAISING → TOP` above 80°,
`TOP → LOWERING` below 70°, and `LOWERING → DOWN` below 30°. A partial raise
returns from RAISING to DOWN without counting. The 80° entry and 70° exit
provide tolerance around the 90° target. The displayed phase gives priority
to TOP, then LOWERING, RAISING and DOWN.

A completed lowering counts once. The other arm's completion within 1000 ms
(inclusive) joins that rep; it cannot extend the pairing window or join twice.
Another full cycle by the same arm counts even within that window. This treats
coordinated bilateral motion as one rep while allowing unilateral exercise.

An invisible shoulder, elbow or hip freezes that arm's phase and EMA. Missing
wrists/ears disable only dependent checks; no-person frames preserve the count
and phases. Degenerate geometry is ignored. Feedback is rebuilt from current
raw angles each frame so corrections clear immediately. `debug` exposes raw
elevation/elbow/head/trunk angles, smoothed elevation, bilateral difference and
shrug ratios/baselines when measurable.

Shrug calibration captures the first valid resting pose with both arms DOWN
and both ears visible. Stand relaxed before starting; without calibration the
other checks still work. Reset clears reps, phases, EMA timestamps/values,
shrug calibration and bilateral pairing history.

## Verification

Synthetic tests cover complete/partial raises, either/both arms, timestamp-based
pairing and smoothing, visibility loss, reset, all six cues and correction, and
non-square images. Run `ruff check physiopal/ tests/` and `pytest tests/ -v`.

Verified live with `python -m physiopal.run -e shoulder_abduction` (default
`full` model, front-facing webcam). An 18 s recorded session (`--record
data/shoulder_abduction_1.mp4`, 1280×720 at 30 fps) counted **5 reps** on the
live overlay. Replaying it with
`python -m physiopal.run -e shoulder_abduction --source data/shoulder_abduction_1.mp4 --headless`
gave the same count:

```
{'frames': 550, 'pose_detected': 550, 'detection_rate': 1.0, 'reps': 5}
```

The recorded clip is the mirrored, annotated overlay, so left/right are swapped
on replay; the count is unaffected. Clips are kept locally in `data/`
(gitignored) and are not committed.
