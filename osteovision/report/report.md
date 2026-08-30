# OsteoVision — Project Report

## 1. Scope statement

This system does not image bone. A standard RGB webcam captures only visible-light
surface data — no X-ray, ultrasound, or depth sensor is involved. What the
application actually does is:

1. **Markerless pose estimation** — locate anatomical joint centres (shoulders,
   elbows, hips, etc.) from the 2D video using a learned model.
2. **Anatomical modelling** — render a population-average skeleton shape,
   registered (scaled and positioned) to those detected joints.

The result *looks* like an X-ray but is closer to a stylised anatomy diagram
that tracks a live person. It is built as an educational augmented-reality
tool and makes no claim to represent the subject's actual bone structure,
density, or any clinical property. It must not be used, or presented, as a
diagnostic or medical imaging device.

## 2. Pose estimation background

The pipeline uses Google's **MediaPipe Pose Landmarker** (Tasks API), built on
the **BlazePose** architecture with landmark topology and training informed by
**GHUM** (Generative Human Mesh), Google's statistical 3D human body model.

BlazePose is a two-stage, single-person pose estimator: a lightweight detector
locates the region of interest (the person), then a landmark model regresses 33
keypoints in normalized image coordinates plus a rough z (relative depth) and a
per-landmark visibility/presence confidence — all from a single RGB frame, no
depth sensor required. It was designed for real-time, on-device inference,
which is why it can hold interactive frame rates on a laptop CPU rather than
needing a GPU cluster.

Two properties of this model matter directly for this project's design:

- **z is a *learned estimate*, not a *measurement*.** A single 2D camera has no
  physical way to recover true depth; z comes from the model's training on 3D
  motion-capture-annotated data, generalized to new images. It is directionally
  useful (which landmark is "more in front") but not metrically reliable,
  which is why depth is only used here for occlusion ordering (section 5),
  never for absolute bone sizing.
- **Per-landmark visibility/presence scores exist precisely because the model
  is often uncertain.** A landmark behind the body, out of frame, or occluded
  by clothing still gets *a* coordinate — the model always produces a full
  guess — but the visibility score is what tells you whether to trust it. The
  honesty rules in section 5 below exist specifically to respect that score
  rather than rendering every coordinate the model hands back.

## 3. Landmark-to-bone mapping method

`core/skeleton.py`'s `SkeletonBuilder` converts the 33 smoothed landmarks into
roughly 90 bone primitives in two families:

- **Direct bones** map straight onto a pair of landmarks (e.g. humerus =
  shoulder→elbow). Where two bones share an anatomical region but only one
  landmark pair exists (radius and ulna both span elbow→wrist), the pair is
  built by offsetting perpendicular to the elbow-wrist axis, with the side
  chosen dynamically from a third landmark (the thumb, for radius/ulna) so it
  stays anatomically correct regardless of which way the arm is rotated or
  which way the subject is facing — nothing about the mapping assumes a fixed
  screen-space "left" or "right".
- **Constructed groups** have no direct landmark at all — nobody's pose model
  outputs "T7 vertebra" — and are built procedurally from *derived* points:
  `sternum_top` (shoulder midpoint), `pelvis_centre` (hip midpoint),
  `skull_centre` (offset from the ear midpoint), and so on. The ribcage is the
  most elaborate example: each of the 12 thoracic vertebra positions is
  interpolated along the sternum-to-pelvis spine segment, and each rib is a
  quadratic Bézier arc from that vertebra out to a point along the sternum,
  with ribs 11–12 deliberately terminated short ("floating ribs") rather than
  joined — this single detail is what makes the overlay read as a ribcage
  rather than a grid of bars.

All bone thickness is expressed as a fraction of `torso_width` (the live
shoulder-to-shoulder distance in pixels), so the overlay stays proportioned as
the subject moves closer to or further from the camera — nothing in the
rendering code uses a fixed pixel size.

## 4. The One Euro filter

Raw landmark coordinates jitter by a few pixels frame-to-frame even when the
subject is holding still, because the model's confidence in the exact
sub-pixel location varies slightly each inference pass. That jitter is
imperceptible on the raw dot overlay but becomes very visible once it's
driving a rendered bone shape and a label's leader line — small angular noise
at a joint becomes a visibly wobbling limb.

A fixed-cutoff low-pass filter would remove the jitter but at the cost of lag
during real movement. The **One Euro filter** (Casiez, Roussel & Vogel, 2012)
avoids that tradeoff by adapting its cutoff frequency to the signal's current
speed: it filters aggressively when the landmark is nearly still and lets
fast movement through with minimal smoothing, so the overlay is both stable at
rest and responsive during motion. It is applied independently to the x, y,
and z of each of the 33 landmarks (`core/smoothing.py`).

## 5. Occlusion and honesty handling

The overlay is deliberately conservative about what it draws, per the
project's honesty rules (`core/occlusion.py`, `core/skeleton.py`):

- **Visibility gating.** Any bone whose anchor landmark(s) fall below a
  visibility threshold (0.5) is omitted entirely rather than drawn from a
  guessed position.
- **Turn suppression.** When the shoulders' z-values diverge enough to
  indicate the subject has turned, the sternum and the near-side scapula are
  suppressed — a frontal ribcage plate and shoulder blade stop being
  anatomically sensible to render as a flat frontal projection once the body
  isn't facing the camera.
- **Depth-sorted occlusion.** Bones are painted back-to-front by mean anchor
  depth each frame, so a raised arm correctly paints over the ribcage behind
  it instead of the reverse.
- **Confidence badge and no-detection state.** The UI shows a live confidence
  readout ("Confidence: 82%" / "Pose uncertain — overlay approximate") and,
  when no person is reliably detected at all, shows the clean camera feed
  with a "Waiting for subject" message rather than any skeleton.

## 6. Limitations

- **No real depth sensing.** As above — z is a learned estimate from a single
  RGB frame, not a measurement, and is the least reliable of the three
  coordinates the model outputs.
- **Population-average bone geometry, not the individual's actual anatomy.**
  The skeleton shape is a fixed procedural model scaled and registered to the
  subject's joints; it is not derived from their actual bone lengths, bone
  density, or skeletal abnormalities.
- **Degrades with loose clothing, unusual body proportions, mobility aids, or
  amputation.** The landmark-to-bone mapping assumes a roughly typical,
  unobstructed body silhouette; loose clothing can shift where the pose model
  places a joint, and the bone construction has no fallback for missing or
  atypical limbs beyond simply omitting bones whose anchors aren't visible.
- **Training data skew.** BlazePose/GHUM, like most pose-estimation models,
  has documented demographic skew in its training data; detection accuracy is
  not uniform across body types, skin tones, ages, or clothing styles, and
  this application inherits that skew unmodified.
- **Hand/foot bone approximation.** MediaPipe Pose tracks only 3 finger
  landmarks (thumb, index, pinky) and 1 toe landmark (foot index) per limb —
  not a full hand/foot skeleton — so metacarpals and metatarsals are rendered
  as a best-effort fan of 1–3 rays rather than all 5 individually.

## 7. Ethics

- **No diagnostic framing.** The application is explicitly scoped as an
  educational AR anatomy tool. It must never be presented, marketed, or used
  as a medical imaging, diagnostic, or screening device — it has no clinical
  validity, and nothing in its pipeline is designed or evaluated for that use.
- **Consent and bystanders.** Because the tool processes a live camera feed of
  whoever is in frame, it should only be run with the subject's knowledge and
  consent, and should avoid capturing bystanders who haven't consented,
  especially when recording (the `R` screenshot/recording feature).
- **Data handling.** No frames, landmarks, or recordings are transmitted
  anywhere by this application — inference runs entirely on-device and any
  screenshots/recordings are written only to the local `screenshots/` and
  `recordings/` folders the user explicitly triggers.
- **Representational fairness.** Given the training-data skew noted above,
  the tool should not be presented as equally accurate for everyone; framing
  it as a general-purpose anatomy demonstrator rather than a precise
  measurement tool is both more honest and avoids implying a false precision
  that could disadvantage under-represented body types or skin tones.

## Architecture diagram

```
Webcam frame (BGR)
  |
  v
convert to RGB, wrap as mp.Image
  |
  v
PoseLandmarker.detect_async(frame, timestamp_ms)   [LIVE_STREAM, background thread]
  |
  v
callback: landmarks[33], world_landmarks[33], segmentation_mask
  |
  v
presence gate (mean visibility of shoulders+hips > 0.6)
  |
  v
One Euro filter (independently per landmark, per x/y/z)
  |
  v
SkeletonBuilder: 33 joints -> ~90 named bone primitives (2D geometry)
  |
  v
occlusion rules: suppress sternum/near scapula when turned
  |
  v
depth sort: back-to-front by mean anchor z
  |
  v
Cairo BoneLayer: tapered shafts, Bezier ribs/clavicles, vertebra blocks, skull
  |          \
  |           v
  |         Labeller: candidate selection, sticky placement, leader lines
  v
composite onto video frame (optionally through the X-ray transform + glow)
  |
  v
Qt widget
```
