# OsteoVision — Real-Time Anatomical Skeleton Overlay

![OsteoVision X-ray mode demo](osteovision/assets/screenshots/xray_demo.png)

*Rendered from a synthetic pose fixture for development purposes — replace with a
live-capture GIF before final submission (see "Known limitations of this build" below).*

## Scope statement

This system does **not** image bone. A webcam captures only visible-light surface
data. The application performs *markerless 2D/3D pose estimation* to locate
anatomical joint centres, then renders an *anatomically-modelled skeleton*
registered to those joints. It is an educational augmented-reality anatomy tool,
not a medical imaging or diagnostic device. **No clinical claims may be made.**

## What it does

1. Detects a person in the webcam feed using MediaPipe's Pose Landmarker (33 3D
   joints + person segmentation, running live on CPU).
2. Smooths the joints with a One Euro filter so the overlay doesn't jitter.
3. Builds a full anatomical skeleton (~90 bone primitives: limbs, spine, ribcage,
   pelvis, skull) from those joints, scaled to the subject's own proportions.
4. Renders it with Cairo as a glowing bone overlay, correctly occluding itself as
   the subject moves (a raised arm paints over the ribs; a turned back hides the
   sternum).
5. Labels the most relevant bones with English + Latin names, or every bone in a
   region you click to focus on.
6. Offers an "X-ray" view mode, a freeze/inspect mode, screenshots, and video
   recording.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Requires **Python 3.11** (MediaPipe's wheels are most reliable on 3.11; 3.13 is
not well supported at time of writing).

### Model download

Download the Pose Landmarker model and place it at `osteovision/models/pose_landmarker_full.task`:

```bash
curl -L -o osteovision/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

The model is gitignored (~9.2 MB) — verify its SHA256 on first run if you're
downloading it from an untrusted mirror.

### Run

```bash
cd osteovision
python main.py                     # webcam
python main.py --source path/to/video.mp4   # recorded clip
```

### Or: run the pre-built .exe (no Python required)

```
osteovision\dist\OsteoVision\OsteoVision.exe
```

Built with `pyinstaller osteovision.spec` (from `osteovision/`). This is a
**one-directory** build, not one-file: a one-file `.exe` self-extracts to
`%TEMP%` on every launch, which is a poor fit on a machine where `C:` is low
on space. `dist/OsteoVision/` extracts once at build time and runs directly
from there — copy the whole folder if you move it, not just the `.exe`.

## Controls

| Key | Action |
|---|---|
| `X` | Toggle X-ray mode |
| `L` | Toggle labels on/off |
| `Space` | Freeze / unfreeze the current frame |
| `S` | Save a screenshot to `screenshots/` |
| `R` | Start/stop recording to `recordings/` |

Click a region button in the side panel (Skull, Spine, Thorax, Upper limb,
Pelvis, Lower limb) to dim everything else and label every bone in that region;
click "Full skeleton" to return to the default view.

## Architecture

```
Webcam frame (BGR)
  -> convert to RGB, wrap as mp.Image
  -> PoseLandmarker.detect_async(frame, timestamp_ms)     [LIVE_STREAM, background thread]
  -> callback returns: landmarks[33], world_landmarks[33], segmentation_mask
  -> presence gate: mean visibility of core joints (shoulders/hips) > 0.6
  -> One Euro filter on every landmark (x, y, z) independently
  -> SkeletonBuilder: 33 joints -> ~90 named bone primitives with 2D geometry
  -> occlusion rules: suppress sternum/near scapula when turned; depth-sort back-to-front
  -> Cairo BoneLayer: tapered bone shafts, ribs, vertebrae, skull, labels
  -> composite over the video frame (optionally through the X-ray transform)
  -> Qt widget
```

Pose inference and frame capture each run on their own background thread with
"latest frame wins" semantics (frames are dropped, never queued) so a slow
inference pass never adds up latency or blocks the UI.

See [`osteovision/`](osteovision/) for the full module layout; each module's
docstring cross-references the design-doc section and milestone it implements.

## Testing

Live webcam testing is slow and irreproducible, so the automated test suite
(`osteovision/tests/`, run with `pytest` from `osteovision/`) exercises the
skeleton/occlusion/labelling/rendering pipeline against fixed synthetic
landmark arrays instead — including a golden-frame regression test that
renders one fixed pose and compares it pixel-for-pixel (with tolerance)
against a committed reference image.

```bash
cd osteovision
pip install -r ../requirements-dev.txt
pytest
```

## Known limitations of this build

This project was built and tested in an environment without a human available
to sit in front of the webcam for extended periods, so:

- The demo image above is rendered from a synthetic, hand-placed landmark
  fixture (`tests/conftest.py`), not a live capture. It validates the
  rendering pipeline correctly but has not been checked against a real
  person's proportions or motion.
- The X-ray contrast parameters (`render/xray.py`) were tuned against a
  synthetic gradient frame and will likely need re-tuning against real camera
  footage (skin tone, lighting, clothing texture).
- No live accuracy/FPS validation with an actual subject has been performed;
  only offline benchmarks against synthetic poses (~48 FPS for skeleton
  build + render + composite alone, well under the 25 FPS budget, on the
  development machine's CPU).
- The demo video and the recorded test clips in `assets/demo_videos/` called
  for by the design doc have not been captured yet.

Before presenting this project, record real footage, re-check the X-ray
contrast, and replace the screenshot above with a live-capture GIF.

## Anatomical and technical limitations (by design)

- **No real depth sensing.** A single RGB camera cannot recover true 3D depth;
  the model's z-estimates are learned, not measured, and are the least
  reliable coordinate of the three.
- **Population-average geometry, not the individual's actual anatomy.** Bone
  shapes are procedurally generated from a generic anatomical model registered
  to the subject's joints — this is not *their* skeleton, just a plausible one
  scaled to their proportions.
- **Degrades with loose clothing, unusual body proportions, mobility aids, or
  amputation** — the joint-to-bone mapping assumes typical proportions and an
  unobstructed silhouette.
- **Training data skew.** BlazePose/GHUM (the pose model's underlying
  architecture) has known demographic skew in its training data, as do most
  pose-estimation datasets; accuracy is not uniform across body types, skin
  tones, or clothing styles.
- **MediaPipe Pose only tracks 3 finger/toe landmarks per hand/foot** (thumb,
  index, pinky tips; heel + toe tip), so metacarpals/metatarsals are rendered
  as an approximated fan rather than all 5 individual rays per hand/foot.

## Credits

Anatomical names and descriptions in `osteovision/data/bones.json` follow
standard *Terminologia Anatomica* (TA2) English/Latin terminology, cross-checked
against Gray's Anatomy nomenclature.
