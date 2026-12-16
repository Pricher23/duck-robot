# DUCK: the computer-vision part

**Problem.** From one ordinary USB webcam on a small robot, in real time (8–30 FPS, also on a Raspberry Pi):
find the person to follow, estimate where they are (direction and distance), read their hand gestures from
1–3 m away, and turn all of that into motion commands.

**Short answer to "what did you do for CV?"**

1. a **vision pipeline** that combines a pretrained detector with my own image-processing steps
   (pose-guided hand ROI, colour-histogram target lock, pinhole distance estimate);
2. **my own gesture recogniser**: my dataset, my features, and three classifiers (kNN, MLP, SVM),
   evaluated with cross-validation, a held-out test set, a confusion matrix and a train-at-1 m / test-at-2 m experiment;
3. a **second, fully classical recogniser** built only from course methods (colour spaces, thresholding,
   morphology, connected components, contours, shape descriptors, convexity defects), compared with the learned one;
4. **visual servoing**: image measurements → P-controllers for the neck and the body.

---

## 1. What is MediaPipe's, and what is mine

| Step | Who | Course chapter |
|---|---|---|
| Image acquisition: 640×480 MJPG, background thread that keeps only the newest frame | mine (`camera.py`) | Image acquisition |
| Body keypoints: 33 points per person | MediaPipe Pose (a pretrained CNN) | CNNs / deep learning |
| **Target lock**: HSV histogram of the torso, Bhattacharyya distance, position term, slowly adapting template | mine (`person_tracker.py`) | Colour spaces, histograms, tracking |
| **Distance from apparent size**: pinhole model `d = k / (torso height / image height)`, one-point calibration | mine (`person_tracker.py`) | Image formation / calibration |
| **Pose-guided hand ROI**: square crop around each raised wrist, shifted along the forearm, sized by shoulder width, cut from the full-resolution frame and upscaled | mine (`hand_gestures.py`) | RoI identification |
| Hand keypoints: 21 points in each crop | MediaPipe Hand Landmarker (CNN) | CNNs / deep learning |
| **Features**: translation-, scale- and handedness-normalised landmarks, finger-straightness ratios, fingertip gaps (69 numbers) | mine (`gesture_features.py`) | Shape description / features |
| **Classifier**: my dataset (1498 samples, 4 classes, 1 m and 2 m), kNN vs MLP vs SVM, grid search, 5-fold CV | mine (`train_gestures.py`) | Statistical pattern recognition, SVM |
| **Classical recogniser**: no neural network (section 3) | mine (`classic_cv.py`) | Filtering, colour, thresholding, morphology, shape |
| **Temporal smoothing + state machine** | mine (`smoothing.py`, `state_machine.py`) | Tracking over time |
| **Visual servoing**: offset → angle (camera FOV) → neck P-control; bearing → body rotation; distance → speed | mine (`controller.py`) | Real-world applications |
| **Evaluation**: confusion matrices, accuracy vs distance (offline and live), per-stage timing on 3 devices | mine (`train_gestures.py`, `benchmark.py`) | Methodology |

MediaPipe is used the way the course uses any trained detector, such as Viola-Jones for faces: as one building block.
The system around it, and every decision it makes, is mine.

## 2. The learned gesture recogniser and its evaluation

The dataset was recorded with `collect_gestures.py`. It contains OPEN_PALM, FIST, V_SIGN and NONE
(raised hands in other shapes), 1498 samples, at 1 m and 2 m, with both hands.

**Random split (80/20, stratified), from `reports/training_report.md`:**

| model | 5-fold CV (train) | test accuracy |
|---|---|---|
| kNN (k = 1) | 97.1 % | 99.3 % |
| MLP (64-32) | 97.7 % | 99.3 % ← used by the robot (fastest of the tied models) |
| SVM (RBF, C = 100) | 98.0 % | 99.3 % |
| hand-written rules | – | 94.7 % |

**Generalisation across distance (`reports/generalisation_1m_to_2m/`).** Trained only on the 1 m recordings
and tested only on the 2 m recordings: kNN 100 %, MLP 98.9 %, SVM 100 %. The features are normalised
by palm size, so a hand that is half as big in the image looks the same to the classifier. That is
exactly what this test checks.

**Honest caveat.** Consecutive frames of the same take are very similar, so a random split is optimistic.
The distance split is the fairer test. A session split (`--split session`) needs ≥ 3 recording sessions.

## 3. The classical recogniser: no neural network (`classic_cv.py`)

It runs on the same pose-guided crop as the learned recogniser:

1. **Gaussian blur** (convolution, 5×5) removes sensor noise.
2. **BGR → YCrCb**: brightness (Y) is separated from colour, and skin forms a compact cluster in (Cr, Cb).
3. **Skin threshold.** An adaptive Cr/Cb box = mean ± 2.5·std of the palm pixels sampled at the landmark
   positions ("seeded" skin model: it adapts to the person and the light). Without landmarks it falls back to
   **Otsu's method** on Cr.
4. **Forearm removal**: everything behind the line through the wrist, perpendicular to the hand direction, is erased.
5. **Morphology**: opening (5 px ellipse) removes specks, closing (9 px) fills holes.
6. **Connected components**: keep the blob under the palm centre, or the largest one.
7. **Shape representation and description**: contour, convex hull, **circularity** 4πA/P², **solidity** A/A_hull,
   **extent**, **aspect ratio**, 7 **Hu moments**.
8. **Convexity defects**: a valley between two fingers is a defect deeper than 12 % of the hand size with an
   angle < 95° at its bottom. Fingers = valleys + 1.
9. **Decision**: 0 valleys and solidity ≥ 0.82 → FIST, 1 valley → V_SIGN, ≥ 3 valleys → OPEN_PALM, else NONE.

It runs in ~1–3 ms per crop on a PC. It is shown live next to the MLP answer (overlay strip, `cv_lab.py`),
and `benchmark.py accuracy` measures both methods on the same frames. It can also drive the robot on its own
(`gestures.classifier: classic`, optionally with MediaPipe hands switched off).

**Why the robot still uses the learned recogniser by default.** Colour segmentation breaks when the
background is skin-coloured (wood, beige walls, the face behind the hand), with short sleeves (the arm cut helps),
and under coloured light. Landmarks are robust to all of that. The comparison is the point: it shows *why*
the learned approach is needed, measured on the same data.

`cv_lab.py` additionally shows the grey-level **histogram with the Otsu threshold**, **Canny** edges, the
**FFT magnitude spectrum** of the crop, and optional **CLAHE** histogram equalisation for dim rooms.
These are diagnostic views, not part of the decision.

## 4. From image measurements to motion (visual servoing)

* horizontal offset of the torso centre (−1…+1) × HFOV/2 = angle error in degrees → **neck P-control**
  (deadband, rate limit, scaled by the frame time so it behaves the same at 8 and 30 FPS);
* bearing = neck angle + image angle; above 20° the **body rotates**, and the neck loop re-centres by itself;
* pinhole **distance** → forward/back speed toward a 2 m follow distance (no reversing: the robot stops and waits if you come closer).

## 5. Speed

`benchmark.py speed` times every stage. On the PC with the test video: Pose ≈ 15–27 ms, hands ≈ 10 ms per crop,
classifier ≈ 0.2 ms, classical pipeline ≈ 1–3 ms per crop. On the Raspberry Pi 5 the whole loop runs at
≈ 7.5 FPS (measured on the robot, in a dim room where the webcam itself drops to 15 FPS). The design choices
that keep this real-time are: Pose on a 320×240 copy, hands only on small crops and only for raised hands,
newest-frame-only capture, and non-blocking serial.

## 6. Limitations (stated in the code too)

* With one pose per frame (Pi), MediaPipe chooses which person it returns. The colour lock can reject a
  stranger (→ SEARCH/STOP) but cannot find the target behind them.
* Distance from torso size is approximate (±20–30 %), worse when the person turns sideways.
* The classical recogniser needs a background that isn't skin-coloured.
* The camera sits low (about 25 cm). By the pinhole model, closer than about 1.5 m it sees only the legs,
  so Pose loses the person. That is why the follow distance is 2 m and the webcam is tilted up.

## 7. How to reproduce the numbers

```
python train_gestures.py                    # random split -> reports/
python train_gestures.py --split distance   # train at 1 m, test at 2 m
python benchmark.py accuracy --distance 1   # live, MLP vs classical on the same frames
python benchmark.py speed --device pc       # ms per stage
python cv_lab.py                            # every intermediate image
```
