# DUCK: the computer vision part

## The problem

The robot has one ordinary USB webcam, mounted on a servo about 25 cm above the floor. From that camera, in real time and on a Raspberry Pi, it has to find the person it should follow, work out their direction and distance, read their hand gestures from 1-3 m away, and turn all of this into motor commands.

In short, the CV work in this project is:

1. a vision pipeline that combines a pretrained body/hand detector with my own processing steps (hand regions chosen from the body pose, a colour histogram lock on the target person, a pinhole distance estimate);
2. my own gesture recogniser: my own dataset, my own features and three classifiers (kNN, MLP, SVM), evaluated with cross-validation, a test set, a confusion matrix and a train at 1 m / test at 2 m experiment;
3. a second gesture recogniser that uses only classical methods from the course (colour spaces, thresholding, morphology, connected components, contours, shape descriptors, convexity defects), compared with the learned one;
4. visual servoing: image measurements drive P-controllers for the neck and the wheels.

## 1. What comes from MediaPipe and what I wrote

| Step | Source | Course topic |
|---|---|---|
| Capture: 640x480 MJPG, a background thread keeps only the newest frame | mine (`camera.py`) | Image acquisition |
| Body keypoints, 33 per person | MediaPipe Pose (pretrained CNN) | CNNs |
| Target lock: HSV histogram of the torso, Bhattacharyya distance, position term, slowly updated template | mine (`person_tracker.py`) | Colour spaces, histograms, tracking |
| Distance from apparent size: pinhole model d = k / (torso height / image height), calibrated with one measurement | mine (`person_tracker.py`) | Image formation, calibration |
| Hand regions: a square crop around each raised wrist, moved along the forearm, sized from the shoulder width, cut from the full resolution frame and upscaled | mine (`hand_gestures.py`) | Regions of interest |
| Hand keypoints, 21 per crop | MediaPipe Hand Landmarker (CNN) | CNNs |
| Features: landmarks normalised for position, scale and left/right hand, finger straightness ratios, fingertip distances (69 values) | mine (`gesture_features.py`) | Shape description, features |
| Classifier: my dataset (1498 samples, 4 classes, 1 m and 2 m), kNN vs MLP vs SVM, grid search, 5-fold CV | mine (`train_gestures.py`) | Pattern recognition, SVM |
| Classical recogniser without a neural network (section 3) | mine (`classic_cv.py`) | Filtering, colour, thresholding, morphology, shape |
| Temporal smoothing and state machine | mine (`smoothing.py`, `state_machine.py`) | Tracking over time |
| Visual servoing: image offset to angle (camera FOV), neck P-control, body rotation, distance to speed | mine (`controller.py`) | Applications |
| Evaluation: confusion matrices, accuracy vs distance, time per stage | mine (`train_gestures.py`, `benchmark.py`) | Methodology |

I use MediaPipe the way the course uses other trained detectors such as Viola-Jones: as one building block. The rest of the system and the decisions it makes are my code.

## 2. The learned gesture recogniser

I recorded the dataset with `collect_gestures.py`: OPEN_PALM, FIST, V_SIGN and NONE (raised hands in other shapes), 1498 samples in total, at 1 m and 2 m, with both hands.

Results with a random 80/20 stratified split (`reports/training_report.md`):

| Model | 5-fold CV (train) | Test accuracy |
|---|---|---|
| kNN (k = 1) | 97.1% | 99.3% |
| MLP (64-32) | 97.7% | 99.3% |
| SVM (RBF, C = 100) | 98.0% | 99.3% |
| Hand-written rules | - | 94.7% |

The three models tie on the test set, so the robot uses the fastest one, the MLP.

Consecutive frames of one recording are very similar, so a random split gives optimistic numbers. A fairer test is to train only on the 1 m recordings and test only on the 2 m ones (`reports/generalisation_1m_to_2m/`). That gives kNN 100%, MLP 98.9% and SVM 100%. At 2 m the hand is about half the size in the image, but the features are normalised by the palm size, so the classifier sees almost the same numbers.

## 3. The classical recogniser (`classic_cv.py`)

This runs on the same hand crop as the learned recogniser:

1. Gaussian blur (5x5) to reduce noise.
2. Conversion from BGR to YCrCb. Brightness is separated from colour, and skin pixels form a compact group in the Cr/Cb plane.
3. Skin threshold. The Cr/Cb limits are the mean plus or minus 2.5 standard deviations of the palm pixels, sampled at the hand landmark positions, so they adapt to the person and the light. Without landmarks it falls back to Otsu's threshold on Cr.
4. The forearm is removed: everything behind the line through the wrist, perpendicular to the hand, is erased.
5. Morphological opening (5 px ellipse) removes small specks and closing (9 px) fills holes.
6. Connected components: keep the blob under the palm centre, or the largest one.
7. Contour and convex hull, with circularity 4πA/P², solidity A/A_hull, extent, aspect ratio and the 7 Hu moments.
8. Convexity defects: a gap between two fingers is a defect deeper than 12% of the hand size with an angle under 95 degrees. Number of fingers = number of gaps + 1.
9. Decision: 0 gaps and solidity at least 0.82 gives FIST, 1 gap gives V_SIGN, 3 or more gaps give OPEN_PALM, anything else is NONE.

It takes about 1-3 ms per crop on a PC. It runs next to the MLP and both answers are shown live (overlay strip and `cv_lab.py`). `benchmark.py accuracy` measures both on the same frames. Setting `gestures.classifier: classic` lets it drive the robot on its own.

The robot still uses the learned recogniser by default because colour segmentation fails when the background is skin coloured (wood, beige walls, the face behind the hand), with short sleeves, and under coloured light. The landmarks do not have these problems. Comparing the two on the same data shows where each one breaks.

`cv_lab.py` also shows the grey level histogram with the Otsu threshold, Canny edges, the FFT magnitude spectrum of the crop and optional CLAHE equalisation for dark rooms. These views are for inspection and are not used in the decision.

## 4. From the image to motion

- The horizontal offset of the torso centre (from -1 to +1) times half the horizontal field of view gives the angle error in degrees. A P-controller turns the neck, with a deadband and a rate limit, scaled by the frame time so it behaves the same at 8 and at 30 FPS.
- The bearing is the neck angle plus the angle in the image. Above 20 degrees the body rotates and the neck re-centres.
- The pinhole distance sets the forward speed toward a 2 m follow distance. If the person comes closer, the robot stops and waits instead of reversing.

## 5. Speed

`benchmark.py speed` measures every stage. On the PC with the test video: Pose about 15-27 ms, hands about 10 ms per crop, classifier about 0.2 ms, classical pipeline about 1-3 ms per crop. On the Raspberry Pi 5 the whole loop runs at about 7.5 FPS on the robot. What keeps it fast: Pose runs on a 320x240 copy, the hand model runs only on small crops of raised hands, capture keeps only the newest frame, and serial communication does not block.

## 6. Limitations

- On the Pi only one person per frame is detected, and MediaPipe chooses which one. The colour lock can reject a stranger, but it cannot find the target behind them.
- The distance from torso size is approximate (about 20-30% error) and worse when the person turns sideways.
- The classical recogniser needs a background that is not skin coloured.
- The camera is low (about 25 cm). From the pinhole model, closer than about 1.5 m it only sees the legs, so Pose loses the person. This is why the follow distance is 2 m and the webcam is tilted up.

## 7. Reproducing the numbers

```
python train_gestures.py                    # random split, results in reports/
python train_gestures.py --split distance   # train at 1 m, test at 2 m
python benchmark.py accuracy --distance 1   # live test, MLP and classical on the same frames
python benchmark.py speed --device pc       # time per stage
python cv_lab.py                            # all intermediate images
```
