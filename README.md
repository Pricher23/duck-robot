# DUCK: a gesture-controlled follower robot

A webcam on a servo "neck" tracks a person, a 4WD mecanum robot follows them, and hand gestures switch modes.
The computer-vision part (my contribution) is:

1. **Person detection + target lock**: MediaPipe Pose, plus my own appearance-based lock on the person who gave the FOLLOW gesture.
2. **Pose-guided hand ROI**: wrist and elbow landmarks from Pose say where to crop the hands from the full-resolution frame, and the hand model runs only on those crops. It works at 1.5–3 m and is faster.
3. **My own gesture classifier**: a dataset I recorded myself, kNN vs MLP vs SVM, accuracy, confusion matrix, accuracy vs distance, and a train-at-1 m / test-at-2 m generalisation test.
4. **Visual servoing**: P-control of the neck from the person's horizontal offset; the body rotates when the neck passes a threshold; forward/back speed comes from the person's apparent size.
5. **Robust state machine**, temporal smoothing, live debug overlay, and benchmarks (FPS / latency per stage on PC vs laptop vs Pi).
6. **A classical (non-neural) second pipeline** on the same hand crops, built only from course methods (`classic_cv.py`): Gaussian blur → YCrCb colour space → skin threshold (seeded from the palm, or Otsu) → opening/closing → connected components → contour, convex hull, shape descriptors (circularity, solidity, Hu moments) → convexity defects = finger count → gesture. It runs next to the MLP so the two can be compared live and in `benchmark.py accuracy`. `cv_lab.py` shows every intermediate image (also histogram + Otsu, Canny, FFT magnitude).

See **CV_REPORT.md** for the full computer-vision write-up mapped to the course chapters.

```mermaid
flowchart LR
    CAM[USB webcam<br/>640x480 MJPG<br/>capture thread] --> POSE[MediaPipe Pose<br/>on 320x240]
    POSE --> LOCK[Target lock<br/>clothes colour + position]
    LOCK --> ROI[Pose-guided hand ROI<br/>crops from full frame]
    ROI --> HANDS[MediaPipe Hand<br/>landmarks on crops]
    HANDS --> CLF[My classifier<br/>kNN / MLP / rules]
    CLF --> SMOOTH[Temporal smoothing<br/>hold 0.4 s]
    ROI --> CLASSIC[Classical CV<br/>skin, morphology,<br/>contour, finger count]
    CLASSIC -.compare.-> CLF
    SMOOTH --> SM[State machine<br/>IDLE FOLLOW STAY STOP SEARCH]
    LOCK --> CTRL
    SM --> CTRL[Controller<br/>neck P-control + body]
    CTRL --> LINK[Robot link<br/>12 Hz + heartbeat]
    LINK --> SER[USB serial / TCP]
    SER --> ARD[Arduino UNO<br/>watchdog 500 ms]
    ARD --> MOT[4 mecanum motors]
    ARD --> NECK[Neck servo]
    classDef mine fill:#d4f4dd,stroke:#2a7;
    class LOCK,ROI,CLF,CLASSIC,SMOOTH,SM,CTRL mine;
```
(Green = my own work; the rest is MediaPipe / hardware.)

## Folder layout

```
DUCK/
├── duck_vision/            the program (runs on PC, laptop and Pi)
│   ├── main.py             main loop: read it top to bottom
│   ├── config.yaml         ALL settings (one place)
│   ├── camera.py           threaded capture, keeps only the newest frame
│   ├── pipeline.py         CV steps of one frame (used by main, benchmark, collector)
│   ├── person_tracker.py   MediaPipe Pose + target lock
│   ├── hand_gestures.py    pose-guided ROI -> hand landmarks -> classifier
│   ├── gesture_features.py features + rule-based fallback classifier
│   ├── smoothing.py        temporal smoothing of gestures
│   ├── state_machine.py    IDLE / FOLLOW / STAY / STOP / SEARCH
│   ├── controller.py       visual servoing: neck + wheels
│   ├── robot_link.py       serial / TCP / dry-run command sender (background thread)
│   ├── overlay.py          debug drawing, MJPEG web stream, MP4 recording
│   ├── keyboard_input.py   keys from the window / SSH terminal / web buttons
│   ├── perf.py             timing + "too slow" advice
│   ├── collect_gestures.py record my gesture dataset
│   ├── train_gestures.py   train kNN vs MLP vs SVM, write reports/
│   ├── classic_cv.py       classical recogniser: skin, morphology, contour, finger count (no neural net)
│   ├── cv_lab.py           "CV lab" view: every intermediate image side by side (presentation / video)
│   ├── benchmark.py        speed per stage + accuracy vs distance
│   ├── download_models.py  fetch the MediaPipe .task models
│   ├── models/  data/  reports/  recordings/  tests/
├── firmware/duck_firmware/ Arduino UNO firmware (serial protocol, watchdog)
├── firmware/servo_type_test/  is the neck servo positional or 360°?
├── pi_bridge/bridge.py     remote mode: camera stream + command relay on the Pi
├── samples/                test photos + make_test_video.py (testing without a webcam)
├── setup_windows.ps1  setup_pi.sh
└── README.md  CV_REPORT.md
```

## Gestures

| Gesture | Shape | Default action |
|---|---|---|
| V_SIGN | index + middle finger up | **follow**: lock onto this person and follow them |
| FIST | closed fist | **stay**: body stays, neck keeps tracking |
| OPEN_PALM | open hand, fingers up | **stop**: motors stop (neck still tracks); always wins |
| NONE | anything else | nothing |

Hold the hand **up** (wrist above the elbow) for ~0.4 s. Lowered hands are ignored on purpose.
Keyboard: **Space** = emergency stop (latched), **Q/Esc** = quit, **R** = record, **W/S** forward/back, **A/D** strafe, **Z/C** rotate.

---

## Setup on Windows (PC or laptop)

```powershell
cd D:\Theo\Uni\ISR\CV\DUCK
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
cd duck_vision
..\.venv\Scripts\python.exe main.py --mode dry_run          # webcam, no robot
```
No webcam yet? `..\.venv\Scripts\python.exe ..\samples\make_test_video.py` and then `main.py --mode dry_run --source ..\samples\test_person.mp4`.

**Copy to the laptop:** copy the `DUCK` folder **without `.venv` and `tools`** (USB stick, or zip it), then run `setup_windows.ps1` on the laptop and set `profile: laptop` in `config.yaml`.

## Setup on the Raspberry Pi (4B or 5)

1. Flash **Raspberry Pi OS (64-bit, Bookworm)** with Raspberry Pi Imager. In the Imager settings: hostname **`duckpi`**, a username (below: `pi`), your phone hotspot's Wi-Fi, **SSH enabled**.
2. On the PC, copy the project (PowerShell; the archive keeps the models and your trained model, and leaves out the Windows-only `.venv`):
   ```powershell
   tar --exclude=.venv --exclude=tools --exclude=__pycache__ --exclude=.pytest_cache --exclude=recordings --exclude=.git -czf $env:TEMP\duck.tgz -C D:\Theo\Uni\ISR\CV DUCK
   scp $env:TEMP\duck.tgz pi@duckpi.local:~/
   ssh pi@duckpi.local "tar -xzf duck.tgz && rm duck.tgz"
   ```
   (`duckpi.local` not found? Use the Pi's IP from your phone's hotspot screen.)
3. On the Pi:
   ```bash
   ssh pi@duckpi.local
   cd ~/DUCK && bash setup_pi.sh          # ~10 min; then log out and in once (serial/camera groups)
   cd ~/DUCK/duck_vision
   ../.venv/bin/python main.py --profile pi4 --mode local --headless
   ```
4. Watch the overlay from the laptop or phone: **http://duckpi.local:8080/** (it has E-STOP / Record / Quit buttons).
5. Optional autostart at boot: `bash setup_pi.sh --autostart pi4` (logs: `journalctl -u duck -f`).

Updating code later: repeat step 2 (it overwrites the files and keeps `.venv`).
Getting reports back: `scp pi@duckpi.local:~/DUCK/duck_vision/reports/benchmark_pi4.csv duck_vision\reports\`

The exact pinned versions (`requirements.txt`) all have official **aarch64 wheels for Python 3.11** on PyPI, including `mediapipe==1.4.0`, so `pip install -r requirements.txt` works on the Pi as-is.

## Run modes (only `config.yaml` changes)

| Mode | Where the vision runs | Camera | Commands | Set in config.yaml |
|---|---|---|---|---|
| `local` | Pi (main demo, headless) or PC | USB webcam (`0`) | USB serial to the Arduino | `run_mode: local` |
| `remote` | laptop | `http://duckpi.local:8081/stream.mjpg` from `pi_bridge/bridge.py` | TCP to the bridge (port 5005) | `run_mode: remote` |
| `dry_run` | anywhere | webcam, video file or URL | printed only | `run_mode: dry_run` |

Each mode's camera source and command sink are in the `run_modes:` block; `--mode` and `--source` on the command line override them for one run.

**Remote mode** (use it if the Pi is too slow): on the Pi run `cd ~/DUCK && .venv/bin/python pi_bridge/bridge.py`; on the laptop set `run_mode: remote` and `profile: laptop`, then run `main.py`. If the laptop disconnects, the bridge sends STOP immediately.

## HOW TO CHANGE THINGS

All in `duck_vision/config.yaml` unless the table says otherwise. Restart `main.py` after editing.

| I want to... | File + exact setting | Example |
|---|---|---|
| make the robot faster / slower | `body.drive_max_speed` (and the firmware hard cap `MAX_SPEED` in `duck_firmware.ino`) | `drive_max_speed: 200` (needs `MAX_SPEED 200` too) |
| change the slowest speed (motors stall) | `body.drive_min_speed`, `body.turn_min_speed`; firmware `MIN_SPEED` | `drive_min_speed: 110` |
| change the follow distance | `body.follow_distance_m` | `follow_distance_m: 1.0` |
| stop it driving back and forth | `body.distance_deadband_m` (bigger) | `distance_deadband_m: 0.4` |
| make the neck turn faster / slower | `neck.kp_per_second` (and `neck.max_speed_deg_s`) | `kp_per_second: 4.0` |
| fix the neck turning AWAY from me | `neck.direction` | `direction: -1` |
| fix the body rotating the wrong way | `body.turn_direction` | `turn_direction: -1` |
| make the body turn earlier | `body.turn_threshold_deg` (smaller) | `turn_threshold_deg: 12` |
| use a 360° (continuous) neck servo | `neck.servo_type` | `servo_type: continuous` |
| use a fixed camera (no neck) | `neck.neck_enabled` | `neck_enabled: false` |
| move the neck servo to another pin | `duck_firmware.ino` → `NECK_PIN` | `const int NECK_PIN = 10;` then re-upload |
| change what a gesture does | `gesture_actions` block | `FIST: stop` |
| add a new gesture | 1. give it a key in `CLASS_KEYS` in `collect_gestures.py`, e.g. `ord("4"): "THUMB_UP"`; 2. record it; 3. run `train_gestures.py` (needs `classifier: auto` or `ml`; the rules only know the 3 built-in gestures); 4. add it to `gesture_actions` | `THUMB_UP: speed_up` |
| hold a gesture shorter / longer | `gestures.hold_seconds` (profiles can override it) | `hold_seconds: 0.3` |
| fewer false gestures | `gestures.min_confidence` (higher) or `gestures.agreement_ratio` (higher) | `min_confidence: 0.75` |
| use the rules instead of my model | `gestures.classifier` | `classifier: rules` |
| let the CLASSICAL pipeline (no neural net) drive the robot | `gestures.classifier`, optionally `classic_cv.use_hand_landmarks` | `classifier: classic`, `use_hand_landmarks: false` |
| hide / show the classical CV strip in the overlay | `classic_cv.show_panel` (or switch it off: `classic_cv.enabled`) | `show_panel: false` |
| make the skin mask accept more / fewer pixels | `classic_cv.skin_seed_std_factor` | `skin_seed_std_factor: 3.0` |
| count shallower finger gaps | `classic_cv.defect_min_depth_fraction` (smaller) | `defect_min_depth_fraction: 0.09` |
| remove bigger noise specks / fill bigger holes | `classic_cv.open_kernel` / `classic_cv.close_kernel` | `open_kernel: 7` |
| compare kNN / MLP / SVM, or test 1 m → 2 m | `train_gestures.py` options | `py train_gestures.py --split distance` |
| change the camera resolution | `camera.capture_width/height` | `capture_width: 800` / `capture_height: 600` |
| make Pose faster | `vision.process_width/height` (or the profile) | `process_width: 256`, `process_height: 192` |
| run the hand model less often | `vision.hand_every_n_frames` (or the profile) | `hand_every_n_frames: 3` |
| switch PC / laptop / Pi settings | `profile` | `profile: pi5` |
| switch local / remote / dry run | `run_mode` | `run_mode: remote` |
| use a video file instead of the webcam | `run_modes.dry_run.camera_source` or `--source` | `--source ..\samples\test_person.mp4` |
| set the Arduino port by hand | `robot.serial_port` | `serial_port: COM5` or `/dev/ttyUSB0` |
| use the ultrasonic sensor | `robot.ultrasonic_enabled`, `robot.safety_stop_cm` | `ultrasonic_enabled: true` |
| allow drive + turn at the same time | `body.arc_turns_enabled` (only after the SIDES test!) and `body.pwm1_side` | `arc_turns_enabled: true` |
| record the demo automatically | `display.record_on_start` | `record_on_start: true` |
| change the overlay web port | `display.stream_port` | `stream_port: 8090` |
| lock harder onto my clothes colour | `target_lock.appearance_weight`, `target_lock.min_match_score` | `min_match_score: 0.55` |
| search longer before giving up | `state_machine.search_timeout_seconds` | `search_timeout_seconds: 15` |

## Computer vision lab view (for explaining / the video)

```powershell
cd duck_vision
..\.venv\Scripts\python.exe cv_lab.py            # webcam; add --record to save an MP4, s = snapshot, c = CLAHE
```
Left: camera with pose, target and hand ROIs. Right: hand crop, Cr channel, skin threshold, morphology,
contour + hull + convexity defects, Canny edges. Bottom: histogram + Otsu threshold, FFT magnitude, and
the MLP answer vs the classical answer (AGREE / DISAGREE). Settings: `classic_cv.*` in `config.yaml`.
To let the classical pipeline drive the robot instead of the MLP: `gestures.classifier: classic`
(and `classic_cv.use_hand_landmarks: false` to switch MediaPipe hands off completely).

On the Pi (headless) the same 4-step strip is drawn in the overlay stream (`classic_cv.show_panel`).
To hide the harmless "Corrupt JPEG data" camera warnings on the Pi, run:
`../.venv/bin/python main.py --profile pi5 --mode local --headless 2> >(grep -v "Corrupt JPEG" >&2)`

## Measuring (for the report)

```powershell
cd duck_vision
..\.venv\Scripts\python.exe collect_gestures.py --distance 1     # record (keys 1/2/3/0), then 2 m, 3 m
..\.venv\Scripts\python.exe train_gestures.py                    # kNN vs MLP -> reports/
..\.venv\Scripts\python.exe benchmark.py speed --device pc       # FPS + ms per stage -> reports/
..\.venv\Scripts\python.exe benchmark.py accuracy --distance 2   # live accuracy at 2 m -> reports/
..\.venv\Scripts\python.exe -m pytest -q tests                   # unit tests
```

## Firmware

Open `firmware/duck_firmware/duck_firmware.ino` in the Arduino IDE → board **Arduino UNO** → the CH340 COM port → Upload.
Every setting is in the SETTINGS block at the top. Protocol (115200 baud, one line per command):
`PING` → `PONG` · `MOVE FWD 150` · `DRIVE 150 0 FWD` · `STOP` · `NECK 90` · `NECKV 100` · `DIST` · `ULTRA 1 20` · `TEST` · `SIDES` · `INFO`.
Watchdog: no valid command for 500 ms → motors stop.

Compile check without the IDE (portable arduino-cli in `tools/`):
`.\tools\arduino-cli\arduino-cli.exe compile --fqbn arduino:avr:uno --config-file tools\arduino-cli\arduino-cli.yaml firmware\duck_firmware`

## Troubleshooting

| Problem | Fix |
|---|---|
| **No COM port / "No Arduino serial port found"** | The UNO clone uses a **CH340** USB chip. Windows: install the CH340 driver (search "CH341SER" from wch.cn), then check Device Manager → Ports for "USB-SERIAL CH340 (COMx)". Try another USB cable: many USB-C cables are charge-only. Pi: `ls /dev/ttyUSB* /dev/ttyACM*`. |
| **"Permission denied" on /dev/ttyUSB0 (Pi)** | `sudo usermod -aG dialout $USER`, then log out and in (setup_pi.sh does this). |
| **Upload fails / "no PONG" / garbage** | **Unplug the Bluetooth module**: it sits on D0/D1 (RX/TX), the same lines as USB serial. Also close the Arduino Serial Monitor (only one program can open the port). |
| **Robot does nothing for 2 s after start** | Normal: opening the serial port **resets the UNO** (DTR line). The program waits `robot.reset_wait_seconds` and sends PING until PONG. |
| **Motors twitch / stop every half second** | The watchdog fires: commands arrive too slowly. Keep `robot.command_rate_hz` ≥ 8 and `heartbeat_seconds` ≤ 0.25. |
| **Pi reboots or the webcam drops when the motors start** | Power: the Pi must run from the power bank only; the motors and servo run from the 2×18650 cells. Check `vcgencmd get_throttled` (0x0 = fine; 0x50005 = undervoltage). Charge the cells. On a Pi 5 with a 3 A bank, USB peripherals get only 600 mA in total: connect only the webcam and the Arduino. |
| **Motors hum but don't turn** | Speed below what TT motors need: raise `drive_min_speed` / `turn_min_speed` / firmware `MIN_SPEED`, or charge the batteries. |
| **Neck spins forever** | It is a 360° servo: set `neck.servo_type: continuous`, or `neck_enabled: false`. |
| **Camera not found** | Another program uses the webcam (Teams/Zoom/browser). Try `camera_source: 1`. Windows: `camera.backend: msmf`. Pi: `v4l2-ctl --list-devices`. |
| **Low FPS** | The program prints exactly what to lower (`[perf]` lines). Use the `pi4`/`pi5` profile, `show_window: false`, or remote mode. |
| **Gestures not recognised far away** | Look at the cyan hand boxes in the overlay: no box = Pose doesn't see your wrist raised above the elbow. Box but "no hand" = too small/blurred: more light, `camera.capture_width: 800`, or record more training data at that distance. |
| **`ImportError: libGL.so.1` on the Pi** | `sudo apt install libgl1` (setup_pi.sh does this). |
