import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS = {
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    for file_name, url in MODELS.items():
        target = MODELS_DIR / file_name
        if target.exists() and target.stat().st_size > 1_000_000:
            print(f"ok      {file_name} (already there)")
            continue
        print(f"download {file_name} ...")
        urllib.request.urlretrieve(url, target)
        print(f"ok      {file_name} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
