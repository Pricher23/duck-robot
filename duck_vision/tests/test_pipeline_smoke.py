from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "samples" / "pose_sample.jpg"
MODELS = ROOT / "duck_vision" / "models"


@pytest.mark.skipif(not (MODELS / "pose_landmarker_lite.task").exists() or not SAMPLE.exists(),
                    reason="MediaPipe models or sample photo not downloaded")
def test_pipeline_finds_the_person(config):
    from pipeline import VisionPipeline
    frame = cv2.resize(cv2.imread(str(SAMPLE)), (640, 480))
    pipeline = VisionPipeline(config)
    try:
        result = None
        for frame_number in range(5):
            result = pipeline.process(frame, frame_number / 30)
        assert len(result.people) >= 1
        person = result.focus_person
        assert -1.0 <= person.offset_x <= 1.0
        assert 0.5 < person.distance_m < 6.0
        assert person.torso_histogram is not None
        assert set(pipeline.stage_times.average) >= {"pose", "hands", "classify"}
    finally:
        pipeline.close()
