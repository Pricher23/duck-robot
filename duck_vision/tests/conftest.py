import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DUCK_VISION_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DUCK_VISION_DIR))

from config_loader import load_config


@pytest.fixture
def config():
    loaded = load_config(profile="pc", run_mode="dry_run")
    loaded["body"]["drive_direction"] = 1
    return loaded


def fake_person(offset_x=0.0, distance_m=1.5):
    return SimpleNamespace(offset_x=offset_x, distance_m=distance_m)
