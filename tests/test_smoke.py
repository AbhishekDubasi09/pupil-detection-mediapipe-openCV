"""Smoke test: the eye-box helper and the command-line entry point."""
import os
import subprocess
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import main  # noqa: E402


def test_eye_box_adds_margin_and_clips_to_image():
    landmarks = {i: SimpleNamespace(x=0.0, y=0.0) for i in main.LEFT_EYE_INDICES}
    landmarks[main.LEFT_EYE_INDICES[1]] = SimpleNamespace(x=0.5, y=0.5)
    assert main.eye_box(landmarks, main.LEFT_EYE_INDICES, 200, 100) == (0, 0, 100 + main.MARGIN, 50 + main.MARGIN)


def test_help_runs():
    result = subprocess.run([sys.executable, "main.py", "--help"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "--image" in result.stdout
