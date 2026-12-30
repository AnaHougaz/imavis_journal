"""Tests that do not need the photographs or the network weights."""
import numpy as np
import pandas as pd
import pytest
from src.camera import PIXEL_PITCH_MM, PPM_BINS, PPM_LABELS, parse_fname
from src.evaluation.evaluate_par import score
from scripts import verify_results


def test_file_name():
    assert parse_fname("shot_10_d_40_f_50.JPG") == (40.0, 50.0)


def test_ppm_equation():
    # PPM = f / (w d): 140 mm at 20 m with the 4.79 um pixel pitch of the Nikon D7000
    assert 140 / (PIXEL_PITCH_MM * 20) == pytest.approx(1461.7, abs=.1)
    assert len(PPM_LABELS) == len(PPM_BINS) - 1


def test_tilted_scale_reduces_to_frontal():
    S = lambda f, y, t, D: (f / np.cos(t) - y * np.sin(t)) / D
    assert S(.05, .008, 0., 40.) == pytest.approx(.05 / 40)
    assert S(.05, .008, .3, 40.) != pytest.approx(.05 / 40)


def test_constant_answer_gives_half():
    q = pd.DataFrame(dict(attr="hat", y=[1, 0, 0, 0], ok=[False, True, True, True]))
    assert score(q).mA["hat"] == .5


def test_paper_numbers():
    assert verify_results.main() == 0
