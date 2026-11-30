import cv2
import numpy as np

import quality
from conftest import make_retina

DEFAULTS = quality.Thresholds()


def test_sharp_photo_passes(retina):
    m = quality.measure(retina)
    assert m.retina_found
    assert quality.decide(m, DEFAULTS) == (True, "passed all checks")


def test_diameter_is_measured_in_original_pixels(retina):
    m = quality.measure(retina)
    assert abs(m.diameter_px - 2 * 0.45 * 1200) < 25


def test_blurred_photo_is_rejected_as_blurry(retina):
    blurry = cv2.GaussianBlur(retina, (0, 0), 25)
    ok, reason = quality.decide(quality.measure(blurry), DEFAULTS)
    assert not ok and reason == "blurry"


def test_dark_photo_is_rejected():
    ok, reason = quality.decide(quality.measure(make_retina(brightness=30)), DEFAULTS)
    assert not ok and reason == "too dark"


def test_washed_out_photo_is_rejected():
    pale = make_retina(vessels=False)
    pale[pale.max(axis=2) > 0] = (230, 230, 230)
    ok, reason = quality.decide(quality.measure(pale), DEFAULTS)
    assert not ok and reason == "washed out"


def test_low_resolution_photo_is_rejected():
    small = cv2.resize(make_retina(), (300, 300), interpolation=cv2.INTER_AREA)
    ok, reason = quality.decide(quality.measure(small), DEFAULTS)
    assert not ok and reason == "resolution too low"


def test_black_image_has_no_retina():
    m = quality.measure(np.zeros((500, 500, 3), np.uint8))
    assert not m.retina_found
    assert quality.decide(m, DEFAULTS) == (False, "no retina detected")


def test_sharpness_ignores_jpeg_resaving(retina):
    blurry = cv2.GaussianBlur(retina, (0, 0), 25)
    _, buffer = cv2.imencode(".jpg", blurry, [cv2.IMWRITE_JPEG_QUALITY, 60])
    resaved = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    before = quality.measure(blurry).sharpness
    after = quality.measure(resaved).sharpness
    assert after < DEFAULTS.min_sharpness
    assert abs(after - before) < 1.0
