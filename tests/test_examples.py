import quality
from sort_images import assess, sort_images


def test_example_photos_get_the_documented_decisions(examples_dir):
    results = {r["file"]: r for r in sort_images(examples_dir, None, quality.Thresholds(),
                                                 copy_files=False)}
    assert results["gradeable.jpg"]["label"] == "gradeable"
    assert results["ungradeable_blurry.jpg"]["reason"] == "blurry"
    assert results["ungradeable_too_dark.jpg"]["reason"] == "too dark"


def test_unreadable_file_is_skipped(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    assert assess(str(bad), quality.Thresholds())["label"] == "skipped"
