"""Tests for class mapping, loading, duplicate handling, and splitting."""
import numpy as np
import pytest
from PIL import Image

from src import config
from src import dataset_loader as dl


def _make_image(path, seed, size=(64, 64)):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (*size, 3), dtype=np.uint8)).save(path)


@pytest.fixture()
def tiny_dataset(tmp_path):
    for split in ("train", "Test"):
        for cls in ("A disease", "Healthy"):
            (tmp_path / split / cls).mkdir(parents=True)
    for i in range(6):
        _make_image(tmp_path / "train" / "A disease" / f"a{i}.jpg", i)
        _make_image(tmp_path / "train" / "Healthy" / f"h{i}.png", 100 + i)
    return tmp_path


def test_class_names_sorted_and_stable(tiny_dataset):
    assert dl.get_class_names(tiny_dataset / "train") == ["A disease", "Healthy"]


def test_mismatching_class_folders_raise(tiny_dataset):
    (tiny_dataset / "Test" / "Extra class").mkdir()
    with pytest.raises(ValueError):
        dl.verify_class_folders_match(tiny_dataset / "train", tiny_dataset / "Test")


def test_missing_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        dl.get_class_folders(tmp_path / "nope")


def test_load_split_skips_corrupted_and_unsupported(tiny_dataset):
    (tiny_dataset / "train" / "Healthy" / "broken.jpg").write_bytes(b"not an image")
    (tiny_dataset / "train" / "Healthy" / "notes.txt").write_text("hi")
    records, labels, scan = dl.load_split(tiny_dataset / "train", ["A disease", "Healthy"])
    assert len(records) == 12 and len(labels) == 12
    assert len(scan.corrupted) == 1 and len(scan.unsupported) == 1
    assert set(labels) == {0, 1}


def test_copies_of_same_image_share_a_group_and_stay_on_one_side(tiny_dataset):
    # same picture saved twice in different formats -> must never be split apart
    img = Image.open(tiny_dataset / "train" / "A disease" / "a0.jpg")
    img.save(tiny_dataset / "train" / "A disease" / "a0_copy.png")
    records, labels, _ = dl.load_split(tiny_dataset / "train", ["A disease", "Healthy"])
    groups = dl.cluster_near_duplicates(records)
    names = [r.path.name for r in records]
    assert groups[names.index("a0.jpg")] == groups[names.index("a0_copy.png")]
    for seed in range(5):
        tr, va = dl.stratified_group_split(labels, groups, 0.34, seed)
        in_train = {names[i] for i in tr}
        in_val = {names[i] for i in va}
        assert ("a0.jpg" in in_train) == ("a0_copy.png" in in_train)
        assert not (in_train & in_val)


def test_overlap_with_test_is_detected(tiny_dataset):
    Image.open(tiny_dataset / "train" / "Healthy" / "h0.png").save(
        tiny_dataset / "Test" / "Healthy" / "leak.png")
    names = ["A disease", "Healthy"]
    train, _, _ = dl.load_split(tiny_dataset / "train", names)
    test, _, _ = dl.load_split(tiny_dataset / "Test", names)
    idx = dl.find_train_records_overlapping_test(train, test)
    assert [train[i].path.name for i in idx] == ["h0.png"]


@pytest.mark.skipif(not config.TRAIN_DIR.exists() or not config.TEST_DIR.exists(),
                    reason="real dataset not present")
def test_real_dataset_class_folders_match():
    dl.verify_class_folders_match()
    assert len(dl.get_class_names()) == 7
