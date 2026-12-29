"""Dataset discovery, integrity checks, and group-aware stratified splitting.

Everything here is READ-ONLY with respect to the dataset: nothing is renamed,
moved, deleted, or rewritten.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI window needed (VS Code, Colab, servers)
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config

MAX_EXAMPLES_IN_REPORT = 50


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------
@dataclass
class ImageRecord:
    path: Path
    class_name: str
    md5: str
    dhash: np.ndarray  # 64 booleans: a tiny visual "fingerprint"
    width: int
    height: int


@dataclass
class SplitScan:
    split_name: str
    records: list = field(default_factory=list)      # readable, supported images
    unsupported: list = field(default_factory=list)  # (path, extension)
    corrupted: list = field(default_factory=list)    # (path, error message)


# --------------------------------------------------------------------------
# Class folders and scanning
# --------------------------------------------------------------------------
def get_class_folders(split_dir: Path) -> list[Path]:
    """Sorted list of class sub-folders inside a split folder."""
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {split_dir}\n"
            f"Expected '{config.TRAIN_DIR.name}' and '{config.TEST_DIR.name}' "
            f"inside '{config.DATASET_DIR}'."
        )
    return sorted(p for p in split_dir.iterdir() if p.is_dir())


def get_class_names(split_dir: Path | None = None) -> list[str]:
    """Class names = sorted folder names of train/. Index in this list = label id."""
    return [p.name for p in get_class_folders(split_dir or config.TRAIN_DIR)]


def verify_class_folders_match(train_dir: Path | None = None,
                               test_dir: Path | None = None) -> None:
    """Raise ValueError if train/ and Test/ do not have identical class folders."""
    train_names = set(get_class_names(train_dir or config.TRAIN_DIR))
    test_names = set(get_class_names(test_dir or config.TEST_DIR))
    if train_names != test_names:
        raise ValueError(
            "train/ and Test/ class folders differ.\n"
            f"  only in train: {sorted(train_names - test_names)}\n"
            f"  only in Test : {sorted(test_names - train_names)}"
        )


def compute_dhash(img: Image.Image) -> np.ndarray:
    """Difference hash: shrink to 9x8 grayscale, compare neighbours -> 64 bits."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def scan_split(split_dir: Path, split_name: str) -> SplitScan:
    """Walk every class folder; classify each file as OK, unsupported, or corrupted."""
    scan = SplitScan(split_name=split_name)
    for class_dir in get_class_folders(split_dir):
        for path in sorted(p for p in class_dir.rglob("*") if p.is_file()):
            ext = path.suffix.lower()
            if ext not in config.SUPPORTED_EXTENSIONS:
                scan.unsupported.append((path, ext or "(no extension)"))
                continue
            try:
                data = path.read_bytes()
                with Image.open(io.BytesIO(data)) as img:
                    img.load()  # full decode: catches truncated files
                    width, height = img.size
                    dhash = compute_dhash(img)
                scan.records.append(
                    ImageRecord(path, class_dir.name, hashlib.md5(data).hexdigest(),
                                dhash, width, height)
                )
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
                    Image.DecompressionBombError) as exc:
                scan.corrupted.append((path, f"{type(exc).__name__}: {exc}"))
    return scan


def count_by_class(scan: SplitScan) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in scan.records:
        counts[r.class_name] += 1
    return dict(counts)


# --------------------------------------------------------------------------
# Duplicate detection
# --------------------------------------------------------------------------
def find_exact_duplicate_groups(records: list[ImageRecord]) -> list[list[ImageRecord]]:
    """Groups of byte-identical files inside one split."""
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        groups[r.md5].append(r)
    return [g for g in groups.values() if len(g) > 1]


def find_exact_duplicates_across(a: list[ImageRecord], b: list[ImageRecord]):
    """(record_in_a, record_in_b) pairs whose file bytes are identical."""
    by_md5: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in a:
        by_md5[r.md5].append(r)
    return [(ra, rb) for rb in b for ra in by_md5.get(rb.md5, [])]


def find_near_duplicates_across(a: list[ImageRecord], b: list[ImageRecord],
                                max_distance: int = config.NEAR_DUPLICATE_MAX_DISTANCE):
    """Visually similar (but not byte-identical) pairs between two splits."""
    if not a or not b:
        return []
    a_bits = np.stack([r.dhash for r in a])
    pairs = []
    for rb in b:
        dist = (a_bits != rb.dhash).sum(axis=1)
        for idx in np.where(dist <= max_distance)[0]:
            if a[idx].md5 != rb.md5:
                pairs.append((a[idx], rb, int(dist[idx])))
    return pairs


def cluster_near_duplicates(records: list[ImageRecord],
                            max_distance: int = config.NEAR_DUPLICATE_MAX_DISTANCE
                            ) -> np.ndarray:
    """Give every image a group id; near-identical images share the same id.

    Used so that copies of one photo (e.g. the same image saved as .jpg and
    .png) never end up on BOTH sides of the train/validation split, which would
    inflate validation scores. Union-find over pairs with small dHash distance.
    """
    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bits = np.stack([r.dhash for r in records])
    for start in range(0, n, 128):  # chunked to keep memory small
        chunk = bits[start:start + 128]
        dist = (chunk[:, None, :] != bits[None, :, :]).sum(axis=2)
        rows, cols = np.where(dist <= max_distance)
        for i, j in zip(rows + start, cols):
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[ri] = rj
    roots = [find(i) for i in range(n)]
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def find_train_records_overlapping_test(train_records: list[ImageRecord],
                                        test_records: list[ImageRecord],
                                        max_distance: int = config.NEAR_DUPLICATE_MAX_DISTANCE
                                        ) -> np.ndarray:
    """Indices of train records that are identical / near-identical to a Test image.

    Only the Test IMAGES are compared (never their labels). Removing these train
    images keeps the Test set a fair, untouched final exam.
    """
    test_md5 = {r.md5 for r in test_records}
    overlap = np.array([r.md5 in test_md5 for r in train_records], dtype=bool)
    if train_records and test_records:
        train_bits = np.stack([r.dhash for r in train_records])
        test_bits = np.stack([r.dhash for r in test_records])
        for start in range(0, len(train_records), 128):
            chunk = train_bits[start:start + 128]
            dist = (chunk[:, None, :] != test_bits[None, :, :]).sum(axis=2)
            overlap[start:start + 128] |= (dist.min(axis=1) <= max_distance)
    return np.where(overlap)[0]


# --------------------------------------------------------------------------
# Loading for training
# --------------------------------------------------------------------------
def load_split(split_dir: Path, class_names: list[str]):
    """Return (records, labels, scan). Labels follow the order of class_names.

    Corrupted / unsupported files are skipped (and kept in `scan` for reporting).
    """
    scan = scan_split(split_dir, Path(split_dir).name)
    index = {name: i for i, name in enumerate(class_names)}
    records = [r for r in scan.records if r.class_name in index]
    labels = np.array([index[r.class_name] for r in records], dtype=int)
    return records, labels, scan


def stratified_group_split(labels: np.ndarray, groups: np.ndarray,
                           val_fraction: float = config.VALIDATION_FRACTION,
                           seed: int = config.SEED):
    """Stratified train/validation split that keeps near-duplicate groups together.

    Uses StratifiedGroupKFold with k = round(1 / val_fraction) and takes the
    first fold as validation. Returns (train_idx, val_idx).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = max(2, int(round(1.0 / val_fraction)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    return train_idx, val_idx


# --------------------------------------------------------------------------
# Inspection report
# --------------------------------------------------------------------------
def save_class_distribution_chart(train_counts, test_counts, out_path: Path) -> None:
    classes = sorted(set(train_counts) | set(test_counts))
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(y - 0.2, [train_counts.get(c, 0) for c in classes], height=0.4, label="train")
    ax.barh(y + 0.2, [test_counts.get(c, 0) for c in classes], height=0.4, label="Test")
    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.invert_yaxis()
    ax.set_xlabel("Number of valid images")
    ax.set_title("Class distribution")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def inspect_dataset(root: Path | None = None) -> dict:
    """Scan train/ and Test/, print a report, save JSON + chart under outputs/."""
    root = Path(root) if root else config.ROOT_DIR
    dataset_dir = root / config.DATASET_DIR.name
    train_dir = dataset_dir / config.TRAIN_DIR.name
    test_dir = dataset_dir / config.TEST_DIR.name
    train_scan = scan_split(train_dir, train_dir.name)
    test_scan = scan_split(test_dir, test_dir.name)

    train_classes = [p.name for p in get_class_folders(train_dir)]
    test_classes = [p.name for p in get_class_folders(test_dir)]
    names_match = set(train_classes) == set(test_classes)
    train_counts, test_counts = count_by_class(train_scan), count_by_class(test_scan)

    train_dup_groups = find_exact_duplicate_groups(train_scan.records)
    test_dup_groups = find_exact_duplicate_groups(test_scan.records)
    label_conflicts = [g for g in train_dup_groups + test_dup_groups
                       if len({r.class_name for r in g}) > 1]
    exact_cross = find_exact_duplicates_across(train_scan.records, test_scan.records)
    near_cross = find_near_duplicates_across(train_scan.records, test_scan.records)

    train_groups = cluster_near_duplicates(train_scan.records)
    n_train_clusters = int(train_groups.max() + 1) if len(train_groups) else 0
    group_sizes = np.bincount(train_groups) if len(train_groups) else np.array([])
    n_multi = int((group_sizes > 1).sum())

    def rel(p):
        return str(Path(p).relative_to(root))

    print("=" * 70)
    print("DATASET INSPECTION REPORT")
    print("=" * 70)
    print(f"Class folders match between train/ and Test/: {names_match}")
    if not names_match:
        print(f"  only in train: {sorted(set(train_classes) - set(test_classes))}")
        print(f"  only in Test : {sorted(set(test_classes) - set(train_classes))}")
    print(f"\n{'Class':<45}{'train':>8}{'Test':>8}")
    print("-" * 61)
    for c in sorted(set(train_classes) | set(test_classes)):
        print(f"{c:<45}{train_counts.get(c, 0):>8}{test_counts.get(c, 0):>8}")
    print("-" * 61)
    print(f"{'TOTAL valid images':<45}{len(train_scan.records):>8}{len(test_scan.records):>8}")

    for scan in (train_scan, test_scan):
        print(f"\n[{scan.split_name}] unsupported files: {len(scan.unsupported)}, "
              f"corrupted files: {len(scan.corrupted)}")
        for p, ext in scan.unsupported[:10]:
            print(f"   unsupported ({ext}): {rel(p)}")
        for p, msg in scan.corrupted[:10]:
            print(f"   corrupted: {rel(p)} -> {msg}")

    print(f"\nExact duplicate groups inside train: {len(train_dup_groups)}")
    print(f"Exact duplicate groups inside Test : {len(test_dup_groups)}")
    print(f"Same image under DIFFERENT class labels (label conflict): {len(label_conflicts)}")
    print(f"Near-duplicate clusters inside train (2+ similar images): {n_multi} "
          f"of {n_train_clusters} clusters")
    print(f"Exact duplicates shared by train and Test: {len(exact_cross)}")
    print(f"Near-duplicate pairs between train and Test (dHash distance <= "
          f"{config.NEAR_DUPLICATE_MAX_DISTANCE}): {len(near_cross)}")
    if exact_cross or near_cross:
        print("\nWARNING: train and Test share identical or very similar images. "
              "Test accuracy may be optimistic because the test set is not fully "
              "independent.")
    print("\nNote: near-duplicate detection is a heuristic. It can miss crops or "
          "rotations of the same fish, so a clean result is NOT proof of independence.")

    report = {
        "class_names_match": names_match,
        "train_counts": train_counts,
        "test_counts": test_counts,
        "unsupported": {s.split_name: [rel(p) for p, _ in s.unsupported]
                        for s in (train_scan, test_scan)},
        "corrupted": {s.split_name: [[rel(p), m] for p, m in s.corrupted]
                      for s in (train_scan, test_scan)},
        "exact_duplicate_groups_train": len(train_dup_groups),
        "exact_duplicate_groups_test": len(test_dup_groups),
        "label_conflict_groups": len(label_conflicts),
        "near_duplicate_clusters_train": n_multi,
        "n_exact_cross": len(exact_cross),
        "n_near_cross": len(near_cross),
        "exact_duplicates_train_vs_test": [[rel(a.path), rel(b.path)]
                                           for a, b in exact_cross[:MAX_EXAMPLES_IN_REPORT]],
        "near_duplicates_train_vs_test": [[rel(a.path), rel(b.path), d]
                                          for a, b, d in near_cross[:MAX_EXAMPLES_IN_REPORT]],
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "dataset_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    save_class_distribution_chart(train_counts, test_counts,
                                  config.CHARTS_DIR / "class_distribution.png")
    print("\nSaved: outputs/reports/dataset_report.json, outputs/charts/class_distribution.png")
    return report
