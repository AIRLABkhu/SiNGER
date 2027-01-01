"""CPU regression tests for the two classification metric utilities."""

import importlib
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PCT_TOL = 1e-5


@pytest.fixture(scope="module")
def metric_utils():
    # Load the actual engine utility and relative dist_fn from the source
    # tree without initializing the unrelated training package.
    name = "_singer_metric_test_package"
    package = ModuleType(name)
    package.__path__ = [str(ROOT / "mdistiller")]
    engine = ModuleType(f"{name}.engine")
    engine.__path__ = [str(ROOT / "mdistiller" / "engine")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, package.__name__, package)
        patch.setitem(sys.modules, engine.__name__, engine)
        try:
            yield importlib.import_module(f"{name}.engine.utils")
        finally:
            for module_name in list(sys.modules):
                if module_name.startswith(f"{name}.") and module_name != engine.__name__:
                    sys.modules.pop(module_name)


@pytest.fixture(scope="module")
def classification_rows():
    width = 1000
    rows, targets = [], []
    for i, label_rank in enumerate([1, 5, 6, 1, 2, 6, 1]):
        # A cyclic permutation gives every row distinct scores and changes
        # the top class across rows. The rank fixture is one-based.
        classes = [(37 * i + c) % width for c in range(width)]
        row = [0] * width
        for j, cls in enumerate(classes):
            row[cls] = width - j
        rows.append(row)
        targets.append(classes[label_rank - 1])
    return rows, targets


def expected_percentage(rows, targets, k):
    hits = 0
    for row, label in zip(rows, targets, strict=True):
        ordered = sorted(range(len(row)), key=row.__getitem__, reverse=True)
        hits += label in ordered[:k]
    return 100 * hits / len(rows)


def native_percentages(utils, rows, labels):
    scores = torch.tensor(rows, dtype=torch.float32, device="cpu")
    targets = torch.tensor(labels, dtype=torch.long, device="cpu")
    return tuple(value.item() for value in utils.accuracy(scores, targets, topk=(1, 5)))


def test_topk_percentages_count_all_ranks_up_to_k(metric_utils, classification_rows):
    rows, targets = classification_rows
    expected = tuple(expected_percentage(rows, targets, k) for k in (1, 5))
    assert expected == (300 / 7, 500 / 7)
    assert native_percentages(metric_utils, rows, targets) == pytest.approx(
        expected, abs=PCT_TOL, rel=0
    )


def test_unequal_batches_are_weighted_by_sample_count(metric_utils, classification_rows):
    rows, targets = classification_rows
    meters = [metric_utils.AverageMeter(), metric_utils.AverageMeter()]
    for lo, hi, expected in ((0, 4, (50, 75)), (4, 7, (100 / 3, 200 / 3))):
        batch_rows, batch_targets = rows[lo:hi], targets[lo:hi]
        reference = tuple(expected_percentage(batch_rows, batch_targets, k) for k in (1, 5))
        assert reference == expected
        actual = native_percentages(metric_utils, batch_rows, batch_targets)
        assert actual == pytest.approx(reference, abs=PCT_TOL, rel=0)
        for meter, percentage in zip(meters, actual, strict=True):
            meter.update(percentage, hi - lo)
            assert meter.count == hi
            assert meter.val == percentage

    for k, meter in zip((1, 5), meters, strict=True):
        reference = expected_percentage(rows, targets, k)
        assert meter.avg == pytest.approx(reference, abs=PCT_TOL, rel=0)
        assert meter.sum == pytest.approx(reference * len(rows), abs=7 * PCT_TOL, rel=0)
        meter.reset()
        assert (meter.val, meter.avg, meter.sum, meter.count) == (0, 0, 0, 0)
