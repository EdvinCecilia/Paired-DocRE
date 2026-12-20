"""CPU equivalence checks against the original full-candidate sweep."""

import numpy as np
import pytest

from scripts.eval_major_revision_sealed import operating_points
from scripts.kbs_threshold_sweep import select_offsets


def _check(scores, correct, doc, gold, samples, floors):
    scores = np.asarray(scores, dtype=np.float32)
    correct = np.asarray(correct, dtype=bool)
    doc = np.asarray(doc, dtype=np.int64)
    gold = np.asarray(gold)
    samples = np.asarray(samples, dtype=np.int64)
    actual = select_offsets(scores, correct, doc, gold, samples, floors)
    expected = {"f1": [], "floor": []}
    for row, floor in zip(samples, floors, strict=True):
        # Physically repeat each sampled document as in a full bootstrap sweep.
        ids = np.concatenate([np.flatnonzero(doc == d) for d in row]) if row.size else []
        points = operating_points(scores[ids], correct[ids], gold[row].sum(), floor)
        expected["f1"].append(points["delta_dev_f1"]["delta"])
        match = points["delta_dev_pmatch"]
        expected["floor"].append(match["delta"] if match else np.nan)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key].dtype == np.float64
        np.testing.assert_array_equal(actual[key], expected[key])
        np.testing.assert_array_equal(np.signbit(actual[key]), np.signbit(expected[key]))
    return actual


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("width", [1, 7, 29])
def test_matches_complete_sweep_with_sample_specific_floors(replace, width):
    rng = np.random.default_rng(1200 + width)
    n = 37
    doc = rng.integers(0, n - 1, size=973)
    correct = rng.random(len(doc)) < .21
    gold = np.bincount(doc[correct], minlength=n) + rng.integers(0, 6, size=n)
    scores = rng.normal(size=len(doc)).astype(np.float32)
    scores[::2] = rng.choice([-2., -1., 0., .5, 1.], size=len(scores[::2]))
    samples = np.array([rng.choice(n, width, replace=replace) for _ in range(50)])
    floors = np.r_[0., 1., rng.random(len(samples) - 2)]
    _check(scores, correct, doc, gold, samples, floors)


def test_full_ties_at_zero_and_exact_precision_floor():
    floor = 1 / 3
    result = _check([0., 0., 0., -1.], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0],
                    [[0, 1], [1, 0], [0, 0]], [floor, np.nextafter(floor, np.inf), 1.])
    tiny = np.nextafter(np.float64(0), -np.inf)
    np.testing.assert_array_equal(result["f1"], [tiny, tiny, tiny])
    np.testing.assert_array_equal(result["floor"], [tiny, np.nan, tiny])


def test_cached_document_counts_on_repeated_draws():
    rng = np.random.default_rng(938)
    doc = rng.integers(0, 6, size=300)
    correct = rng.random(len(doc)) < .2
    gold = np.bincount(doc[correct], minlength=6) + 1
    scores = rng.choice([-2., -1., 0., .5, 1.], size=len(doc))
    samples = rng.integers(0, len(gold), size=(40, 12))
    _check(scores, correct, doc, gold, samples, np.linspace(0., 1., len(samples)))


def test_f1_tie_prefers_precision_then_natural_offset():
    # F1 = 2/3 at counts 1 and 4. Only count 4 has full recall.
    result = _check([4., 3., 2., 1.], [1, 0, 0, 1], [0] * 4, [2], [[0]], [.5])
    assert result["f1"][0] == np.nextafter(4., -np.inf)
    assert result["floor"][0] == 0.
    # With no additional hits, higher precision wins the recall tie too.
    result = _check([4., 3.], [1, 0], [0, 0], [1], [[0]], [.5])
    assert result["floor"][0] == np.nextafter(4., -np.inf)


@pytest.mark.parametrize("value", [1., -1., 0., np.finfo(np.float32).max])
def test_adjacent_fp32_margins_use_fp64_strict_offsets(value):
    high = np.float32(value)
    low = np.nextafter(high, np.float32(-np.inf))
    result = _check([high, low], [1, 0], [0, 0], [1], [[0]], [1.])
    for offsets in result.values():
        assert offsets[0] == np.nextafter(np.float64(high), -np.inf)
        assert float(low) < offsets[0] < float(high)


def test_no_true_positives_and_empty_documents():
    result = _check([1., 0., -2., -3.], [0] * 4, [0, 1, 2, 2], [1, 0, 3, 0],
                    [[0, 1], [1, 2], [2, 2], [3, 3], [0, 0]], [0., 0., 0., 0., .01])
    np.testing.assert_array_equal(result["f1"], np.zeros(5))
    np.testing.assert_array_equal(result["floor"], [
        0., np.nextafter(0., -np.inf), np.nextafter(-2., -np.inf), np.nan, np.nan,
    ])
    _check([], [], [], [0, 1], [[1], [0]], [0., .5])
    _check([1.], [1], [0], [1], [[], []], [0., .5])
    _check([1.], [1], [0], [1], np.empty((0, 1)), [])


def test_negative_zero_sign_in_empty_prediction_tie():
    _check([-0., 0., -1., -0.], [0] * 4, [0, 1, 0, 2], [0, 1, 2],
           [[2, 0], [0, 1], [1, 0], [2, 2]], [0., 0., .5, 0.])


def test_unselected_document_cannot_supply_an_offset():
    result = _check([4., 1., .5], [1, 1, 0], [0, 1, 0], [1, 1],
                    [[0, 0], [0, 1]], [1., 1.])
    np.testing.assert_array_equal(result["floor"], np.nextafter([4., 1.], -np.inf))


def test_reject_unknown_documents_and_misaligned_floors():
    with pytest.raises(ValueError, match="Document index"):
        select_offsets([1.], [1], [0], [1], [[-1]], [0.])
    with pytest.raises(ValueError, match="one floor per row"):
        select_offsets([1.], [1], [0], [1], [[0], [0]], [0.])
