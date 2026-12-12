"""Phase 4 Unit Tests — Section 6 Markov Models & Viewpoint Prediction in backend.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import backend as bk

EXPECTED_STATES = ["Front", "Back", "Left", "Right", "Top", "Bottom"]


def test_viewpoint_state_space_definition() -> None:
    assert bk.VIEWPOINT_STATES == EXPECTED_STATES
    assert len(bk.VIEWPOINT_STATES) == 6


def test_generate_synthetic_viewpoint_sequences_metadata_and_determinism() -> None:
    s1 = bk.generate_synthetic_viewpoint_sequences(num_sequences=20, seq_length=30, seed=42)
    s2 = bk.generate_synthetic_viewpoint_sequences(num_sequences=20, seq_length=30, seed=42)
    s3 = bk.generate_synthetic_viewpoint_sequences(num_sequences=20, seq_length=30, seed=99)

    assert s1["is_synthetic"] is True
    assert "not real-world" in s1["disclaimer"].lower()
    assert s1["states"] == EXPECTED_STATES
    assert len(s1["sequences"]) == 20
    assert all(len(seq) == 30 for seq in s1["sequences"])
    assert s1["total_transitions"] == 20 * 29

    # Every emitted viewpoint belongs to the 6 canonical states
    all_seen = {vp for seq in s1["sequences"] for vp in seq}
    assert all_seen.issubset(set(EXPECTED_STATES))

    # Deterministic given the same seed; varies across seeds
    assert s1["sequences"] == s2["sequences"]
    assert s1["sequences"] != s3["sequences"]


def test_compute_transition_counts_and_normalized_matrix() -> None:
    synth = bk.generate_synthetic_viewpoint_sequences(num_sequences=20, seq_length=30, seed=42)
    counts = bk.compute_transition_counts(synth)

    assert counts.shape == (6, 6)
    assert counts.dtype == np.int64
    assert int(counts.sum()) == 20 * 29

    matrix = bk.compute_transition_matrix(counts, states=EXPECTED_STATES)
    assert matrix.shape == (6, 6)
    assert np.all(matrix >= 0.0) and np.all(matrix <= 1.0)
    np.testing.assert_allclose(matrix.sum(axis=1), np.ones(6), atol=1e-12)

    # Passing raw sequences directly produces identical transition matrix
    matrix_from_seq = bk.compute_transition_matrix(synth, states=EXPECTED_STATES)
    np.testing.assert_allclose(matrix_from_seq, matrix, atol=1e-12)


def test_transition_counts_exact_manual_verification() -> None:
    toy_states = ["Front", "Right", "Top"]
    toy_seqs = [
        ["Front", "Right", "Top", "Front"],
        ["Front", "Right", "Right"],
    ]
    counts = bk.compute_transition_counts(toy_seqs, states=toy_states)
    expected_counts = np.array(
        [
            [0, 2, 0],  # Front -> Right (2)
            [0, 1, 1],  # Right -> Right (1), Right -> Top (1)
            [1, 0, 0],  # Top -> Front (1)
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(counts, expected_counts)

    P = bk.compute_transition_matrix(counts, states=toy_states)
    expected_P = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.5, 0.5],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(P, expected_P, atol=1e-12)


def test_validate_transition_matrix_rejects_invalid_matrices() -> None:
    states3 = ["A", "B", "C"]

    # Grand total is 3.0, but individual rows are 1.2 and 0.8 (would have slipped past sec7.ipynb bug!)
    bad_rows_same_total = [
        [0.6, 0.4, 0.2],  # sum = 1.2
        [0.3, 0.3, 0.2],  # sum = 0.8
        [0.2, 0.7, 0.1],  # sum = 1.0
    ]
    with pytest.raises(ValueError, match="row must sum to 1.0"):
        bk.validate_transition_matrix(bad_rows_same_total, states=states3)

    # Negative probability even if row sums to 1.0
    neg_matrix = [
        [-0.2, 0.7, 0.5],
        [0.2, 0.5, 0.3],
        [0.1, 0.8, 0.1],
    ]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        bk.validate_transition_matrix(neg_matrix, states=states3)

    # NaN entry
    nan_matrix = [[np.nan, 0.5, 0.5], [0.2, 0.5, 0.3], [0.1, 0.8, 0.1]]
    with pytest.raises(ValueError, match="NaN"):
        bk.validate_transition_matrix(nan_matrix, states=states3)

    # Non-square matrix
    with pytest.raises(ValueError, match="square"):
        bk.validate_transition_matrix([[0.5, 0.5]], states=states3)

    # Zero-outgoing-transition row without smoothing fails; succeeds with Laplace smoothing
    zero_row_counts = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="zero outgoing transitions"):
        bk.compute_transition_matrix(zero_row_counts, states=states3, laplace_smoothing=0.0)
    smoothed = bk.compute_transition_matrix(zero_row_counts, states=states3, laplace_smoothing=1.0)
    np.testing.assert_allclose(smoothed.sum(axis=1), np.ones(3), atol=1e-12)


def test_predict_next_viewpoint_sorted_distribution_and_explanation() -> None:
    model = bk.build_viewpoint_markov_model(num_sequences=25, seq_length=30, seed=42)
    P = model["transition_matrix"]

    for state in EXPECTED_STATES:
        pred = bk.predict_next_viewpoint(state, P, states=EXPECTED_STATES)
        assert pred["current_state"] == state
        assert pred["most_probable_next"] in EXPECTED_STATES
        assert len(pred["distribution"]) == 6
        assert isinstance(pred["explanation"], str) and len(pred["explanation"]) > 15

        # Sorted descending & sums to 1.0
        probs = [item["probability"] for item in pred["distribution"]]
        assert probs == sorted(probs, reverse=True)
        assert np.isclose(sum(probs), 1.0, atol=1e-6)
        assert pred["most_probable_next"] == pred["distribution"][0]["viewpoint"]
        assert np.isclose(pred["top_probability"], probs[0], atol=1e-12)

    with pytest.raises(ValueError, match="Unknown current_state"):
        bk.predict_next_viewpoint("Diagonal", P, states=EXPECTED_STATES)


def test_forecast_viewpoint_sequence_deterministic_and_exact_probability() -> None:
    model = bk.build_viewpoint_markov_model(num_sequences=20, seq_length=30, seed=42)
    P = model["transition_matrix"]

    f1 = bk.forecast_viewpoint_sequence("Front", steps=6, transition_matrix=P, states=EXPECTED_STATES, seed=123)
    f2 = bk.forecast_viewpoint_sequence("Front", steps=6, transition_matrix=P, states=EXPECTED_STATES, seed=123)
    f3 = bk.forecast_viewpoint_sequence("Front", steps=6, transition_matrix=P, states=EXPECTED_STATES, seed=999)

    assert f1["start_state"] == "Front"
    assert len(f1["sequence"]) == 7
    assert len(f1["transitions"]) == 6
    assert f1["end_state"] == f1["sequence"][-1]

    # Exact reproducibility with seed
    assert f1["sequence"] == f2["sequence"]
    assert np.isclose(f1["sequence_probability"], f2["sequence_probability"], atol=1e-15)
    assert f1["sequence"] != f3["sequence"]

    # Verify joint probability equals exact product of transition matrix entries (fixes sec7.ipynb bug)
    expected_prob = 1.0
    for tr in f1["transitions"]:
        i = EXPECTED_STATES.index(tr["from"])
        j = EXPECTED_STATES.index(tr["to"])
        assert np.isclose(tr["probability"], P[i, j], atol=1e-15)
        expected_prob *= float(P[i, j])
    assert np.isclose(f1["sequence_probability"], expected_prob, atol=1e-15)
    assert np.isclose(np.exp(f1["log_probability"]), expected_prob, atol=1e-12)

    # Zero-step edge case
    f0 = bk.forecast_viewpoint_sequence("Top", steps=0, transition_matrix=P, states=EXPECTED_STATES, seed=1)
    assert f0["sequence"] == ["Top"]
    assert f0["sequence_probability"] == 1.0


def test_transition_matrix_heatmap_dataframe() -> None:
    model = bk.build_viewpoint_markov_model(num_sequences=20, seq_length=30, seed=42)
    df = model["heatmap_df"]

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (6, 6)
    assert list(df.index) == EXPECTED_STATES
    assert list(df.columns) == EXPECTED_STATES
    assert df.index.name == "From Viewpoint"
    assert df.columns.name == "To Viewpoint"
    np.testing.assert_allclose(df.to_numpy().sum(axis=1), np.ones(6), atol=1e-3)
