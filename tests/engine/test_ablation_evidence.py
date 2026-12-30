"""A new bundle or source digest is insufficient for a binary ablation."""

import pytest

from ironmule.ablation_evidence import Pipeline, inspect
from ironmule.program_aliases import Program


def kernel(name, body, upstream=b"original", abi=b"j8"):
    return Pipeline(
        name, (Program("writer", upstream, b"layout"), Program("reader", body, abi))
    )


def test_separate_producer_does_not_disguise_an_eliminated_reader():
    result = inspect(
        kernel("a", b"old"),
        (
            (kernel("copy", b"old"), kernel("pair", b"bylane")),
            (kernel("note", b"old", b"hint"), kernel("apply", b"tagged", b"hint")),
        ),
        stage="reader",
    )
    assert result["whole"]["copy"] == "a" and result["whole"]["note"] == "note"
    assert result["stages"]["reader"]["note"] == "a"
    assert result["issues"] == {
        "copy": ["probe_same_as_original"],
        "note": ["probe_same_as_original"],
    }
    assert result["unique_levels"] == [1, 2]
    assert not result["complete_binary_contrast"]


def test_new_reader_with_a_simultaneous_writer_change_cannot_isolate_it():
    result = inspect(
        kernel("base", b"old"),
        ((kernel("p", b"probe"), kernel("g", b"both", b"other")),),
        stage="reader",
    )
    assert result["issues"] == {"p": ["other_stage_changed"]}
    assert not result["pairs"][0]["isolated_binary_contrast"]


def test_equal_binary_programs_in_different_cells_do_not_form_a_full_matrix():
    result = inspect(
        kernel("a", b"old"),
        (
            (kernel("ap", b"probe"), kernel("ag", b"shared")),
            (kernel("bp", b"shared"), kernel("bg", b"new")),
        ),
        stage="reader",
    )
    assert result["unique_levels"] == [2, 2]
    assert result["unique_programs"] == 4
    assert not result["complete_binary_contrast"]


def test_even_an_isolated_binary_contrast_requires_actual_execution():
    result = inspect(
        kernel("base", b"old"),
        ((kernel("p", b"probe"), kernel("g", b"pair")),),
        stage="reader",
    )
    assert result["complete_binary_contrast"]
    assert not result["verified_execution"] and not result["promote"]
    assert result["measured_speedup"] is None
    with pytest.raises(ValueError):
        inspect(
            kernel("base", b"old"),
            ((kernel("p", b"probe"), kernel("g", b"pair", abi=b"j16")),),
            stage="reader",
        )
    with pytest.raises(ValueError):
        inspect(
            kernel("base", b"old"),
            ((kernel("g", b"probe"), kernel("g", b"pair")),),
            stage="reader",
        )
