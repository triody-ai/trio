"""Recipes: one model on one card, every knob said, read from its own file and no other (trio_engine/recipe.py).

That one model's knobs move no other model is the scheduler's to keep (core/src/sched/isolation_tests.rs);
these keep the other half: a recipe is whole, reads nothing but itself, and is served as it was written.
"""

from __future__ import annotations

import dataclasses

import pytest

from trio_engine import catalog, recipe
from trio_engine.recipe import START, START_STEPPER, Knobs, Recipe, dump, find, load, turned


def made(tmp_path, **over) -> Recipe:
    """A recipe of two steppers whose knobs differ, as a tune would write it, read back from its file."""
    steppers = {
        "moshi": {**START_STEPPER, "guard_ms": 6.5, "quantile": 0.95},
        "mimi_enc": {**START_STEPPER, "release": "window", "window_ms": 12.0, "samples": 64},
    }
    r = Recipe("personaplex", "h200", 160, steppers, {"by": "trio tune", "on": "2026-12-03", "held": 160})
    r = dataclasses.replace(r, **over)
    path = tmp_path / r.model / f"{r.card}.toml"
    path.parent.mkdir(parents=True)
    path.write_text(dump(r))
    return load(path)


def test_a_recipe_is_read_back_as_it_was_written(tmp_path):
    r = made(tmp_path)
    assert (r.model, r.card, r.sessions, r.tuned["held"]) == ("personaplex", "h200", 160, 160)
    assert r.knobs("moshi") == Knobs(
        **{**START_STEPPER, "guard_ms": 6.5, "quantile": 0.95}, sessions=160, scale=1.0, admit_late=False
    )
    assert r.knobs("mimi_enc").release == "window" and r.knobs("mimi_enc").window_ms == 12.0
    assert dump(load(r.path)) == r.path.read_text()
    assert "measured" in r.path.read_text(), "the measured guard is said as such, not as a number"


def test_each_stepper_is_run_by_its_own_knobs_and_none_by_anothers(tmp_path):
    r = made(tmp_path)
    assert r.knobs("moshi") != r.knobs("mimi_enc")
    with pytest.raises(KeyError, match="no knobs for stepper mimi_dec"):
        r.knobs("mimi_dec")  # a stepper the recipe does not name has none: not another's, not a default


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda t: t.replace("quantile = 0.95\n", ""), "missing \\['quantile'\\]"),
        (lambda t: t.replace("quantile = 0.95", "quantile = 0.95\nscale = 1.5"), "unknown \\['scale'\\]"),
        (lambda t: t.replace("quantile = 0.95", "quantile = 1.5"), "quantile"),
        (lambda t: t.replace('guard_ms = "measured"', "guard_ms = -1"), "guard_ms"),
        (lambda t: t.replace("sessions = 160", "sessions = 0"), "sessions"),
        (lambda t: t.replace('release = "window"', 'release = "soon"'), "release"),
    ],
)
def test_a_recipe_that_does_not_say_every_knob_or_says_one_wrong_is_refused(tmp_path, change, why):
    path = made(tmp_path).path
    path.write_text(change(path.read_text()))
    with pytest.raises(ValueError, match=why):
        load(path)


def test_a_model_is_served_by_its_cards_recipe_and_by_no_other(tmp_path, monkeypatch):
    r = made(tmp_path)
    monkeypatch.setattr(recipe, "COOKBOOK", tmp_path)
    assert find("personaplex", "h200", 64) == r
    # Another card, another model: the recipe is not theirs.  Each starts where a tune starts, and says so.
    for model, card in [("personaplex", "h100-80gb-hbm3"), ("minicpm-o", "h200")]:
        started = find(model, card, 64)
        assert (started.tuned, started.sessions, started.path) == ({}, 64, None)
        assert started.knobs("moshi") == Knobs(**START_STEPPER, sessions=64, scale=1.0, admit_late=False)
        assert "not tuned" in str(started) and f"trio tune {model}" in str(started)


def test_every_recipe_in_the_cookbook_is_whole_and_is_where_it_says_it_is():
    for path in sorted(recipe.COOKBOOK.glob("*/*.toml")):
        r = load(path)  # every knob of every stepper said, each one the scheduler would run by
        assert (r.model, r.card) == (path.parent.name, path.stem), path
        assert r.model in catalog.BY, f"{path}: no row {r.model}"
        assert r.tuned, f"{path}: a recipe in the cookbook says how it was made"


def test_turning_a_knob_to_measure_says_it_as_the_policy_endpoint_did():
    k = START.knobs("any")
    assert turned(k, window_ms=40.0) == dataclasses.replace(k, release="window", window_ms=40.0)
    assert turned(turned(k, window_ms=40.0), release="hold").window_ms is None
    assert turned(dataclasses.replace(k, guard_ms=8.0), guard_ms=-1).guard_ms is None
