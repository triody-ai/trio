"""Recipes: how one model is served on one card.

The scheduler is mechanism.  Every number it decides a model's batches and calls by that is neither the
model's (its manifest) nor a unit is a knob, and knobs live here, as data: one recipe per model and card,
`cookbook/<model>/<card>.toml`, made by load-testing that model on that card (`cesium tune`, to come) and served by
as it is (`cesium serve`).  A recipe is whole: it names every knob of every stepper, and reads no other
file.  So making or changing one recipe moves no other model and no other card, and the scheduler reads a
stepper's knobs for that stepper alone (core/src/sched/isolation_tests.rs).

A model with no recipe for the card it is on is served by `START`, the knobs a tune starts from, and says so:
what it holds then is not what was measured to hold.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import tomllib

#: Where the recipes are: one directory a model, one file a card.
COOKBOOK = Path(__file__).parent / "cookbook"


@dataclass(frozen=True)
class Knobs:
    """How a deployment runs one stepper, by the names the scheduler reads them by (`sched::Knobs`).  Every
    one is said: there is no default to fall back on."""

    release: str  # when a batch that could go goes: "hold", "greedy", "fifo" or "window"
    window_ms: float | None  # under "window": how long after its first step
    guard_ms: float | None  # what a held batch leaves itself over its prediction; None: what is measured
    sessions: int | None  # calls through the stepper open at once; None: as many as memory and time allow
    samples: int  # batches the jitter and the wait to start are read from
    least: int  # samples there are before either is read
    quantile: float  # which of them is read
    forget: float  # the cost model's forgetting factor
    clamp: float  # a batch over this many times its prediction is told as that
    settle: float  # how far a program's bound comes down toward a shorter run
    scale: float  # what predictions are multiplied by: 1 to serve, else to measure
    admit_late: bool  # let in calls the round is foreseen late with: never to serve, only to measure


def turned(knobs: Knobs, **change) -> Knobs:
    """`knobs`, changed by `change`, as a measurement says it: a window given is the window release, a release
    given that is not a window drops the window, and a negative guard is the measured one."""
    if change.get("window_ms") is not None:
        change.setdefault("release", "window")
    elif change.get("release", "window") != "window":
        change["window_ms"] = None
    if (change.get("guard_ms") or 0) < 0:
        change["guard_ms"] = None
    return dataclasses.replace(knobs, **change)


#: What a recipe says of each stepper: the knobs but the call count, which is the model's (`Recipe.sessions`),
#: and the two that are only to measure.
STEPPER = tuple(f.name for f in dataclasses.fields(Knobs) if f.name not in ("sessions", "scale", "admit_late"))


@dataclass(frozen=True)
class Recipe:
    model: str  # the catalog's row
    card: str  # `card()` of the card it was made on; "" where none was
    #: Calls open at once: the door holds no more, and the steppers set slots aside for that many.  What a tune
    #: measured the model to hold on the card; None where a row's steppers keep no slots and nothing was measured.
    sessions: int | None
    #: Each stepper's knobs, by its name (`STEPPER`).
    steppers: Mapping[str, Mapping[str, object]]
    #: How the recipe was made: when, by what, under which SLO, what it held.  Empty for one never measured.
    tuned: Mapping[str, object] = field(default_factory=dict)
    path: Path | None = None  # the file it was read from

    def knobs(self, stepper: str) -> Knobs:
        """What `stepper` is run by."""
        try:
            said = self.steppers[stepper]
        except KeyError:
            raise KeyError(f"{self.where()} has no knobs for stepper {stepper}") from None
        return Knobs(**said, sessions=self.sessions, scale=1.0, admit_late=False)

    def where(self) -> str:
        return str(self.path) if self.path else f"the starting recipe of {self.model}"

    def __str__(self) -> str:
        if not self.tuned:
            return f"{self.where()}: not tuned on this card ({self.card or 'none'}); cesium tune {self.model}"
        held = f", {self.tuned['held']} calls" if "held" in self.tuned else ""
        return f"{self.where()} ({self.tuned.get('by', 'tuned')} {self.tuned.get('on', '')}{held})"


#: The knobs every stepper starts from: what a tune searches from, and what a model with no recipe for its card
#: is served by.  The numbers the scheduler held as its own before they were knobs.
START_STEPPER: Mapping[str, object] = {
    "release": "hold",
    "window_ms": None,
    "guard_ms": None,
    "samples": 256,
    "least": 16,
    "quantile": 0.99,
    "forget": 0.995,
    "clamp": 2.0,
    "settle": 0.1,
}


def start(model: str, sessions: int | None, card: str = "") -> Recipe:
    """The recipe `model` starts from on `card`: every stepper `START_STEPPER`, `sessions` calls."""
    return Recipe(model, card, sessions, defaultdict(lambda: START_STEPPER))


#: A recipe for what is not a model of the catalog's: an engine of a test, a program of its own.
START = start("", None)


def card(device: str = "cuda") -> str:
    """The card `device` is, as recipes are named: its name, lowercase, without the maker ("h200",
    "h100-80gb-hbm3").  Two cards of one name are one card here; two of a name that differs are not."""
    import torch

    d = torch.device(device.split(",")[0])
    if d.type != "cuda":
        return d.type
    name = torch.cuda.get_device_name(d).lower().removeprefix("nvidia").strip()
    return "-".join(name.split())


def find(model: str, card: str, sessions: int | None) -> Recipe:
    """`model`'s recipe for `card`, read from the cookbook; or, where it has none, where it starts from
    (`start`), with `sessions` calls."""
    path = COOKBOOK / model / f"{card}.toml"
    return load(path) if path.exists() else start(model, sessions, card)


def load(path: Path | str) -> Recipe:
    """A recipe from its file.  Every knob of every stepper is said, or it is refused, with why."""
    path = Path(path)
    with open(path, "rb") as f:
        said = tomllib.load(f)
    bad = f"recipe {path}:"
    for key in ("model", "card", "sessions", "steppers"):
        if key not in said:
            raise ValueError(f"{bad} no {key}")
    sessions = said["sessions"]
    if not (sessions == "any" or isinstance(sessions, int) and sessions > 0):
        raise ValueError(f'{bad} sessions is a number of calls, or "any"')
    steppers = {}
    for name, knobs in said["steppers"].items():
        missing, unknown = set(STEPPER) - set(knobs) - {"window_ms"}, set(knobs) - set(STEPPER)
        if missing or unknown:
            raise ValueError(f"{bad} stepper {name}: missing {sorted(missing)}, unknown {sorted(unknown)}")
        guard = knobs["guard_ms"]
        if not (guard == "measured" or isinstance(guard, (int, float)) and guard >= 0):
            raise ValueError(f'{bad} stepper {name}: guard_ms is milliseconds, or "measured"')
        steppers[name] = {
            **knobs,
            "guard_ms": None if guard == "measured" else float(guard),
            "window_ms": knobs.get("window_ms"),
        }
    recipe = Recipe(
        said["model"],
        said["card"],
        None if sessions == "any" else sessions,
        steppers,
        said.get("tuned", {}),
        path,
    )
    for name in steppers:
        check(recipe.knobs(name), f"{bad} stepper {name}")
    return recipe


def check(knobs: Knobs, where: str) -> None:
    """Refuse, with why, knobs the scheduler would: it says the same of them when they are registered."""
    from ._core import check_knobs

    try:
        check_knobs(knobs)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None


def dump(recipe: Recipe) -> str:
    """A recipe as its file says it: `load(dump(r))` is `r`."""

    def value(v: object) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        return repr(v)

    lines = [
        f"# How {recipe.model} is served on {recipe.card}: cesium serve reads this, cesium tune writes it.",
        f"model = {value(recipe.model)}",
        f"card = {value(recipe.card)}",
        f"sessions = {value('any' if recipe.sessions is None else recipe.sessions)}",
    ]
    if recipe.tuned:
        lines += ["", "[tuned]"] + [f"{k} = {value(v)}" for k, v in recipe.tuned.items()]
    for name, knobs in recipe.steppers.items():
        lines += ["", f'[steppers."{name}"]']
        for k in STEPPER:
            v = knobs.get(k)
            if k == "window_ms" and v is None:
                continue
            lines.append(f"{k} = {value('measured' if k == 'guard_ms' and v is None else v)}")
    return "\n".join(lines) + "\n"
