"""Read test_sets.yaml and turn it into a list of test cases.

Knows nothing about pytest: load_cases() validates the file and expands every entry,
select_cases() applies command-line filters. Errors are raised as TestSetError with the
entry that caused them, so a bad file fails at collection time, before anything runs.
"""

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

ARCH_TARGETS = ("XS3A", "VX4B")
DEVICE_TARGETS = ("ref", "xsim", "board")
THREAD_COUNTS = (1, 5)
INPUT_MODES = ("random", "min", "max", "zero")
TIERS = ("disabled", "ci", "nightly", "weekly")  # separate sets: a case runs only in its own tier

# Matrix keys, in the order they appear in test IDs.
MATRIX = {
    "arch_target": ARCH_TARGETS,
    "device_target": DEVICE_TARGETS,
    "thread_count": THREAD_COUNTS,
    "input_mode": INPUT_MODES,
}

TOLERANCE_KEYS = ("rtol", "atol")  # optional: None means test_macros.set_err_threshold() decides

SETTING_KEYS = {*MATRIX, "tier"}
ALL_SETTING_KEYS = {*SETTING_KEYS, *TOLERANCE_KEYS}
ENTRY_KEYS = {"test_set", "preset", "models", *ALL_SETTING_KEYS}
TOP_KEYS = {"version", "model_root", "defaults", "presets", "test_sets"}


class TestSetError(ValueError):
    """test_sets.yaml is invalid."""


@dataclass(frozen=True)
class Case:
    test_set: str
    model: Path  # absolute path
    model_name: str  # path relative to model_root, as written in the YAML
    arch_target: str
    device_target: str
    thread_count: int
    input_mode: str
    tier: str
    rtol: float | None = None
    atol: float | None = None

    @property
    def id(self):
        return (
            f"{self.test_set}/{self.model_name}-{self.arch_target}-{self.device_target}"
            f"-tc{self.thread_count}-{self.input_mode}"
        )

    @property
    def matrix_key(self):
        return (self.test_set, self.model_name, self.arch_target, self.device_target,
                self.thread_count, self.input_mode)


def parse_values(value, key, where):
    """Single value, list, or "All" -> list of allowed values."""
    allowed = MATRIX[key]
    if value == "All":
        return list(allowed)
    values = value if isinstance(value, list) else [value]
    bad = [v for v in values if v not in allowed]
    if bad or not values:
        raise TestSetError(f"{where}: {key} must be one of {list(allowed)} or All, got {value!r}")
    return values


def check_keys(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise TestSetError(f"{where}: expected a mapping, got {type(mapping).__name__}")
    unknown = set(mapping) - set(allowed)
    if unknown:
        raise TestSetError(f"{where}: unknown keys {sorted(unknown)}, allowed: {sorted(allowed)}")


def check_tier(tier, where):
    # A bare `off`/`no` in YAML loads as a boolean, so the type is checked too.
    if not isinstance(tier, str) or tier not in TIERS:
        raise TestSetError(f"{where}: tier must be one of {list(TIERS)}, got {tier!r}")


def parse_tolerance(value, key, where):
    """Number >= 0, or None if not set. YAML loads 1e-5 (no dot) as text, so text is converted too."""
    if value is None:
        return None
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not (math.isfinite(number) and number >= 0):
        raise TestSetError(f"{where}: {key} must be a number >= 0, got {value!r}")
    return number


def expand_models(models, model_root, where):
    if not isinstance(models, list) or not models:
        raise TestSetError(f"{where}: models must be a non-empty list")
    found = []
    for name in models:
        path = model_root / name
        if path.is_dir():
            files = sorted(path.rglob("*.tflite"))
            if not files:
                raise TestSetError(f"{where}: folder {name} contains no .tflite files")
            found += [(f, f.relative_to(model_root).as_posix()) for f in files]
        elif path.is_file():
            if path.suffix != ".tflite":
                raise TestSetError(f"{where}: not a .tflite file: {name}")
            found.append((path, name))
        else:
            raise TestSetError(f"{where}: model not found: {name} (looked in {model_root})")
    return found


def load_cases(path):
    """Validate the YAML file and return every test case it defines, including disabled ones."""
    path = Path(path).resolve()
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    check_keys(cfg, TOP_KEYS, path.name)
    model_root = (path.parent / cfg.get("model_root", ".")).resolve()

    defaults = cfg.get("defaults", {})
    check_keys(defaults, ALL_SETTING_KEYS, "defaults")
    presets = cfg.get("presets", {}) or {}
    for name, preset in presets.items():
        check_keys(preset, ALL_SETTING_KEYS, f"preset {name}")

    cases = {}  # matrix_key -> (Case, entry description)
    for n, entry in enumerate(cfg.get("test_sets") or [], 1):
        where = f"test_sets entry {n}"
        check_keys(entry, ENTRY_KEYS, where)
        name = entry.get("test_set")
        if not isinstance(name, str) or not name:
            raise TestSetError(f"{where}: test_set name is required")
        where = f"{where} ({name})"

        preset_name = entry.get("preset")
        if preset_name is not None and preset_name not in presets:
            raise TestSetError(f"{where}: unknown preset {preset_name!r}, defined: {sorted(presets)}")
        settings = {**defaults, **presets.get(preset_name, {}),
                    **{k: v for k, v in entry.items() if k in ALL_SETTING_KEYS}}
        missing = SETTING_KEYS - set(settings)
        if missing:
            raise TestSetError(f"{where}: no value for {sorted(missing)} (not in defaults, preset or entry)")
        check_tier(settings["tier"], where)

        tolerances = {k: parse_tolerance(settings.get(k), k, where) for k in TOLERANCE_KEYS}

        axes = [parse_values(settings[k], k, where) for k in MATRIX]
        for (model, model_name), *values in itertools.product(
                expand_models(entry.get("models"), model_root, where), *axes):
            case = Case(name, model, model_name, *values, tier=settings["tier"], **tolerances)
            previous = cases.get(case.matrix_key)
            if previous and previous[0] != case:
                raise TestSetError(
                    f"{case.id} is defined twice with different settings: "
                    f"{previous[1]} and {where}")
            cases.setdefault(case.matrix_key, (case, where))
    return [case for case, _ in cases.values()]


def parse_filter(text, key):
    """Command-line filter: "All" or comma-separated values -> set of allowed values."""
    if text in (None, "", "All"):
        return None
    values = [v.strip() for v in str(text).split(",") if v.strip()]
    if key == "thread_count":
        try:
            values = [int(v) for v in values]
        except ValueError:
            raise TestSetError(f"--thread-count expects numbers, got {text!r}") from None
    allowed = TIERS if key == "tier" else MATRIX.get(key)
    if allowed:
        bad = [v for v in values if v not in allowed]
        if bad:
            raise TestSetError(f"--{key.replace('_', '-')} {bad} not in {list(allowed)}")
    return set(values)


def select_cases(cases, tier="ci", test_set=None, **filters):
    """Keep the cases whose tier is requested and that match every filter.

    tier: one or more of disabled, ci, nightly, weekly ("ci" or "ci,nightly"). Tiers are separate
          sets: a case runs only when its own tier is requested.
    test_set: test_set names, "All" or "a,b".
    filters: arch_target, device_target, thread_count, input_mode as "All" or "a,b".
    """
    tiers = parse_filter(tier, "tier") or set(TIERS)
    names = parse_filter(test_set, "test_set")
    if names:
        unknown = names - {c.test_set for c in cases}
        if unknown:
            raise TestSetError(f"--test-set {sorted(unknown)} not found in test_sets.yaml")
    wanted = {k: parse_filter(v, k) for k, v in filters.items()}
    selected = []
    for case in cases:
        if names and case.test_set not in names:
            continue
        if case.tier not in tiers:
            continue
        if all(values is None or getattr(case, k) in values for k, values in wanted.items()):
            selected.append(case)
    return selected
