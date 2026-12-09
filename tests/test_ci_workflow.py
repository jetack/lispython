"""The CI test job is noxfile.py's PYTHONS and EXTRAS on the locked set, so a new
interpreter or extra cannot be tested locally and missed (or the reverse) in CI."""

import ast
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github/workflows/release.yml"

# An unpacked sdist (hatch writes PKG-INFO there; the repo has none) ships
# tests/ and noxfile.py but not .github/; in a checkout a missing workflow fails.
if (ROOT / "PKG-INFO").is_file():
    pytest.skip("an unpacked sdist has no CI config", allow_module_level=True)


def _nox_constant(name):
    tree = ast.parse((ROOT / "noxfile.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise AssertionError(f"noxfile.py has no {name}")


def _nox_pythons():
    return _nox_constant("PYTHONS")


def _test_command():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    runs = [s["run"] for s in workflow["jobs"]["test"]["steps"] if "run" in s]
    (command,) = [r.split() for r in runs if "pytest" in r]
    return command


def test_workflow_matrix_is_the_noxfile_matrix():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]["python"]
    assert matrix == _nox_pythons()


def test_workflow_extras_are_the_noxfile_extras():
    command = _test_command()
    extras = [command[i + 1] for i, arg in enumerate(command) if arg == "--extra"]
    assert sorted(extras) == sorted(_nox_constant("EXTRAS"))


def test_nox_tests_session_syncs_the_lock_with_extras():
    # `tests` is the locked set; `tests_latest` is the only unlocked session.
    tree = ast.parse((ROOT / "noxfile.py").read_text())
    (session,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tests"
    ]
    strings = {n.value for n in ast.walk(session) if isinstance(n, ast.Constant)}
    names = {n.id for n in ast.walk(session) if isinstance(n, ast.Name)}
    assert {"sync", "--frozen"} <= strings
    assert "EXTRAS" in names
    # The sync receives the flags built from EXTRAS, not a hand-written list.
    spread = {
        n.value.id
        for n in ast.walk(session)
        if isinstance(n, ast.Starred) and isinstance(n.value, ast.Name)
    }
    built = {
        t.id
        for n in ast.walk(session)
        if isinstance(n, ast.Assign)
        and "EXTRAS" in {m.id for m in ast.walk(n.value) if isinstance(m, ast.Name)}
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert spread & built


def test_workflow_runs_the_locked_set():
    # nox's `tests` session syncs --frozen; CI must test the same set.
    assert "--frozen" in _test_command()
