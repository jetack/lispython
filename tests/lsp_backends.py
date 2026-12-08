"""The real Python backends the LSP tests run on (conftest.real_backends).

A test whose defect does not depend on the backend runs on every installed
one; ``on(name, ...)`` narrows it: to basedpyright for a behaviour only it
has (its definition walk-up, incomplete lists, keyword items, its label
shapes, a file-link script's own search list). ``once`` marks a
test that never asks a real one (an off backend, a stubbed answer): it runs
on the backend the server picks by default (conftest skips it on the
others).
"""

import pytest

# Every key of lispy.lsp.backend.BACKENDS, in DEFAULT_BACKENDS order (a test
# pins it); not imported, so collecting the tests never loads the LSP.
REAL_BACKENDS = ("ty", "basedpyright", "pyrefly")

# The real backends that give a search environment its own search list
# (ty's nested ty.toml in a workspace folder, pyright's
# executionEnvironments, pyrefly's nested pyrefly.toml): a test of a script
# directory's own list runs on these.
SEARCH_ENVIRONMENT_BACKENDS = ("ty", "basedpyright", "pyrefly")

# The marker of a test that runs once, on the default backend.
ONCE_MARKER = "lsp_backend_once"


def on(*names):
    """Run the test on these real backends only (each skipped when not
    installed)."""
    return pytest.mark.parametrize("real_backends", names, indirect=True)


basedpyright_only = on("basedpyright")

# A stubbed-answer test of the completion answer cache (server.lpy,
# CompletionCache): it needs a backend whose answers are kept, so never ty,
# whose answers never are (backend.COMPLETIONS_PER_WORD).
kept_answers = on("basedpyright")


def once(test):
    """Run the test on the default backend only (the first installed of
    DEFAULT_BACKENDS)."""
    return getattr(pytest.mark, ONCE_MARKER)(on(*REAL_BACKENDS)(test))
