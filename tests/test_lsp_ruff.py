"""Ruff's lint findings on .lpy buffers (lispy/lsp/ruff_lint.lpy and their
publish in server.lpy), with the real ruff of the dev extra."""

import asyncio
import fnmatch
import importlib
import re
from types import SimpleNamespace

import pytest
from lsprotocol import types as lsp

import lispy  # noqa: F401  (registers the .lpy importer)
from lispy.core.compiler import features
from tests import test_lsp_diagnostics
from tests.test_lsp_backend import run_bounded
from tests.test_lsp_diagnostics import (
    Editor,
    backend_diagnostics,
    fresh_server_state,
    until,
)

backend = importlib.import_module("lispy.lsp.backend")
pv = importlib.import_module("lispy.lsp.python_view")
ruff_lint = importlib.import_module("lispy.lsp.ruff_lint")
server = importlib.import_module("lispy.lsp.server")

pytestmark = pytest.mark.skipif(
    ruff_lint.ruff_argv() is None, reason="ruff is not installed (the dev extra)"
)


def marks(src, path):
    """Each finding of ruff_lint.lint on src, linted as path, as (code,
    1-based line, the .lpy text it marks)."""
    view = pv.compile_view(src)
    assert view is not None
    lines = src.split("\n")
    found = []
    for finding in ruff_lint.lint(view, src, str(path)):
        (line, start), (end_line, end) = finding.span
        assert line == end_line
        found.append((finding.code, line, lines[line - 1][start:end]))
    return sorted(found)


def test_each_rule_marks_the_lpy_token(tmp_path):
    # Defects: a finding lands on the generated columns (a hyphenated or
    # aliased name, a default after a non-ASCII name shifts them), on the
    # whole form, or is dropped; an aliased import's finding (on `np`)
    # maps nowhere.
    src = (
        "(import os)\n"
        "(import numpy as np)\n"
        "(from collections [deque as my-dq])\n"
        "(def f [αβγ :x (list) :y []]\n"
        "  (return αβγ))\n"
        "(def f [b]\n"
        "  (return b))\n"
    )
    assert marks(src, tmp_path / "m.lpy") == [
        ("B006", 4, "(list)"),
        ("B006", 4, "[]"),
        ("F401", 1, "os"),
        ("F401", 2, "np"),
        ("F401", 3, "my-dq"),
        ("F811", 6, "f"),
    ]


def spans(src, path):
    """(code, .lpy span) of each finding of ruff_lint.lint on src."""
    view = pv.compile_view(src)
    return sorted((f.code, f.span) for f in ruff_lint.lint(view, src, str(path)))


def test_an_alias_spelled_as_its_name_marks_the_right_token(tmp_path):
    # Defects: with the alias spanning `name as asname`, F401 on the bound
    # xml lands on the xml of xml.etree (beside the backends' hint on the
    # alias: shown twice), and a diagnostic on the imported name
    # (an unresolved module) lands on the alias.
    src = "(import xml.etree as xml)\n"
    assert spans(src, tmp_path / "m.lpy") == [("F401", ((1, 21), (1, 24)))]
    src = "(import nonexistent as nonexistent)\n"
    view = pv.compile_view(src)
    start = view.text.index("nonexistent")
    name = pv.lpy_diagnostic_range(
        view, src, (1, start), (1, start + len("nonexistent")), False
    )
    assert name == ((1, 8), (1, 19))


def test_a_macro_made_alias_keeps_the_names_span(tmp_path):
    # Defect: an alias a macro wrote took the call's span, so the import's
    # span ran on to the call's closing paren, and a diagnostic on the
    # imported module (unresolved) underlined `json)`.
    src = "(defmacro imp [m] (return `(import ~m as alias)))\n(imp json)\n"
    view = pv.compile_view(src)
    line = view.text.count("\n", 0, view.text.index("import json")) + 1
    start = view.text.split("\n")[line - 1].index("json")
    end = start + len("json as alias")
    assert pv.lpy_diagnostic_range(view, src, (line, start), (line, end), False) == (
        (2, 5),
        (2, 9),
    )


@pytest.mark.skipif(
    not features.import_has_is_lazy(), reason="lazy import needs Python 3.15"
)
def test_a_lazy_import_keeps_the_buffers_findings(tmp_path):
    # Defect: a ruff that cannot parse `lazy import` reports only a syntax
    # error, so the whole buffer loses its findings.
    src = "(lazy-import os)\n(import sys)\n"
    assert marks(src, tmp_path / "m.lpy") == [("F401", 1, "os"), ("F401", 2, "sys")]


def test_a_redefinition_names_the_lpy_line(tmp_path):
    # Defect: F811's message names the first definition's line in the
    # generated view (the unparser's blank lines move it), not the buffer's.
    src = "(import os)\n(def f [] (return os))\n\n\n(def f [] (return 1))\n"
    view = pv.compile_view(src)
    [finding] = ruff_lint.lint(view, src, str(tmp_path / "m.lpy"))
    assert re.findall(r"line \d+", finding.message) == ["line 2"]


def test_a_redefinition_names_no_line_it_cannot_tell(tmp_path):
    # Defect: the first match of the name on ruff's generated line is taken
    # for the binding, so `from f import f` names the module's .lpy line,
    # not the imported name's.
    src = "(from f\n  [f])\n(def f [] (return 1))\n"
    view = pv.compile_view(src)
    found = ruff_lint.lint(view, src, str(tmp_path / "m.lpy"))
    [finding] = [f for f in found if f.code == "F811"]
    assert finding.message.startswith("Redefinition of unused `f`")
    assert "line" not in finding.message


def test_a_finding_in_macro_output_is_dropped(tmp_path):
    # Defect: a finding on code a macro generated lands on the macro call
    # (the containment fallback), marking code the user wrote and cannot
    # change.
    src = (
        "(defmacro imp [] (return '(import json)))\n"
        "(defmacro mkf [] (return '(def g [:x []] (return x))))\n"
        "(imp)\n"
        "(mkf)\n"
    )
    view = pv.compile_view(src)
    raw = {f["code"] for f in ruff_lint.ruff_findings(view.text, None)}
    assert {"F401", "B006"} <= raw  # ruff does report them on the view
    assert marks(src, tmp_path / "m.lpy") == []


def test_noqa_comments_suppress_findings(tmp_path):
    # Defects: a ; noqa (bare, or naming the rule) is ignored, so a finding
    # cannot be silenced; a noqa naming another rule silences this one; a
    # file's ; ruff: noqa is ignored.
    path = tmp_path / "m.lpy"
    src = (
        "(import os) ; noqa\n"
        "(import sys) ;; noqa: F401\n"
        "(import json) ; noqa: B006\n"
        "(def f [:x []] (return x)) ; noqa: F401, B006\n"
    )
    assert marks(src, path) == [("F401", 3, "json")]
    assert marks("; ruff: noqa\n" + src, path) == []
    assert marks("(import re)\n; ruff: noqa: F401\n" + src, path) == []
    assert marks("; ruff: noqa: B006\n(import re)\n", path) == [("F401", 2, "re")]


def test_a_noqa_with_no_rule_list_after_its_colon_suppresses_nothing(tmp_path):
    # Defect: `; noqa:` or `; ruff: noqa: invalid` reads as a bare noqa and
    # hides every finding, where ruff keeps them all.
    path = tmp_path / "m.lpy"
    src = "(import os) ; noqa:\n(import sys) ; noqa: invalid\n"
    assert marks(src, path) == [("F401", 1, "os"), ("F401", 2, "sys")]
    assert marks("; ruff: noqa: invalid\n(import re)\n", path) == [("F401", 2, "re")]


def test_the_projects_per_file_ignores_apply(tmp_path):
    # Defect: ruff lints the view as no file (or a .py name), so the
    # project's per-file-ignores for its .lpy files never apply.
    (tmp_path / "pyproject.toml").write_text(
        '[tool.ruff.lint.per-file-ignores]\n"*.lpy" = ["F401"]\n'
    )
    src = "(import os)\n(def f [:x []] (return x))\n"
    assert marks(src, tmp_path / "m.lpy") == [("B006", 2, "[]")]


# ---------------------------------------------------------------------------
# The server's publish
# ---------------------------------------------------------------------------


def served(tmp_path, monkeypatch, options):
    """(editor, project): the server over a project of its own, with the
    backend off and initializationOptions options."""
    project = tmp_path / "project"
    project.mkdir(parents=True)
    folder = SimpleNamespace(uri=project.as_uri())
    backends = backend.Backends(lambda: [folder], cache_home=str(tmp_path / "cache"))
    backends.configure({"backend": "off", **options})
    monkeypatch.setattr(server, "backends", backends)
    fresh_server_state(monkeypatch)
    return Editor((project / "main.lpy").as_uri()), project


def ruff_of(diagnostics):
    return [d for d in diagnostics if d.source == "ruff"]


def ruff_published(tmp_path, monkeypatch, options, source="(import os)\n"):
    """Ruff's diagnostics published for source (an unused import), with the
    backend off and initializationOptions options."""
    editor, _ = served(tmp_path, monkeypatch, options)

    async def scenario():
        editor.open(source)
        await until(lambda: editor.published)

    run_bounded(scenario())
    return ruff_of(editor.published[-1])


@pytest.mark.parametrize(
    "source",
    [
        "(import os)\n(print (os.getcwd) (return))\n(def g [:x []] (return x))\n",
        "(def f [] 1)\n(print (f) (return))\n(def f [] 2)\n"
        "(def g [:x []] (return x))\n",
    ],
    ids=["unused", "redefined"],
)
def test_a_failed_form_reports_no_use_findings(tmp_path, monkeypatch, source):
    # Defect: a form that fails to compile is left out of the view, so a
    # name used only there reads as unused (F401) or redefined while unused
    # (F811). B006 does not depend on uses and stays.
    found = ruff_published(tmp_path, monkeypatch, {}, source)
    assert [d.code for d in found] == ["B006"]


def unused_imports(tmp_path, monkeypatch, source):
    """The names ruff's published F401 findings on source mark."""
    lines = source.split("\n")
    found = ruff_published(tmp_path, monkeypatch, {}, source)
    return sorted(
        lines[d.range.start.line][d.range.start.character : d.range.end.character]
        for d in found
        if d.code == "F401"
    )


@pytest.mark.parametrize(
    "source, unused",
    [
        # A failure that holds no name (an auto-paired `()`).
        ("(import os)\n()\n", ["os"]),
        ("(import os)\n(def f []\n  ()\n  (return 1))\n", ["os"]),
        # An import used only in a failed statement (a keyword argument with
        # no value) and one used nowhere.
        ("(import os)\n(import sys)\n(print os.sep :k)\n", ["sys"]),
        # The failed statement spells the import's name another way.
        ("(import my_mod)\n(import sys)\n(print my-mod.x :k)\n", ["sys"]),
    ],
    ids=["empty-form", "empty-form-in-def", "used-in-failure", "hyphen-spelling"],
)
def test_a_failure_hides_only_the_use_findings_it_may_use(
    tmp_path, monkeypatch, source, unused
):
    # Defects: any failure anywhere hides every F401/F811 in the file, so a
    # `()` being typed hides an unused import; or the import a failed
    # statement uses reads as unused; or `my-mod` there is not taken for the
    # `my_mod` it binds.
    assert unused_imports(tmp_path, monkeypatch, source) == unused


def test_a_failed_macro_call_hides_every_use_finding(tmp_path, monkeypatch):
    # Defect: a macro call whose expansion failed holds no `os`, so the
    # unused-import finding stays, though the expansion may well use it.
    source = '(defmacro sep [] (raise (ValueError "no")))\n(import os)\n(print (sep))\n'
    assert unused_imports(tmp_path, monkeypatch, source) == []


def test_a_form_a_parse_error_broke_hides_every_use_finding(tmp_path, monkeypatch):
    # Defect: the blanked text of a broken form holds no `os`, so the
    # unused-import finding stays, though the form uses it.
    source = "(import os)\n(def f []\n  (print (os.getcwd)\n(= y 1)\n"
    assert unused_imports(tmp_path, monkeypatch, source) == []


def test_a_ruff_config_edit_republishes_the_open_documents(tmp_path, monkeypatch):
    # Defects: the ruff config files are not watched (or only for create
    # and delete), so an edit of one leaves every open document's findings
    # stale until the document itself changes.
    able = test_lsp_diagnostics.Registering(True)
    server.on_initialized(able, None)
    [registration] = able.requests[0].registrations
    for name in ["pyproject.toml", "ruff.toml", ".ruff.toml"]:
        assert any(
            fnmatch.fnmatch("proj/" + name, w.glob_pattern)
            and w.kind & lsp.WatchKind.Change
            for w in registration.register_options.watchers
        )
    editor, project = served(tmp_path, monkeypatch, {})

    async def scenario():
        editor.open("(import os)\n")
        await until(lambda: editor.published and ruff_of(editor.published[-1]))
        count = len(editor.published)
        config = project / "pyproject.toml"
        config.write_text('[tool.ruff.lint.per-file-ignores]\n"*.lpy" = ["F401"]\n')
        test_lsp_diagnostics.files_changed(editor, config, lsp.FileChangeType.Changed)
        await until(lambda: len(editor.published) > count)

    run_bounded(scenario())
    assert ruff_of(editor.published[-1]) == []


def test_findings_are_published_with_the_backend_off(tmp_path, monkeypatch):
    # Defects: ruff's findings never reach the editor, or only with a
    # backend; they lack the rule's code, its page or the unused tag.
    [found] = ruff_published(tmp_path, monkeypatch, {})
    assert found.code == "F401"
    assert found.code_description.href.startswith("https://docs.astral.sh/ruff/")
    assert found.tags == [server.lsp.DiagnosticTag.Unnecessary]
    assert (found.range.start.line, found.range.start.character) == (0, 8)


def test_the_option_and_a_missing_ruff_turn_it_off(tmp_path, monkeypatch):
    # Defects: ruffDiagnostics false is ignored; a server with no ruff
    # installed fails the publish instead of publishing the rest.
    assert ruff_published(tmp_path / "a", monkeypatch, {"ruffDiagnostics": False}) == []
    monkeypatch.setattr(ruff_lint, "ruff_argv", lambda: None)
    assert ruff_published(tmp_path / "b", monkeypatch, {}) == []


def test_a_finding_a_real_backend_reports_shows_once(
    run_on_loop, real_backends, backend_project, monkeypatch
):
    # Defect: an unused import shows twice, ruff's F401 beside basedpyright's
    # or pyrefly's unused-import hint on the same name; under ty, which has
    # no such hint, ruff's is the one shown.
    name = real_backends.name
    monkeypatch.setattr(
        real_backends, "on_diagnostics", server.backend_diagnostics_arrived
    )
    monkeypatch.setattr(server, "backends", real_backends)
    fresh_server_state(monkeypatch)
    editor = Editor((backend_project / "ruff_once.lpy").as_uri())

    async def scenario():
        try:
            editor.open("(import os)\n(print undefined-name)\n")
            await until(
                lambda: (
                    editor.published and backend_diagnostics(editor.published[-1], name)
                ),
                timeout=30,
            )
            # The unused-import hint comes in the same publish; give a
            # straggler a moment.
            await asyncio.sleep(0.5)
            return editor.published[-1]
        finally:
            server.did_close(editor, SimpleNamespace(text_document=editor.document))

    diagnostics = run_on_loop(scenario())
    on_os = [
        (d.source, d.code)
        for d in diagnostics
        if (d.range.start.line, d.range.start.character, d.range.end.character)
        == (0, 8, 10)
    ]
    assert len(on_os) == 1, on_os
    if name == "ty":
        assert on_os == [("ruff", "F401")]
