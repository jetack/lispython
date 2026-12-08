"""Compile-time errors raised by the lispython compiler.

``LispyCompileError`` is a ``SyntaxError`` so that every consumer that already
understands Python syntax errors (tracebacks, IDEs, the LSP's
``extract-error-position``) reads ``.lineno``/``.offset`` off it unchanged.
``format_compile_error`` is the one place the CLIs, REPL and nREPL turn it
into text.
"""

import contextlib
import contextvars
import sys
import threading
import warnings
from types import SimpleNamespace

# The file compile_errors is compiling, for compile_warning: warnings are
# issued where they are found, so unlike errors they cannot get it afterwards.
_COMPILING_FILENAME = contextvars.ContextVar("lispy_compiling_filename", default=None)

# The macro call's position_info while its macro function runs (macro.py
# _expand_1), None outside one and again inside a compile_errors it enters.
# Text a macro parses there is not the module's source, and nodes carry no
# file identity, so the strict parse() gives its nodes and its error no
# position: a position in that text would name an unrelated line of the
# module being compiled, and positionless they are placed at the macro call.
# A warning there is issued at the call's line (compile_warning).  A nested
# compile (a required .lpy) is its own source and keeps its positions, hence
# the reset in compile_errors.
MACRO_CALL_POSITION = contextvars.ContextVar("lispy_macro_call_position", default=None)

# Held by every warnings.catch_warnings lispython enters (filtered_warnings).
# catch_warnings swaps the process-wide filter list and puts back, on exit,
# the one it found on entry, so two threads inside it at once (the LSP
# compiles views and shadows in worker threads while its event loop compiles
# diagnostics) restore out of order and can leave one's filter in force for
# good.  Never hold it across user code (a macro, a require): every
# compile on any thread would wait for that code, however long it runs.  The
# one site, literal.py's literal_eval, holds it for microseconds.  An RLock:
# an nREPL interrupt (an async KeyboardInterrupt) can land right after the
# acquire and leave it held, and only an RLock's owner can then release it
# (tools.lpy, _nrepl-release-window-locks).
_WARNINGS_LOCK = threading.RLock()


@contextlib.contextmanager
def filtered_warnings(action, record=False):
    """``warnings.catch_warnings(record=record)`` with ``simplefilter(action)``,
    under the one lock every such swap of the filters takes; yields the
    recorded list (None without ``record``). The one home of catch_warnings
    in lispython; the body must not run user code (_WARNINGS_LOCK)."""
    with _WARNINGS_LOCK, warnings.catch_warnings(record=record) as caught:
        warnings.simplefilter(action)
        yield caught


class LispyCompileError(SyntaxError):
    """A lispython form the compiler refuses, positioned at its s-expression.

    Offsets follow ``SyntaxError``: ``offset``/``end_offset`` are 1-based
    columns (``col_offset + 1``).  ``filename`` and ``text`` are unknown where
    the error is raised and are filled in by whoever holds the source, through
    ``attach_source``.
    """

    def __init__(self, msg, sexp=None, *, filename=None, text=None):
        # A refusal at a failed macro call's stand-in (only the LSP's
        # recovering compile makes one) is that call's own failure: every
        # refusal is built here with the node at fault, so this is the one
        # place that knows it, and the LSP reports the call's error instead
        # (python_view _failure-at), as lpy, which expands before it
        # compiles, does.
        from lispy.core.nodes import FailedMacroCall

        self.failed_call = sexp if isinstance(sexp, FailedMacroCall) else None
        pos = sexp.position_info if sexp is not None else {}
        lineno = pos.get("lineno") or None
        col = pos.get("col_offset")
        end_lineno = pos.get("end_lineno") or None
        end_col = pos.get("end_col_offset")
        super().__init__(
            msg,
            (
                filename,
                lineno,
                None if lineno is None or col is None else col + 1,
                text,
                end_lineno,
                None if end_lineno is None or end_col is None else end_col + 1,
            ),
        )

    @classmethod
    def from_syntax_error(cls, err):
        """The same error, from CPython compiling a lispython-built AST.

        Its positions already come from the lispython source, since the AST
        carries them; only the type changes, so every entry point reports it
        the same way.
        """
        new = cls(err.msg)
        for attr in ("filename", "lineno", "offset", "text", "end_lineno"):
            setattr(new, attr, getattr(err, attr))
        new.end_offset = err.end_offset
        if new.text is not None:
            # CPython reads the line with its newline; ours never carry one.
            new.text = new.text.rstrip("\r\n")
        return new


def attach_source(err, filename=None, source=None):
    """Fill ``err.filename`` and ``err.text`` where still unset; return ``err``.

    Only missing values are filled, so the innermost holder of the source
    (e.g. the import of a nested .lpy module) wins over outer ones.
    """
    if err.filename is None and filename is not None:
        err.filename = filename
    # The source line only belongs to an error in this same file (a module
    # imported while expanding macros may raise its own).
    if (
        err.text is None
        and source is not None
        and err.lineno
        and err.filename == filename
    ):
        lines = source.splitlines()
        if 0 < err.lineno <= len(lines):
            err.text = lines[err.lineno - 1]
    return err


@contextlib.contextmanager
def compile_errors(filename, source):
    """Report what goes wrong compiling ``source`` as a LispyCompileError.

    The one place every entry point (import hooks, lpy -c, REPL, nREPL, l2py)
    turns compile failures into lispython errors: a LispyCompileError gets
    ``filename`` and its source line, and a SyntaxError CPython raises while
    compiling the AST lispython built (e.g. a lazy import inside a def) is
    converted, keeping its positions, which come from the lispython source.
    Wrap parsing and compiling only, never running the code: a SyntaxError
    the program raises at run time is not a lispython compile error.
    A compile_warning issued meanwhile names ``filename``.
    """
    token = _COMPILING_FILENAME.set(filename)
    macro_token = MACRO_CALL_POSITION.set(None)
    try:
        yield
    except LispyCompileError as err:
        raise attach_source(err, filename, source)
    except SyntaxError as err:
        converted = LispyCompileError.from_syntax_error(err)
        raise attach_source(converted, filename, source) from err
    finally:
        MACRO_CALL_POSITION.reset(macro_token)
        _COMPILING_FILENAME.reset(token)


def compile_warning(msg, category, position_info):
    """Warn ``msg`` at a lispython source position, as CPython's compiler warns
    (``_PyErr_EmitSyntaxWarning``).

    The warning goes through warnings.warn_explicit at ``position_info``'s
    line, or the macro call's line while a macro function runs
    (MACRO_CALL_POSITION), naming the file compile_errors is compiling
    (``<unknown>`` outside one), or line 0 for a position with no line, so
    filters select it as any other warning. Where a filter turns it into an
    exception of ``category``, that exception becomes a LispyCompileError
    with the same message at the whole position (none while a macro function
    runs), as CPython replaces it with a SyntaxError, so every entry point
    reports it as a compile error; any other exception a filter or hook
    raises passes through.
    """
    filename = _COMPILING_FILENAME.get() or "<unknown>"
    lineno = position_info.get("lineno")
    call_position = MACRO_CALL_POSITION.get()
    if call_position is not None:
        # Text a macro parses or compiles is not the module's source, so its
        # warning takes the call's line, never one of that text, and its
        # error no position, which the expander then places at the call.
        lineno = call_position.get("lineno")
        position_info = {}
    try:
        warnings.warn_explicit(msg, category, filename, lineno or 0)
    except category:
        # ``from None`` hides the warning from the traceback, as CPython
        # clears it before raising the SyntaxError.
        raise LispyCompileError(
            msg, SimpleNamespace(position_info=position_info)
        ) from None


def format_compile_error(err):
    """``path:line:col: error: msg``, then the source line and a caret."""
    path = err.filename or "<unknown>"
    head = f"{path}:{err.lineno or 0}:{err.offset or 0}: error: {err.msg}"
    if not err.text:
        return head
    text = err.text.rstrip("\r\n")
    caret = " " * max((err.offset or 1) - 1, 0) + "^"
    return f"{head}\n{text}\n{caret}"


def _positioned(at):
    """``at`` as something ``LispyCompileError`` positions an error at: a
    lispython node as it is, a Python AST node through its own
    lineno/col_offset/end_lineno/end_col_offset."""
    if hasattr(at, "position_info"):
        return at
    return SimpleNamespace(
        position_info={
            key: getattr(at, key, None)
            for key in ("lineno", "col_offset", "end_lineno", "end_col_offset")
        }
    )


def nesting_error(at, *, recursion_limit, what="compile"):
    """The one error for a form nested deeper than Python can ``what``
    (compile, or translate for l2py, ``core/unparse.py``).

    ``at`` is a lispython node, or a Python AST node (positioned by its own
    lineno/col_offset/end_lineno/end_col_offset). ``recursion_limit`` says
    whether the limit hit is Python's recursion limit, which the message then
    names; it is not for compile() on 3.12+, whose limit is CPython's own (a C
    limit or the C stack), so naming the recursion limit there would suggest
    raising it helps.
    """
    msg = f"form nested too deeply to {what}"
    if recursion_limit:
        msg += f" (Python's recursion limit is {sys.getrecursionlimit()})"
    return LispyCompileError(msg, _positioned(at))
