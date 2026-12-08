import ast
import enum
from collections.abc import Callable

from lispy.core.compiler import stmt_list_compile
from lispy.core.compiler.literal import (
    ACTIVE_MACROS,
    constant_compile,
    string_node_value,
)
from lispy.core.compiler.utils import COMPILE_RECOVERY, compile_nesting_errors
from lispy.core.errors import MACRO_CALL_POSITION, LispyCompileError
from lispy.core.macro_table import MacroTable, find_entry, find_macro
from lispy.core.meta_functions import defmacro_transform, require_transform
from lispy.core.nodes import *
from lispy.core.nodes import atom_text, macro_expansion_nodes, wrapper_form_keys
from lispy.core.utils import trampoline

__macro_namespace: dict[str, Callable[[Node], ast.AST]] = {}

# The filename of a require's compiled code: the LSP (lsp/macro_modules.lpy)
# tells an import a require asked for by it.
REQUIRE_FILENAME = "macro-requiring"


def _unwrap_literal(node):
    if isinstance(node, Constant):
        try:
            return constant_compile(node).value
        except LispyCompileError:
            return node
    elif isinstance(node, String):
        try:
            return string_node_value(node)
        except LispyCompileError:
            return node
    return node


def define_macro(sexp, scope, include_meta=True):
    name = sexp[1] if len(sexp) > 1 else None
    if isinstance(name, GluedHead):
        raise name.misuse_error()
    if type(name) is not Symbol:
        raise LispyCompileError(
            f"(defmacro ...) expects a name, got {name}",
            sexp if name is None else name,
        )
    if "." in name.value:
        # Dotted registry keys belong to (require mod), which qualifies a
        # module's macros as mod.name; defmacro defines a local one.
        raise LispyCompileError(
            f"(defmacro ...) expects an undotted name, got {name}", name
        )
    transformed = defmacro_transform(sexp)
    # Expand outside compile_nesting_errors: a RecursionError there is a
    # macro's own, not nesting.
    # Binding checks stay on: a parameter or local named like an active macro
    # is a binding the body's (name ...) would expand past, and lpy and the
    # importer refuse it when they compile this same form as the module's
    # code (include_meta). The generated ___defmacro_ names never clash,
    # and the compiler's own import of the macro tools around the body is
    # never checked (import_aliases).
    try:
        body = macroexpand_then_compile([transformed], scope, include_meta=include_meta)
    except LispyCompileError as err:
        if err.lineno is not None:
            raise
        # A refusal of the generated def (an empty body, a parameter, an
        # annotation) has no position of its own. The generated nodes stay
        # positionless, because the LSP position map must see them as no
        # user code; only the error is placed at the defmacro.
        msg = err.msg
        if msg.startswith("(def ...) needs a body"):
            # The generated def's wording; the user wrote a defmacro.
            msg = "(defmacro ...) needs a body"
        raise LispyCompileError(msg, sexp) from None
    with compile_nesting_errors(body):
        code = compile(ast.Interactive(body=body), "macro-defining", "single")
    eval(code, scope)
    return transformed if include_meta else None


def require_macro(sexp, scope, include_meta=True):
    transformed = require_transform(sexp)
    module = sexp.list[1]
    if atom_text(module).startswith(".") and not scope.get("__package__"):
        # importlib.import_module would raise a bare TypeError here, before
        # importing anything; Python's own wording for the same refusal.
        raise LispyCompileError(
            f"(require ...) cannot import {atom_text(module)}: attempted "
            "relative import with no known parent package",
            module,
        )
    try:
        body = macroexpand_then_compile(
            [transformed], scope, include_meta=include_meta, check_bindings=False
        )
        with compile_nesting_errors(body):
            code = compile(ast.Interactive(body=body), REQUIRE_FILENAME, "single")
        # A key it registers is the require's from then on, even over a
        # seeded built-in (MacroTable.seeded), so a later TOP start keeps it.
        eval(code, scope)
    except (ModuleNotFoundError, ImportError):
        import sys

        module_name = str(sexp.list[1])
        print(
            f"l2py: warning: could not load macros from '{module_name}' "
            "(module not found)",
            file=sys.stderr,
        )
    return transformed if include_meta else None


def macroexpand(sexp, scope, include_meta=True):
    expanded = True
    while expanded:
        sexp, expanded = macroexpand_1_and_check(sexp, scope, include_meta=include_meta)
    return sexp


def macroexpand_1(sexp, scope):
    return macroexpand_1_and_check(sexp, scope)[0]


def _expanded_call(sexp, macro, operands):
    """The expansion of sexp, a call of macro with operands, as nodes."""
    # Text the macro parses is not this module's source: parse() gives its
    # nodes and errors no position, and its warnings take the call's line
    # (MACRO_CALL_POSITION). A positionless call is one a macro function
    # expands from text it parsed, so its warnings keep the outer call's
    # line, never line 0.
    outer_call = MACRO_CALL_POSITION.get()
    in_macro = MACRO_CALL_POSITION.set(
        outer_call if outer_call is not None and not sexp.lineno else sexp.position_info
    )
    try:
        expansion = macro(*[_unwrap_literal(o) for o in operands])
    except LispyCompileError as error:
        # A macro cannot see its own call form (literal operands arrive
        # unwrapped), so an error it raises with no position is placed at
        # the call.
        if error.lineno is not None:
            raise
        raise LispyCompileError(error.msg, sexp) from None
    finally:
        MACRO_CALL_POSITION.reset(in_macro)
    # Python data anywhere in the expansion becomes nodes, and template-built
    # nodes take the call's position, so tracebacks and compile errors point
    # at the macro call, not line 0. The expansion is expanded by the next
    # pass, not this one.
    return macro_expansion_nodes(expansion, sexp)


def _expand_1(sexp, scope, in_quasi, include_meta, expanded):
    """One node's step of macroexpand_1_and_check, as a generator.

    It asks for a child form's expansion with ``new = yield expand(child, in_quasi)``
    and returns the node's replacement; ``expanded[0]`` is set once a macro
    call is expanded. macroexpand_1_and_check runs these steps on the shared
    trampoline (core/utils.py), so the order is a recursive pre-order walk's,
    left to right, but nesting depth costs no Python frames.
    """

    def expand(child, child_in_quasi):
        return _expand_1(child, scope, child_in_quasi, include_meta, expanded)

    if isinstance(sexp, QuasiQuote):
        sexp.value = yield expand(sexp.value, True)
    elif isinstance(sexp, Quote):
        pass
    elif isinstance(sexp, Unquote):
        sexp.value = yield expand(sexp.value, False)
    elif isinstance(sexp, Wrapper):
        for key in wrapper_form_keys(sexp):
            setattr(sexp, key, (yield expand(getattr(sexp, key), in_quasi)))
    elif isinstance(sexp, GluedHead):
        sexp.params = yield expand(sexp.params, in_quasi)
    elif isinstance(sexp, Expression) and len(sexp) > 0:
        [op, *operands] = sexp.list
        name = atom_text(op)
        # A meta form, like a macro call, is one only at a ( head: a [...] or
        # {...} with that head is a plain collection, and never in the
        # compiler's own forms (Expression.compiler_form).
        is_call = isinstance(sexp, Paren) and not in_quasi and not sexp.compiler_form
        if name == "defmacro" and is_call:
            sexp = define_macro(sexp, scope, include_meta=include_meta)
        elif name == "require" and is_call:
            sexp = require_macro(sexp, scope, include_meta=include_meta)
        elif (
            # A lookup never creates the table: a scope without one has no
            # macros, and one created here would pass for seeded.
            is_call
            and (macro := find_macro(scope.get("__macro_namespace"), name)) is not None
        ):
            # Under a compile recovery (the LSP's), a call whose expansion
            # raises stands as a FailedMacroCall carrying the error, so only
            # the call leaves the view. The macro itself runs with no
            # recovery, so an expansion it runs (macroexpand) never returns
            # a stand-in to it. A meta form above fails its whole form, as it
            # changes the macro table.
            recovering = COMPILE_RECOVERY.get() is not None
            token = COMPILE_RECOVERY.set(None)
            try:
                sexp = _expanded_call(sexp, macro, operands)
                expanded[0] = True
            except Exception as error:
                if not recovering:
                    raise
                sexp = FailedMacroCall(sexp, error)
            finally:
                COMPILE_RECOVERY.reset(token)
        else:
            expanded_list = []
            for x in sexp.list:
                expanded_list.append((yield expand(x, in_quasi)))
            sexp.list = [x for x in expanded_list if x is not None]
    return sexp


def macroexpand_1_and_check(sexp, scope, in_quasi=False, include_meta=True):
    """One expansion pass over ``sexp``: ``(new sexp, whether any macro call
    was expanded)``. Iterative (see _expand_1), so a form nested past the
    recursion limit expands like any other."""
    expanded = [False]
    new = trampoline(_expand_1(sexp, scope, in_quasi, include_meta, expanded))
    return new, expanded[0]


def sexp_list_expand(sexp_list, scope, include_meta=True):
    return filter(
        lambda x: x is not None,
        map(lambda x: macroexpand(x, scope, include_meta=include_meta), sexp_list),
    )


def active_macro_kind(scope):
    """The check_binding lookup (compiler/literal.py) over scope's macros as
    they stand when a binding compiles: for a binding's spelling, None or
    ``(kind, key)`` of the macro that is one name with it, kind "built-in"
    (its macro is the prelude's own) or "macro". A dotted key
    (lispy.macros.inc, from (require mod)) is never a bare name."""

    def kind(spelling):
        # A binding hides a macro when a call meant for the binding could be
        # spelled as the macro: the two are one name (name_key, the table's
        # identity, shared with the LSP). A hyphenated name's Python name is
        # a second spelling of it (my-x and my_x); any other key (->, ok?)
        # mangles to a name nobody calls it by (_to_, ok_p), so only its own
        # spelling clashes.
        if "." in spelling:
            return None
        namespace = scope.get("__macro_namespace")
        found = find_entry(namespace, spelling)
        if found is None:
            return None
        key, macro = found
        prelude = namespace.prelude if isinstance(namespace, MacroTable) else None
        if find_macro(prelude, key) is macro:
            return ("built-in", key)
        return ("macro", key)

    return kind


def macroexpand_then_compile(
    sexp_list, scope, include_meta=True, check_bindings=True, recover=None
):
    """Expand and compile each form in turn. With check_bindings, binding a
    name that is a macro in scope at that point is a compile error
    (check_binding); require turns it off for the import it generates and
    runs at compile time. recover is the compile's COMPILE_RECOVERY
    (compiler/utils.py), set here on every compile, so a compile a
    recovering one runs (a require's import through compile_unit, a
    defmacro body) never recovers."""
    token = ACTIVE_MACROS.set(active_macro_kind(scope) if check_bindings else None)
    recovery = COMPILE_RECOVERY.set(recover)
    try:
        return stmt_list_compile(
            sexp_list_expand(sexp_list, scope, include_meta=include_meta)
        )
    finally:
        COMPILE_RECOVERY.reset(recovery)
        ACTIVE_MACROS.reset(token)


# The built-in macros every compilation unit starts with (Clojure's
# clojure.core refer): copied into the unit's compile-time scope only, so
# they emit no code and a module's runtime __macro_namespace holds only its
# own defmacros and explicit requires. The table itself is MacroTable
# (core/macro_table.py), re-exported here.


PRELUDE_MODULE = "lispy.macros"


def _prelude_source_p(scope):
    """Whether scope compiles lispy.macros itself (or a submodule), the
    prelude's source: importing it there would be circular."""
    for value in (scope.get("__name__"), scope.get("__package__")):
        if isinstance(value, str) and (
            value == PRELUDE_MODULE or value.startswith(PRELUDE_MODULE + ".")
        ):
            return True
    return False


def seed_prelude(scope):
    """Record the prelude in scope's macro table (a MacroTable) and add its
    macros to it, once: a scope already seeded is left as it is, and a name
    the table already defines keeps its own macro. compile_unit seeds every
    scope it compiles in; how a unit start then reshapes the table is
    UnitStart's."""
    namespace = scope.get("__macro_namespace")
    if isinstance(namespace, MacroTable) and namespace.prelude is not None:
        return
    if _prelude_source_p(scope):
        prelude = MacroTable()
    else:
        import lispy.macros

        prelude = MacroTable(getattr(lispy.macros, "__macro_namespace"))
    # Built off to the side and swapped in whole (MacroTable.reset): a reader
    # holding no lock (nREPL completion) never sees the table half seeded.
    if isinstance(namespace, MacroTable):
        new = namespace.copy()
    else:
        # A plain dict cannot carry the record, so it is copied: a macro that
        # running code registers in the old dict during this swap is lost,
        # which only a user rebinding the table of a live scope can reach.
        new = MacroTable(namespace or ())
    _seed(new, prelude)
    new.prelude = prelude
    if isinstance(namespace, MacroTable):
        namespace.reset(new)
    else:
        scope["__macro_namespace"] = new


def _seed(table, prelude):
    """Add every prelude macro whose name table lacks, marking it seeded
    (after setting it, since a registration un-seeds the entry it replaces)."""
    for name, macro in prelude.items():
        if name not in table:
            table[name] = macro
            table.seeded.add(name)


class UnitStart(enum.Enum):
    """How a unit's forms relate to the macro table of the scope they compile
    in (compile_unit).

    MODULE: the unit is a whole module or file (lpy, the importer, l2py, the
    LSP, an nREPL load-file). Its table starts as the prelude alone, even in
    a persistent scope an earlier unit defined macros in or opted out of, so
    a reload compiles as a fresh module does; a first form (after one
    docstring) ``(require lispy.macros <selection>)`` keeps only that
    selection.

    TOP: the unit is a region at the top of a file whose scope persists (an
    nREPL eval sent at line 1). Only the entries a unit start seeded from
    the prelude (MacroTable.seeded) are derived again, from the region's first
    form: each still holding its prelude macro is dropped, then every
    prelude macro whose name the table lacks is seeded again, unless that
    form is the opt-out, whose require adds its selection back as it
    compiles. Every other macro stays: the file's defmacros, and any macro
    a require registered, a built-in one included, as re-evaluating a
    Clojure namespace's first form keeps its vars. A region with no form
    beyond a docstring changes nothing.

    CONTINUE: the unit is a later input of a session (a REPL input, an nREPL
    eval elsewhere in a file): macros persist and such a require only adds.
    """

    MODULE = "module"
    TOP = "top"
    CONTINUE = "continue"


def _first_form(forms):
    """The unit's first form after one docstring, or None."""
    forms = list(forms[:2])
    if forms and isinstance(forms[0], String):
        forms = forms[1:]
    return forms[0] if forms else None


def _opt_out_form_p(form):
    """Whether form, a unit's first (_first_form), is
    ``(require lispy.macros ...)``: the unit then gets only that require's
    selection of the built-in macros."""
    return (
        isinstance(form, Paren)
        and len(form) >= 2
        and atom_text(form.list[0]) == "require"
        and atom_text(form.list[1]) == PRELUDE_MODULE
    )


def prelude_opted_out(forms):
    """Whether the unit forms (a list of top-level forms, as parse returns,
    strict or partial) opts out of the prelude: its first form after one
    docstring is ``(require lispy.macros ...)``, so the unit gets only that
    require's selection of the built-in macros, not the prelude. The one
    home of the rule: compilation (_start_unit) and the LSP's built-in
    macro docs both ask it."""
    return _opt_out_form_p(_first_form(forms))


def _start_unit(scope, forms, start):
    """Reshape scope's macro table for a unit starting as start says
    (UnitStart). The new table is built off to the side and swapped in whole
    (MacroTable.reset), so a reader holding no lock (nREPL completion) sees
    the old table or the new one, never one half reset."""
    if start is UnitStart.CONTINUE:
        return
    namespace = scope["__macro_namespace"]
    prelude = namespace.prelude
    first = _first_form(forms)
    if start is UnitStart.MODULE:
        new = MacroTable(prelude=prelude)
    elif first is None:
        return
    else:
        new = namespace.copy()
        for key in list(new.seeded):
            if key in new and new[key] is prelude.get(key):
                del new[key]
        new.seeded = set()
    if not prelude_opted_out(forms):
        _seed(new, prelude)
    namespace.reset(new)


def _begin_unit(scope, forms, start):
    """Prepare scope's macro table for the unit forms (the whole list, which
    the opt-out rule reads): the prelude seeded (seed_prelude), then
    reshaped as start says (UnitStart). The one home of a unit's start,
    shared by compile_unit and compile_unit_forms."""
    seed_prelude(scope)
    _start_unit(scope, forms, start)


def compile_unit(forms, scope, *, start=UnitStart.MODULE, include_meta=True):
    """Compile one unit of source (a module, a REPL input, an editor view or
    region) to a list of Python statements, expanding macros in scope.

    The one entry point of compilation: scope gets the prelude macros first
    (seed_prelude), then start (UnitStart) says how the unit's start
    reshapes its macro table. Only the macro table restarts: a reload keeps
    the Python names an earlier load of the scope defined, stale ones
    included, as a Clojure namespace keeps its vars. The first error ends
    the compile (compile_unit_forms is the LSP's form-by-form variant).
    """
    forms = list(forms)
    _begin_unit(scope, forms, start)
    return macroexpand_then_compile(forms, scope, include_meta=include_meta)


def compile_unit_forms(
    forms, scope, *, start=UnitStart.MODULE, include_meta=True, recover=None
):
    """compile_unit, one top-level form at a time, going on past a form that
    fails: yields ``(form, statements, None)`` or ``(form, None, error)``
    for each of forms in order, error the exception its expansion or
    compile raised. For the LSP alone, which keeps a view of the rest of a
    buffer while one form is being typed; every other entry point stops at
    the first error (compile_unit).

    recover, when given, is each form's COMPILE_RECOVERY
    (compiler/utils.py): a loaded expression refused at any depth, else the
    statement whose compile fails, is handed to it and the form goes on
    compiling, so a refusal costs only its innermost expression or
    statement; only an error it declines fails the form. A macro call whose
    expansion raises stands as a FailedMacroCall (_expand_1), which raises
    that error where it compiles, so it costs only the call's value or
    statement; a defmacro or require that fails still fails its form, since
    it changes the macro table.

    The unit starts exactly as compile_unit's does (_begin_unit, over the
    whole list), and each form compiles in scope as it would in the whole
    list, since a list compiles form by form with no state carried between
    top-level forms (stmt_list_steps); a failed form leaves whatever its
    expansion had done to scope by then (a defmacro or require run before
    the error). The unit starts at the call and the forms compile as the
    returned generator is read, so before the first form and between two
    the caller reads scope (its macro table) as it stands when the next
    form compiles.
    """
    forms = list(forms)
    _begin_unit(scope, forms, start)
    return _forms_compiled(forms, scope, include_meta, recover)


def _forms_compiled(forms, scope, include_meta, recover):
    """compile_unit_forms' generator, over a unit already started."""
    for form in forms:
        try:
            statements = macroexpand_then_compile(
                [form], scope, include_meta=include_meta, recover=recover
            )
        except Exception as error:
            yield form, None, error
        else:
            yield form, statements, None
