"""The caret reading resumes a stored reading's checkpoint (_caret_reading):
its results must be a full lex's, past lexer errors included."""

import random
from types import SimpleNamespace

import pytest

from lispy.core import parser
from lispy.core.errors import LispyCompileError

# Fragments reaching every lexer state: line breaks of each kind, f/t and
# plain literals (triple, raw, escaped \" in a field), fields, doubled
# braces, conversions, specs, debug =, field continuations, brackets, quote
# marks, comments, commas, numbers. Random edits over them make multi-line
# literals, fields across lines, {x= then a line break then }, and texts
# with several lexer errors before the caret.
FRAGMENTS = [
    "\n",
    "\r\n",
    "\r",
    'f"',
    't"',
    'rf"',
    'f"""',
    '"',
    "'''",
    '\\"',
    '\\"\\"\\"',
    "{",
    "}",
    "{{",
    "}}",
    "!r",
    "!",
    ":",
    "=",
    "x=",
    "\\\n",
    "(",
    ")",
    "[",
    "]",
    "x",
    "ab",
    " ",
    "\t",
    ";c",
    "'",
    "~@",
    ",",
    "1",
    'f\\"',
    '!"',
]
# The fragments that open a literal or a field, which a text built from the
# others alone rarely holds across lines.
OPENERS = ['f"', 'f"""', 't"', "{", '\\"', "x="]
# Whole shapes whose reading hangs on text far past where lexing goes on, or
# changes tokens a checkpoint holds: a debug field across lines (one whose
# "=" drops every checkpoint), a string after a conversion's "!" spanning
# lines (triple-quoted, its close at a line start), escaped strings in a
# field closed by a bare quote well after a field on a later line, and a
# literal in a field closing on a later line right before a comma, which
# reads the state the close leaves on top.
SHAPES = [
    'f"{x=\n   }"',
    'f"{x=\n}"',
    'f"{x!"ab\n{y}cd\n" z}"',
    'f"{x!"""ab\n{y}cd\n""" z}"',
    'f"{\\"a\nb{y}\ncccccccccccc" + 1}"',
    'f"{f\\"a\nb{y}\ncccccccccccc" + 1}"',
    'f"{(f"""{1\n}\n""", x)}"',
]
SEEDS = 4
SAME_TEXT_RATE = 0.5
# The delimiters whose doubling changes their reading.
DOUBLED = "{}\"'"


def normal(value):
    """A token's parts as plain comparable data: an error by its message and
    span, a dict by its items."""
    if isinstance(value, LispyCompileError):
        return (
            "error",
            value.msg,
            value.lineno,
            value.offset,
            value.end_lineno,
            value.end_offset,
        )
    if isinstance(value, dict):
        return tuple(sorted((key, normal(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(normal(item) for item in value)
    return value


def forms_shape(forms):
    if forms is None:
        return None
    return [
        (repr(form), str(form), form.lineno, form.col_offset)
        for form in forms
        if hasattr(form, "lineno")
    ]


def observed(text, offset, openings):
    """Everything a caret reading answers at offset of text."""
    lexer, resumed_at = parser._recovered_lexer(text, offset)
    before, line = text[:offset], text[offset:]
    closers = {"(": ")", "[": "]", "{": "}"}
    forms = []
    for index, [tk, tktype, *_] in enumerate(lexer.tokens):
        if tktype == "opening" and len(forms) < openings:
            closer = closers[tk[-1]]
            forms.append(
                forms_shape(parser.caret_forms(line, 0, before, index, 0, closer))
            )
    return {
        "context": parser.caret_context(text, offset),
        "recovered": parser._recovered_context(text, offset),
        "tokens": normal(lexer.tokens),
        "resumed_at": resumed_at,
        "stop_cut": lexer.stop_cut,
        "stop": (lexer.stop_context, lexer.stop_symbol, lexer.closed_string_end),
        "forms": forms,
    }


@pytest.fixture
def cleared():
    parser._clear_caret_caches()
    yield
    parser._clear_caret_caches()


WEIGHTED = FRAGMENTS + OPENERS + ["\n"] * 4


def compare(text, offset):
    """Assert the reading at offset of text through the store as it is
    equals a reading from scratch, leaving the store as the first left it;
    whether the first resumed a checkpoint."""
    store = parser._CARET_READINGS
    parser._clear_caret_caches()
    parser._CARET_READINGS = store
    incremental = observed(text, offset, 3)
    start = parser._caret_reading(text, offset).start
    store = parser._CARET_READINGS
    parser._clear_caret_caches()
    scratch = observed(text, offset, 3)
    parser._CARET_READINGS = store
    assert incremental == scratch, (text, offset)
    return start > 0


def edit_and_compare(seed, steps):
    """Random edits of a text, each read at a caret (mostly at the edit),
    sometimes again at another caret, sometimes with another document read
    in between; the number of readings that resumed a checkpoint."""
    rng = random.Random(seed)
    text = "".join(rng.choice(WEIGHTED) for _ in range(30))
    other = "".join(rng.choice(WEIGHTED) for _ in range(30))
    resumed = 0
    for _ in range(steps):
        at = rng.randint(0, len(text))
        roll = rng.random()
        delimiters = [i for i, c in enumerate(text) if c in DOUBLED]
        if roll < 0.05:
            piece = rng.choice(SHAPES)
            text = text[:at] + piece + text[at:]
            edit_end = at + len(piece)
        elif roll < 0.15 and delimiters:
            # A delimiter typed twice: {{, "" or """ where one stood, which
            # the lexer told apart by reading past it.
            at = rng.choice(delimiters)
            text = text[: at + 1] + text[at] + text[at + 1 :]
            edit_end = at + 2
        elif roll < 0.55 or not text:
            piece = "".join(rng.choice(WEIGHTED) for _ in range(rng.randint(1, 3)))
            text = text[:at] + piece + text[at:]
            edit_end = at + len(piece)
        elif roll < 0.8:
            text = text[:at] + text[at + rng.randint(1, 4) :]
            edit_end = at
        else:
            piece = rng.choice(WEIGHTED)
            text = text[:at] + piece + text[at + rng.randint(1, 4) :]
            edit_end = at + len(piece)
        if len(text) > 240:
            cut = rng.randint(0, len(text) - 60)
            text = text[:cut] + text[cut + 60 :]
            edit_end = min(edit_end, len(text))
        if rng.random() < 0.7:
            offset = min(edit_end + rng.randint(0, 3), len(text))
        else:
            offset = rng.randint(0, len(text))
        if rng.random() < 0.15:
            # Another document read in between, so the store holds two.
            other = other + rng.choice(WEIGHTED)
            parser._caret_reading(other, rng.randint(0, len(other)))
        resumed += compare(text, offset)
        if rng.random() < SAME_TEXT_RATE:
            # The same text at another caret, early on some line.
            starts = parser._line_starts(text)[:-1]
            compare(text, min(rng.choice(starts) + rng.randint(0, 3), len(text)))
    return resumed


def test_a_resumed_reading_is_a_full_lexs(cleared, time_bound):
    # Defects: a checkpoint resumed for a text it is not valid for (the
    # lexer had read past its reach, the stored reading's tokens changed
    # after it was taken, a checkpoint holding tokens _drop_debug_equals
    # deleted) gives the caret another context, other tokens or other forms
    # than lexing the text from its start. Each step edits the text, then
    # reads it at a caret through the warm store and from scratch. The
    # readings must resume often, or this compares full lexes only.
    steps = 1000
    for seed in range(SEEDS):
        assert edit_and_compare(seed, steps) > steps // 4


@pytest.mark.parametrize("error", ["", '(print f"{x!}")\n'])
def test_a_keystroke_lexes_from_the_caret_line(cleared, error):
    # Defect: every keystroke lexes the whole text before the caret, so a
    # long buffer costs its whole length per keystroke. After a reading of
    # the text before the keystroke, the next reading resumes on the
    # caret's line or the line before it, past a lexer error too.
    lines = [f'(def f{i} [x] (print f"{{x}} {i}"))\n' for i in range(2000)]
    body = error + "".join(lines)
    text = body + "(pri"
    parser.caret_context(text, len(text))
    text += "n"
    reading = parser._caret_reading(text, len(text))
    assert reading.start >= len(body) - len(lines[-1])


def test_a_line_break_split_by_an_edit_is_read_anew(cleared):
    # Defect: the line starts of a resumed reading are taken from its base
    # up to the edit, so a lone CR turned into a CRLF keeps the old start
    # after the CR, one character early, and every position after it moves.
    for text in ["(a)\r(b c)\n(d e)", "(a)\r\n(b c)\n(d e)"]:
        compare(text, len(text))


def copied_size(monkeypatch):
    """A counter of what the parser's deep copies copy: each new object
    once, a list, tuple or dict also by its length."""
    copied = [0]
    deepcopy = parser.copy.deepcopy

    def counted(value, memo=None):
        memo = {} if memo is None else memo
        before = set(memo)
        result = deepcopy(value, memo)
        for key, item in memo.items():
            if key not in before and key != id(memo):
                copied[0] += 1
                if isinstance(item, (list, tuple, dict)):
                    copied[0] += len(item)
        return result

    monkeypatch.setattr(parser, "copy", SimpleNamespace(deepcopy=counted))
    return copied


@pytest.mark.parametrize(
    "shape",
    [
        # Literals nested in fields, one level per line.
        lambda n: ('f"{\n' * n + "x" + '}"' * n, -1),
        # Brackets open in one field, one per line.
        lambda n: ('f"{' + "(\n" * n + "x", 0),
    ],
)
def test_checkpoints_copy_only_what_changed(cleared, monkeypatch, time_bound, shape):
    # Defect: each line's checkpoint copies the whole lexer stack (and a
    # field's whole bracket stack), so text nested n deep across n lines
    # costs time and memory quadratic in n. Twice the depth must copy
    # about twice as much, never four times.
    copied = copied_size(monkeypatch)
    sizes = []
    for n in (200, 400):
        parser._clear_caret_caches()
        copied[0] = 0
        [text, back] = shape(n)
        parser._caret_reading(text, len(text) + back)
        sizes.append(copied[0])
    assert sizes[0] > 0, sizes
    assert sizes[1] < 3 * sizes[0], sizes


def test_a_reading_at_an_earlier_caret_keeps_the_later_one(cleared):
    # Defect: a reading of the same text at an earlier caret (a hover above
    # the line being typed) replaces the reading that got to the later
    # caret, so the next keystroke there lexes again from the earlier one.
    body = "".join(f"(def f{i} [x] (print x))\n" for i in range(500))
    text = body + "(pri"
    parser.caret_context(text, len(text))
    parser.caret_context(text, len(body) // 2)
    text += "n"
    reading = parser._caret_reading(text, len(text))
    assert reading.start >= len(body) - len("(def f499 [x] (print x))\n")


def compare_after(base, base_offset, text, offset):
    """Read base at base_offset from scratch, then text at offset through
    the store; assert it equals a reading from scratch and that it resumed
    a checkpoint, so the case is the store's."""
    parser._clear_caret_caches()
    parser._caret_reading(base, base_offset)
    assert compare(text, offset)


def test_a_state_a_pop_leaves_on_top_is_saved_anew(cleared):
    # Defect: a checkpoint right after a step that closed a literal shares
    # the saved copy of the field the close left on top, taken before the
    # close set that field's previous token, so a resumed reading reads the
    # comma after the literal as a symbol.
    text = 'f"{(f"""{1\n}\n""", x)}"\n(a)'
    compare_after(text, len(text), text + " (b)", len(text) + 4)


def test_a_triple_quote_held_by_the_caret_after_a_bang(cleared):
    # Defect: a string after a conversion's "!" is compared with the stop at
    # its last closing quote, past what a triple-quoted one's scan read, so
    # a checkpoint after the refusal is resumed for a caret inside that
    # closing quote, where the string holds the caret and is never emitted.
    text = 'f"{x!"""ab\n{y}cd\n""" z}"\n(a)'
    closing = text.index('\n"""') + 1
    # No checkpoint after the refusal is usable there.
    parser._caret_reading(text, len(text))
    compare(text, closing + 2)


def test_a_debug_field_dropping_every_checkpoint(cleared):
    # Defect: a debug field's "=" drops every checkpoint of the reading,
    # the one it resumed included, and storing that reading then fails.
    text = 'f"{x=\n}"' + " " * 20
    parser._caret_reading(text, 6)
    compare(text, len(text))


def test_recovering_past_many_errors_copies_only_new_fields(
    cleared, monkeypatch, time_bound
):
    # Defect: each lexer error copies the whole stack kept, so n errors
    # inside literals n deep cost time quadratic in n. Twice the errors
    # must copy about twice as much, never four times.
    copied = copied_size(monkeypatch)
    sizes = []
    for n in (200, 400):
        parser._clear_caret_caches()
        copied[0] = 0
        text = 'f"{' * n + "{!}" * n
        parser._recovered_lexer(text, len(text))
        sizes.append(copied[0])
    assert sizes[0] > 0, sizes
    assert sizes[1] < 3 * sizes[0], sizes


def field_records(tokens):
    return [extra for [_, tktype, _, extra] in tokens if tktype == "field-start"]


def test_a_field_kept_past_a_lexer_error_leaves_its_token_unfilled(cleared):
    # Defect: a field open across a lexer error keeps filling the record
    # its field-start token carries, so the token gains the "end" the
    # reader never gave it (a recovery takes the field's record apart from
    # the token's). The outer field closes after the error in each text,
    # read from scratch and resumed from a checkpoint past the error.
    text = 'f"{(f"{!}") y}"'
    assert field_records(parser._recovered_lexer(text, len(text))[0].tokens) == [
        {},
        {},
    ]
    text = 'f"{(f"{!}")\n y}"\n(a)'
    parser._caret_reading(text, len(text))
    text += " (b)"
    reading = parser._caret_reading(text, len(text))
    assert reading.start > text.index("\n")
    assert field_records(reading.lexer.tokens) == [{}, {}]
