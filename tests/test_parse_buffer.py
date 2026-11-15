"""parse_buffer reads a text on from the stored parse of an earlier one: its
forms must be parse(text, partial=True)'s after any edit."""

import gc
import random
import types
from pathlib import Path

import pytest

from lispy.core import parser
from lispy.core.nodes import Node

SUGAR = Path(parser.__file__).parents[1] / "macros" / "sugar.lpy"
# Forms beside real source that a reading cut at a line or read on from a
# form's end could misread: strings and f/t literals across lines, fields,
# a glued head, quote marks, comments, commas, CRLF and lone-CR breaks, and
# a comment that ends a field it is read in and closes its literal.
EXTRA = (
    '(def f [x]\n  "doc\nstring"\n  (return f"a{x!r:>4}\n{(g "k")}b"))\n'
    "(= grid[0] 'sym)\n"
    "(print `(a ~@b ~c) :kw ^int *args) ; trailing comment\n"
    "(, a b)\r\n"
    "(setv x {, 1 2})\r"
    "(def g [] (pass))\n"
    '; (print f"{x}")\n'
    '(= s """triple\n(not a form)\n""")\n'
    "(class C [] (pass))\n"
    "(last-form 1 2)\n"
)
# The same with an unmatched ")" and a form left open further down: a parse
# ending in an error, which a bracket opened before it may undo.
BROKEN = EXTRA.replace("(class C", ")\n(class C").replace(
    "(last-form", "(when x\n  (print 1)\n(last-form"
)
PALETTE = list("()[]{}\"'") + ['f"', "\n", "\r\n", " ", ";", ",", "x", "ab", "1"]
# Edits that keep a text balanced, so the reading reaches the reuse of what
# follows the edit and not only a read to the end.
BALANCED = ["(a b)", "x", " ", "\n", "[1]", "; c\n"]
# A form left open (typed before its ")"), so the forms after it nest in it.
OPEN = ["(pri", "\n(", "(a [b", '(print f"{x']
SENTINEL = "___lpy_cursor"
SEEDS = 3
STEPS = 200


def shape(forms):
    """Every node of forms as plain values (type, position, plain fields),
    walked iteratively: never a node itself, whose repr is costly. A
    field's source text is left out: parse_buffer keeps none."""
    out = []
    stack = list(reversed(forms))
    while stack:
        node = stack.pop()
        record = [type(node).__name__]
        children = []
        for key, value in sorted(vars(node).items()):
            if key == "_expr_text":
                continue
            if isinstance(value, Node):
                children.append(value)
            elif isinstance(value, (list, tuple)):
                children.extend(item for item in value if isinstance(item, Node))
                record.append((key, len(value)))
            elif value is None or isinstance(value, (str, int, float, complex)):
                record.append((key, value))
            else:
                record.append((key, str(value)))
        out.append(tuple(record))
        stack.extend(reversed(children))
    return out


def edges(text):
    """The start and end offset of each top-level form of text."""
    offset = parser.source_offset(text)
    return [
        offset(*position)
        for form in parser.parse(text, partial=True)
        for position in [
            (form.lineno, form.col_offset),
            (form.end_lineno, form.end_col_offset),
        ]
    ]


def edit(rng, text, at):
    """text edited at offset at, and the offset just past the edit."""
    roll = rng.random()
    if roll < 0.25 and text:
        return text[:at] + text[at + rng.randint(1, 4) :], at
    if roll < 0.35:
        # The cursor view's text: a word replaced by the sentinel.
        start = text.rfind(" ", 0, at) + 1
        return text[:start] + SENTINEL + text[at:], start + len(SENTINEL)
    piece = rng.choice(BALANCED if roll < 0.5 else OPEN if roll < 0.75 else PALETTE)
    return text[:at] + piece + text[at:], at + len(piece)


@pytest.fixture
def paths(monkeypatch):
    """The paths parse_buffer takes, counted: "suffix" reused the forms
    after the edit, "open" ended at a form left open, "full" read the text
    on to its end."""
    counts = {"suffix": 0, "open": 0, "full": 0}
    reads = []
    real = parser._read_forms

    def spy(src, start, line_starts):
        result = real(src, start, line_starts)
        reads.append((len(src), result[1]))
        return result

    monkeypatch.setattr(parser, "_read_forms", spy)
    parser._clear_caret_caches()

    def read(text):
        reads.clear()
        forms = parser.parse_buffer(text)
        if any(length == len(text) for length, _ in reads):
            counts["full"] += 1
        elif reads:
            counts["open" if reads[-1][1] else "suffix"] += 1
        return forms

    yield read, counts
    parser._clear_caret_caches()


def test_parse_buffer_reads_every_edit_as_parse(paths):
    read, counts = paths
    lines = SUGAR.read_text(encoding="utf-8").split("\n")
    # Its forms before the one open at line 60, which a cut there would cut.
    lines = lines[: max(i for i in range(60) if lines[i].startswith("("))]
    bases = ["\n".join(lines) + "\n" + extra for extra in (EXTRA, BROKEN)]
    for seed in range(SEEDS):
        rng = random.Random(seed)
        [text, at] = [bases[0], 0]
        for step in range(STEPS):
            if rng.random() < 0.2:
                text = bases[rng.random() < 0.25]
            # Most edits go on typing where the last one ended, and some
            # are made at a form's edge, where a reused form or the line
            # start a reading stops at would change.
            roll = rng.random()
            if roll < 0.2 or at > len(text):
                at = rng.randrange(len(text) + 1)
            elif roll < 0.35:
                at = rng.choice(edges(text) or [0])
            [text, at] = edit(rng, text, at)
            forms = shape(read(text))
            assert forms == shape(parser.parse(text, partial=True)), (seed, step)
    # Each path ran, so the equivalence above covers it.
    assert min(counts.values()) >= 10, counts


def test_a_field_open_where_the_edit_is_read_to_reads_on(paths):
    """A field left open at the line the edit is read up to reads the forms
    after it as its code, where a comment ends it at a "}": its literal and
    the form around it can then close, so the parse reads on there."""
    read, _ = paths
    text = '(f) ; a trailing comment\n(, a b)\n; (print f"{x}")\n(last 1)\n'
    read(text)
    edited = text.replace("(f)", '(f)(print f"{', 1)
    forms = parser.parse(edited, partial=True)
    # The typed form closes at the commented-out line's ")".
    assert [type(form).__name__ for form in forms] == ["Paren", "Paren", "Paren"]
    assert shape(read(edited)) == shape(forms)


def test_forms_read_on_past_open_forms_keep_their_place(paths):
    """A parse ending at a form left open keeps the starts of the whole forms
    after it (its tail), which must follow the edit's shift: one left in
    place points into a form, here at a ")" closing the form the next
    keystroke closes, whose text is then taken for whole forms."""
    read, counts = paths
    texts = [
        '(f [g] {h})\n(s "x\ny")\n(s "x\ny")\n',
        '(f [g] {h})\n(s "x\ny")\n(s( "x\ny")\n',
        '(f [g] (p{h})\n(s "x\ny")\n(s( "x\ny")\n',
        '(f [g] (p){h})\n(s "x\ny")\n(s( "x\ny")\n',
    ]
    for text in texts:
        assert shape(read(text)) == shape(parser.parse(text, partial=True)), text
    assert counts["open"] >= 1, counts


def test_the_store_holds_no_text_but_its_own(paths):
    """The forms parse_buffer keeps hold no other text than its entries':
    a field's source span would hold the whole text it was read from (a
    region's cut text, an earlier keystroke's), one more per edit site."""
    read, _ = paths
    text = "".join(f'(def f{i} [x]\n  (print f"{{x}} {i}"))\n' for i in range(60))
    for site in range(30, 60):
        at = text.index(f'(print f"{{x}} {site}')
        text = text[:at] + "y " + text[at:]
        read(text)
    own = {id(entry.text) for entry in parser._BUFFER_PARSES}
    texts = []
    seen = {id(parser._BUFFER_PARSES)}
    stack = [parser._BUFFER_PARSES]
    while stack:
        for obj in gc.get_referents(stack.pop()):
            if id(obj) in seen or isinstance(obj, (type, types.ModuleType)):
                continue
            seen.add(id(obj))
            if isinstance(obj, str):
                if len(obj) > 200 and id(obj) not in own:
                    texts.append(len(obj))
            else:
                stack.append(obj)
    assert texts == []


def test_a_fallback_keeps_the_forms_known_past_the_edit(paths):
    """A keystroke read to the end (here an open string) keeps the starts of
    the whole forms after the edit, so the next one, closing the string
    inside a form left open, reads only up to them."""
    read, counts = paths
    text = "".join(f"(def f{i} [x]\n  (g x))\n" for i in range(20))
    at = text.index("(def f10")
    for typed in ["", '(p "', '(p "h"']:
        edited = text[:at] + typed + text[at:]
        assert shape(read(edited)) == shape(parser.parse(edited, partial=True))
    assert counts == {"suffix": 0, "open": 1, "full": 2}, counts
