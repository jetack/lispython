"""parse_buffer reads a text on from the stored parse of an earlier one: its
forms must be parse(text, partial=True)'s after any edit."""

import random
from pathlib import Path

import pytest

from lispy.core import parser
from lispy.core.nodes import Node

SUGAR = Path(parser.__file__).parents[1] / "macros" / "sugar.lpy"
# Forms beside real source that a reading cut at a line or read on from a
# form's end could misread: strings and f/t literals across lines, fields,
# a glued head, quote marks, comments, commas, CRLF and lone-CR breaks.
EXTRA = (
    '(def f [x]\n  "doc\nstring"\n  (return f"a{x!r:>4}\n{(g "k")}b"))\n'
    "(= grid[0] 'sym)\n"
    "(print `(a ~@b ~c) :kw ^int *args) ; trailing comment\n"
    "(, a b)\r\n"
    "(setv x {, 1 2})\r"
    "(def g [] (pass))\n"
    '(= s """triple\n(not a form)\n""")\n'
    "(class C [] (pass))\n"
    "(last-form 1 2)\n"
)
# The same with an unclosed form and an unmatched ")" further down: a parse
# ending in an error, whose forms after the edit are reused only up to it.
BROKEN = EXTRA.replace("(class C", "(when x\n  (print 1)\n(class C").replace(
    "(last-form", ")\n(last-form"
)
PALETTE = list("()[]{}\"'") + ['f"', "\n", "\r\n", " ", ";", ",", "x", "ab", "1"]
# Edits that keep a text balanced, so the reading reaches the reuse of what
# follows the edit and not only a read to the end.
BALANCED = ["(a b)", "x", " ", "\n", "[1]", "; c\n"]
# A form left open (typed before its ")"), so the forms after it nest in it.
OPEN = ["(pri", "\n(", "(a [b"]
SENTINEL = "___lpy_cursor"
SEEDS = 3
STEPS = 200


def shape(forms):
    """Every node of forms as plain values (type, position, plain fields),
    walked iteratively: never a node itself, whose repr is costly."""
    out = []
    stack = list(reversed(forms))
    while stack:
        node = stack.pop()
        record = [type(node).__name__]
        children = []
        for key, value in sorted(vars(node).items()):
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
            if rng.random() < 0.15:
                text = rng.choice(bases)
            # Half the edits go on typing where the last one ended.
            if rng.random() < 0.5 or at > len(text):
                at = rng.randrange(len(text) + 1)
            [text, at] = edit(rng, text, at)
            forms = shape(read(text))
            assert forms == shape(parser.parse(text, partial=True)), (seed, step)
    # Each path ran, so the equivalence above covers it.
    assert min(counts.values()) >= 20, counts
