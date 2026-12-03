"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := alnum | escaped operator char | space | '_' | '.' etc.

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .automata import EPS, NFA, eps_closure

CLASSES = {
    "letter": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "digit": "0123456789",
}


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if regex == "":
        raise RegexSyntaxError("empty regex")
    parser = _Parser(_lex(regex))
    tree = parser.union()
    if parser.peek() is not None:
        raise RegexSyntaxError("unbalanced parentheses: extra ')'")
    return tree


def _lex(regex):
    tokens = []
    i = 0
    while i < len(regex):
        c = regex[i]
        if c == "\\":
            if i + 1 == len(regex):
                raise RegexSyntaxError("dangling escape at end of regex")
            tokens.append(("lit", regex[i + 1]))
            i += 2
        elif c == "<" and ">" in regex[i:] and regex[i + 1:regex.index(">", i)].isalpha():
            name = regex[i + 1:regex.index(">", i)]
            if name not in CLASSES:
                raise RegexSyntaxError(f"unknown shorthand class <{name}>")
            tokens.append(("class", name))
            i = regex.index(">", i) + 1
        elif c in "|*()":
            tokens.append((c, c))
            i += 1
        else:
            tokens.append(("lit", c))
            i += 1
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos][0]
        return None

    def union(self):
        node = self.concat()
        while self.peek() == "|":
            self.pos += 1
            node = _Node("union", children=[node, self.concat()])
        return node

    def concat(self):
        items = []
        while self.peek() not in (None, "|", ")"):
            items.append(self.star())
        if not items:
            raise RegexSyntaxError("empty expression (dangling '|' or empty group)")
        if len(items) == 1:
            return items[0]
        return _Node("concat", children=items)

    def star(self):
        node, grouped = self.atom()
        while self.peek() == "*":
            self.pos += 1
            node = _Node("star" if grouped else "plus", children=[node])
            grouped = False
        return node

    def atom(self):
        kind = self.peek()
        if kind == "lit":
            self.pos += 1
            return _Node("literal", self.tokens[self.pos - 1][1]), False
        if kind == "class":
            self.pos += 1
            return _Node("class", self.tokens[self.pos - 1][1]), False
        if kind == "(":
            self.pos += 1
            node = self.union()
            if self.peek() != ")":
                raise RegexSyntaxError("unbalanced parentheses: missing ')'")
            self.pos += 1
            return node, True
        raise RegexSyntaxError("'*' has nothing to repeat")


def _new_state(nfa):
    q = len(nfa.states)
    nfa.states.add(q)
    nfa.transitions[q] = {}
    return q


def _add_edge(nfa, src, symbol, dst):
    nfa.transitions[src].setdefault(symbol, set()).add(dst)
    if symbol != EPS:
        nfa.alphabet.add(symbol)


def _build(nfa, node):
    s = _new_state(nfa)
    f = _new_state(nfa)
    if node.kind == "literal":
        _add_edge(nfa, s, node.value, f)
    elif node.kind == "class":
        for c in CLASSES[node.value]:
            _add_edge(nfa, s, c, f)
    elif node.kind == "concat":
        prev = s
        for child in node.children:
            cs, cf = _build(nfa, child)
            _add_edge(nfa, prev, EPS, cs)
            prev = cf
        _add_edge(nfa, prev, EPS, f)
    elif node.kind == "union":
        for child in node.children:
            cs, cf = _build(nfa, child)
            _add_edge(nfa, s, EPS, cs)
            _add_edge(nfa, cf, EPS, f)
    else:
        cs, cf = _build(nfa, node.children[0])
        _add_edge(nfa, s, EPS, cs)
        _add_edge(nfa, cf, EPS, cs)
        _add_edge(nfa, cf, EPS, f)
        if node.kind == "star":
            _add_edge(nfa, s, EPS, f)
    return s, f


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    tree = parse(regex)
    nfa = NFA()
    inner_start, accept = _build(nfa, tree)
    start = _new_state(nfa)
    for q in eps_closure(nfa, {inner_start}):
        for symbol, targets in nfa.transitions[q].items():
            if symbol != EPS:
                for t in targets:
                    _add_edge(nfa, start, symbol, t)
    nfa.start = start
    nfa.accepts = {accept}
    return nfa