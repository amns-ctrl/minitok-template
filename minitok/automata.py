"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for ch in s:
            current = eps_closure(self, move(self, current, ch))
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for ch in s:
            state = self.transitions.get(state, {}).get(ch)
            if state is None:
                return None
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    stack = list(states)
    while stack:
        q = stack.pop()
        for r in nfa.transitions.get(q, {}).get(EPS, set()):
            if r not in closure:
                closure.add(r)
                stack.append(r)
    return closure


def move(nfa: NFA, states: set[int], symbol: str) -> set[int]:
    """States reachable from `states` by one transition on `symbol`."""
    result = set()
    for q in states:
        result |= nfa.transitions.get(q, {}).get(symbol, set())
    return result


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).

    Choice: transitions into the dead state are omitted; a missing
    transition means "go to the dead state".
    """
    rank = {name: i for i, name in enumerate(priority)}
    start = frozenset(eps_closure(nfa, {nfa.start}))
    ids = {start: 0}
    todo = [start]
    dfa = DFA(alphabet=set(nfa.alphabet), start=0)
    while todo:
        current = todo.pop(0)
        num = ids[current]
        dfa.states.add(num)
        dfa.transitions[num] = {}
        labels = [label_of[q] for q in current if q in label_of]
        if labels:
            dfa.accepts[num] = min(labels, key=lambda name: rank.get(name, len(rank)))
        for symbol in sorted(nfa.alphabet):
            target = frozenset(eps_closure(nfa, move(nfa, current, symbol)))
            if not target:
                continue
            if target not in ids:
                ids[target] = len(ids)
                todo.append(target)
            dfa.transitions[num][symbol] = ids[target]
    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex

    combined = NFA(states={0}, transitions={0: {EPS: set()}}, start=0)
    label_of = {}
    for token_class in spec.tokens:
        part = compile_regex(token_class.regex)
        offset = len(combined.states)
        for q in part.states:
            combined.states.add(q + offset)
            combined.transitions[q + offset] = {
                symbol: {t + offset for t in targets}
                for symbol, targets in part.transitions.get(q, {}).items()
            }
        combined.alphabet |= part.alphabet
        combined.transitions[0][EPS].add(part.start + offset)
        for a in part.accepts:
            combined.accepts.add(a + offset)
            label_of[a + offset] = token_class.name
    return determinize(combined, label_of, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).

    A token that ends in a letter, digit or '_' may not be glued to a
    following letter, digit or '_' (e.g. "9lives"): that is reported as a
    ScanError at the first character after the token.
    """
    skip = {t.name for t in spec.tokens if t.skip}
    tokens = []
    pos = 0
    while pos < len(text):
        state = dfa.start
        last = None
        i = pos
        while i < len(text):
            state = dfa.transitions.get(state, {}).get(text[i])
            if state is None:
                break
            i += 1
            if state in dfa.accepts:
                last = (dfa.accepts[state], i)
        if last is None:
            raise ScanError(f"no token at position {pos}", pos)
        name, end = last
        if end < len(text) and _is_word(text[end - 1]) and _is_word(text[end]):
            raise ScanError(f"no token at position {end}", end)
        if name not in skip:
            tokens.append(Token(name, text[pos:end], pos))
        pos = end
    return tokens


def _is_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")