r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\+|-|\*|/|<|>", "skip": false}
  ]
}

Regex syntax (a small extension of Sipser §1.3):
  literals          letters, digits, and the operator characters + - * / < > =
                    when they are NOT acting as operators (use \\ to escape
                    operator chars: \\* means literal asterisk)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .regex_compiler import RegexSyntaxError, compile_regex


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    if isinstance(source, Path) or not source.lstrip().startswith("{"):
        with open(source, encoding="utf-8") as f:
            text = f.read()
    else:
        text = source

    try:
        data = json.loads(_keep_regex_escapes(text))
    except json.JSONDecodeError as e:
        raise SpecError(f"malformed JSON: {e}")

    if not isinstance(data, dict) or not isinstance(data.get("tokens"), list):
        raise SpecError('spec must be an object with a "tokens" list')
    if not data["tokens"]:
        raise SpecError('"tokens" list is empty')

    spec = TokenSpec()
    for t in data["tokens"]:
        if not isinstance(t, dict) or not t.get("name"):
            raise SpecError("every token class needs a name")
        name = t["name"]
        regex = t.get("regex", "")
        if name in spec.names:
            raise SpecError(f"duplicate token name {name!r}")
        if not regex:
            raise SpecError(f"empty regex for {name!r}")
        try:
            nfa = compile_regex(regex)
        except RegexSyntaxError as e:
            raise SpecError(f"bad regex for {name!r}: {e}")
        if nfa.simulate(""):
            raise SpecError(f"regex for {name!r} can match the empty string")
        spec.tokens.append(TokenClass(name, regex, bool(t.get("skip", False))))
    return spec


def _keep_regex_escapes(text: str) -> str:
    out = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            if text[i + 1] in '"\\/bfnrtu':
                out.append(text[i:i + 2])
            else:
                out.append("\\\\" + text[i + 1])
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)