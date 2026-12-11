import os
import sys

folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(folder))

import tiktoken
from minitok.spec import load_spec
from minitok.automata import build_token_dfa, scan
from minitok.bpe_from_scratch import train_bpe, encode

file = open(os.path.join(folder, "corpus.txt"), encoding="utf-8")
text = file.read()
file.close()

spec = load_spec(os.path.join(folder, "tokens_partb.json"))
dfa = build_token_dfa(spec)
gpt = tiktoken.get_encoding("cl100k_base")


def minitok_pieces(s):
    pieces = []
    for token in scan(dfa, spec, s):
        pieces.append(token.lexeme)
    return pieces


def tiktoken_pieces(s):
    pieces = []
    for number in gpt.encode(s):
        pieces.append(gpt.decode_single_token_bytes(number))
    return pieces


print("corpus size:", len(text.encode("utf-8")), "bytes")
print("minitok vocabulary:", len(spec.tokens), "token classes")
print("tiktoken vocabulary:", gpt.n_vocab, "tokens")
print("minitok tokens for corpus:", len(minitok_pieces(text)))
print("tiktoken tokens for corpus:", len(gpt.encode(text)))

examples = [
    "antidisestablishmentarianism",
    "pneumonoultramicroscopicsilicovolcanoconiosis",
    "Abdulwahab",
    "compute_eigenvalues",
    "_private_helper",
    "2026",
    "3.14159",
    "12345678901234567890",
    "🙂",
    "❤️",
    "🇧🇭",
]

for s in examples:
    mine = minitok_pieces(s)
    theirs = tiktoken_pieces(s)
    print()
    print(s)
    print("   minitok :", len(mine), mine)
    print("   tiktoken:", len(theirs), theirs)

print()
print("----- bonus: my BPE vs tiktoken -----")
merges = train_bpe(text, 300)
print("my BPE vocabulary:", len(set(text)) + len(merges))
print("my BPE tokens for corpus:", len(encode(text, merges)))
print("tiktoken tokens for corpus:", len(gpt.encode(text)))

print("first 10 merges:")
for a, b in merges[:10]:
    print("   ", repr(a + b))

print("learned tokens longer than 10 characters:")
for a, b in merges:
    if len(a + b) > 10:
        print("   ", repr(a + b))

for s in ["the tokenizer", "Abdulwahab", "compute_eigenvalues", "12345678901234567890", "🇧🇭"]:
    print()
    print(s)
    print("   my BPE  :", encode(s, merges))
    print("   tiktoken:", tiktoken_pieces(s))