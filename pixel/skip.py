"""Skip coding: leave out every character a small model can restore on its own.

The coder walks through the text. Before each character it asks the model for its single best
guess, given only what came before. If the model is confident (probability at least `tau`):

    guess right  -> write nothing; the decoder will run the same model and put the character back
    guess wrong  -> write the escape mark, then the real character

If the model is not confident, the character is written as it is. The decoder repeats the same
walk with the same model, so the original comes back exactly.

Where to set tau: a confident position costs 0 characters when the guess is right and 2 when it
is wrong, so its expected cost is 2 * (1 - p), against 1 for writing the character plainly. On
that count skipping wins when p > 1/2. One more cost pushes the best tau higher: a right guess
that is directly followed by a wrong one has to be written out with a mark as well, or the
decoder could not tell whose mark it is.

Two outputs:
  coded    with escape marks; `decode` restores the original exactly
  display  the same without the marks, meant for a reader. Every missing character is one the
           small model gets right with nothing but the true text before it.

Only lowercase letters are ever left out, and only inside a word that so far is all letters.
Spaces, digits, punctuation, capitals, the first `lead` characters of each word, and everything
after the first non-letter in a word are always written. The coder also writes out in full any
word that holds a digit or looks like a code or identifier, so numbers and codes survive whole.
"""
import re
from dataclasses import dataclass

from .optical import HARD
from .tinylm import TinyLM

ESC = "¦"  # broken bar
FORCED = "\x00"  # stands in for a guess the coder chose not to use


@dataclass
class Coded:
    coded: str
    display: str
    kept: int       # characters written plainly
    skipped: int    # characters left out
    escapes: int    # confident guesses that were wrong


def _open(lm: TinyLM, before: str, tau: float, lead: int) -> str | None:
    """The character the decoder would insert here by itself, or None when it must read one."""
    word = before[len(before.rstrip()):] if before[-1:].isspace() else before.split()[-1] if before.strip() else ""
    if len(word) < lead or not word.isalpha():
        return None  # at the protected start of a word, or inside a number, code or anything with punctuation
    c, p = lm.next_char(before)
    if p < tau or not ("a" <= c <= "z"):
        return None  # only lowercase letters are ever left out
    return c


def encode(text: str, lm: TinyLM, tau: float = 0.5, lead: int = 1) -> Coded:
    if ESC in text:
        raise ValueError("the text already contains the escape mark")
    guesses = [_open(lm, text[:i], tau, lead) for i in range(len(text))]
    # The coder can see the whole word, which the decoder cannot. Words that hold a number, a code or
    # an identifier are written in full: a right guess inside one is treated like a wrong one.
    for m in re.finditer(r"\S+", text):
        if HARD.search(m.group()):
            for i in range(m.start(), m.end()):
                if guesses[i] == text[i]:
                    guesses[i] = FORCED
    end_mark = _open(lm, text, tau, lead) is not None  # stops the decoder guessing past the end
    # Walk backwards. A right guess may only be left out if the next thing written is not an escape
    # mark: otherwise the decoder, standing at this position, would take that mark as its own.
    coded, mark_follows = [ESC] if end_mark else [], end_mark
    for ch, guess in zip(reversed(text), reversed(guesses)):
        if guess is None:
            coded.append(ch); mark_follows = False
        elif guess != ch or mark_follows:
            coded.append(ESC + ch); mark_follows = True
    display = [ch for ch, guess in zip(text, guesses) if guess != ch]
    kept = sum(g is None for g in guesses)
    wrong = sum(g is not None and g != ch and g != FORCED for ch, g in zip(text, guesses))
    return Coded("".join(reversed(coded)), "".join(display), kept, len(text) - len(display), wrong)


def decode(coded: str, lm: TinyLM, tau: float = 0.5, lead: int = 1) -> str:
    out, j = [], 0
    text = ""
    while True:
        guess = _open(lm, text, tau, lead)
        if guess is None:
            if j == len(coded):
                break
            ch = coded[j]; j += 1
        elif j < len(coded) and coded[j] == ESC:
            if j == len(coded) - 1:
                break
            ch = coded[j + 1]; j += 2
        else:
            ch = guess
        out.append(ch)
        text += ch
    return "".join(out)
