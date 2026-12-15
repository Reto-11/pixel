"""Skip coding: leave out every character a small model can restore on its own.

The coder walks through the text. Before each character it asks the model for its single best
guess, given only what came before. If the model is confident (probability at least `tau`):

    guess right  -> write nothing; the decoder will run the same model and put the character back
    guess wrong  -> write the escape mark, then the real character

If the model is not confident, the character is written as it is. The decoder repeats the same
walk with the same model, so the original comes back exactly.

Why tau = 1/2 is the shortest lossless code: a confident position costs 0 characters when the
guess is right and 2 when it is wrong, so its expected cost is 2 * (1 - p), against 1 for writing
the character plainly. Skipping wins exactly when 2 * (1 - p) < 1, that is p > 1/2.

Two outputs:
  coded    with escape marks; `decode` restores the original exactly
  display  the same without the marks, meant for a reader. Every missing character is one the
           small model gets right with nothing but the true text before it.

Spaces, newlines, digits and the first `lead` characters of each word are never left out, so
word boundaries and numbers always survive.
"""
from dataclasses import dataclass

from .tinylm import TinyLM

ESC = "¦"  # broken bar


@dataclass
class Coded:
    coded: str
    display: str
    kept: int       # characters written plainly
    skipped: int    # characters left out
    escapes: int    # confident guesses that were wrong


def _open(lm: TinyLM, before: str, tau: float, lead: int) -> str | None:
    """The character the decoder would insert here by itself, or None when it must read one."""
    tail = before[-lead:] if lead else ""
    if lead and (len(before) < lead or any(c.isspace() for c in tail)):
        return None  # still inside the protected start of a word
    c, p = lm.next_char(before)
    if p < tau or c.isspace() or c.isdigit():
        return None
    return c


def encode(text: str, lm: TinyLM, tau: float = 0.5, lead: int = 1) -> Coded:
    if ESC in text:
        raise ValueError("the text already contains the escape mark")
    coded, display, kept, skipped, escapes = [], [], 0, 0, 0
    for i, ch in enumerate(text):
        guess = _open(lm, text[:i], tau, lead)
        if guess is None:
            coded.append(ch); display.append(ch); kept += 1
        elif guess == ch:
            skipped += 1
        else:
            coded.append(ESC + ch); display.append(ch); escapes += 1
    if _open(lm, text, tau, lead) is not None:
        coded.append(ESC)  # end mark, so the decoder does not keep guessing past the end
    return Coded("".join(coded), "".join(display), kept, skipped, escapes)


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
