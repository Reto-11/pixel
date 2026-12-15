"""Lossless codec where one pixel is one word.

Stream layout, one 24-bit value per pixel, row-major:
  MAGIC, word_count, dict_byte_count, word ids..., dict bytes (3 per pixel), padding
The dictionary is zlib-compressed JSON: the file's distinct pieces, most frequent first.
A piece is a word or a punctuation mark with its leading space attached, or one whitespace run.
"""
import json
import math
import re
import zlib
from collections import Counter

import numpy as np
from PIL import Image

MAGIC = 0x505831  # "PX1"
HEADER = 3
MAX24 = 1 << 24
SCRAMBLE = 0x9E3779  # odd, so id -> colour is a bijection mod 2**24 and frequent words get distinct hues
UNSCRAMBLE = pow(SCRAMBLE, -1, MAX24)
PIECE = re.compile(r" ?\w+| ?[^\s\w]| {2,}|\s")


def split(text: str) -> list[str]:
    return PIECE.findall(text)


def encode(text: str) -> Image.Image:
    pieces = split(text)
    vocab = [p for p, _ in Counter(pieces).most_common()]
    if len(pieces) >= MAX24 or len(vocab) >= MAX24:
        raise ValueError("text too large for one image: split it first")
    index = {p: i for i, p in enumerate(vocab)}
    blob = zlib.compress(json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode(), 9)
    if len(blob) >= MAX24:
        raise ValueError("dictionary too large for one image: split the text first")
    ids = np.fromiter((index[p] for p in pieces), dtype=np.uint32, count=len(pieces))
    colours = (ids.astype(np.uint64) * SCRAMBLE % MAX24).astype(np.uint32)
    padded = blob + b"\0" * (-len(blob) % 3)
    b = np.frombuffer(padded, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    dict_px = (b[:, 0] << 16) | (b[:, 1] << 8) | b[:, 2]
    stream = np.concatenate([np.array([MAGIC, len(pieces), len(blob)], dtype=np.uint32), colours, dict_px])
    side = max(1, math.isqrt(len(stream) - 1) + 1)
    rows = -(-len(stream) // side)
    grid = np.zeros(side * rows, dtype=np.uint32)
    grid[: len(stream)] = stream
    rgb = np.stack([(grid >> 16) & 255, (grid >> 8) & 255, grid & 255], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb.reshape(rows, side, 3), "RGB")


def decode(image: Image.Image) -> str:
    a = np.asarray(image.convert("RGB"), dtype=np.uint32).reshape(-1, 3)
    stream = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
    if len(stream) < HEADER or stream[0] != MAGIC:
        raise ValueError("not a pixel word image (bad magic)")
    n, dict_len = int(stream[1]), int(stream[2])
    dict_px = stream[HEADER + n : HEADER + n + -(-dict_len // 3)]
    if HEADER + n + -(-dict_len // 3) > len(stream):
        raise ValueError("pixel word image is truncated")
    raw = np.stack([(dict_px >> 16) & 255, (dict_px >> 8) & 255, dict_px & 255], axis=-1).astype(np.uint8)
    vocab = json.loads(zlib.decompress(raw.tobytes()[:dict_len]))
    ids = (stream[HEADER : HEADER + n].astype(np.uint64) * UNSCRAMBLE % MAX24).astype(np.int64)
    return "".join(np.array(vocab, dtype=object)[ids]) if n else ""


def word_count(image: Image.Image) -> int:
    r, g, b = image.convert("RGB").getpixel((1 % image.width, 1 // image.width))
    return (r << 16) | (g << 8) | b
