# pixel

Cut the tokens a model spends reading text by handing it pixels.

`pixel` does two things:

- **`render`** draws text as dense pages that a vision model reads by sight. A page costs a fixed number of tokens whatever is on it, so small text is cheap text. Measured: **about 5x fewer input tokens with adaptive sizing, and 3.5x at one uniform exact size**, measured on one model family's top model. Repeated blind tests show a small error rate on random numbers and codes (about 2% at the uniform size, about 5% with adaptive sizing), so run `pixel verify` on anything you write and fetch what it flags as text. Smaller models read these pages badly or not at all. About 7x for gist.
- **`pack`** stores text losslessly with **one pixel per word**, and **`read`** decodes it, whole or in slices. A 9,308-word file becomes a 107x106 image.

## The 50x question

The goal was 50x. Reading by sight does not get there, and the limit is physical: 50x needs under 5 square pixels per character, and the model stops reading digits reliably below about 60. See [bench/RESULTS.md](bench/RESULTS.md) for the blind tests behind that.

The one-pixel-per-word image is far past 50x on paper. The pstack README would cost 16 image tokens against about 10,000 as text. But a model cannot read a colour as a word. Only the `read` tool can, and what it prints costs normal text tokens. So `pack` saves nothing by itself in a model's context.

What does reach 50x on a task is reading less: skim the cheap page, then pull only the lines you need with `pixel read --grep` or `--lines`. A 100-token slice of a 10,000-token file is a 100x lookup. That is ordinary retrieval, and plain `grep` on the text file does the same. The part `pixel` adds is the cheap skim that tells you where to look.

## Install

```bash
pip install -e .
```

Needs Python 3.10+, Pillow and NumPy.

## Use

Render pages for a model to read:

```bash
pixel render notes.md --flow
# notes.md.pages/page-001.png  1092x1120  1560 tokens
# text 10238 tokens (estimated at 3.3 chars/token) -> 2886 image tokens: 3.55x fewer.
```

| Preset | Font | Reads back | Reduction with `--flow` |
|---|---|---|---|
| `adaptive` | words 7 px, numbers and codes 10 px | 94.5% of numbers and codes over 5 runs (533/564) | about 5x |
| `exact` (default) | 10 px | 98.2% of numbers and codes over 5 runs (320/326) | about 3.5x |
| `balanced` | 9 px | 98.9% | about 4.3x |
| `dense` | 7 px | 95% | about 7x |

- `adaptive` draws ordinary words small and numbers, codes, paths and identifiers at the exact size. It always fills every row.
- `--flow` fills every row and marks source line breaks with a pilcrow. It is the densest layout. It drops line numbers and blurs table rows.
- Without `--flow`, text is set in newspaper columns with a source line number every 5 lines. Use it for code and tables.
- `--tier hires` makes 1932x1932 pages for Claude 4.7 and later. The default page fits every Claude vision model.

Pack and read losslessly:

```bash
pixel pack notes.md                       # writes notes.md.px.png, verifies the round trip
pixel read notes.md.px.png --stat
pixel read notes.md.px.png --grep "install" -C 2
pixel read notes.md.px.png --lines 40:60
```

Compare the options on your own files:

```bash
pixel bench README.md src/*.py
pixel bench README.md --model claude-opus-5-5   # exact text token counts, needs API credentials
```

## Skip coding: our own small transformer

```
pixel render notes.md --skip          # leave out letters a small built-in model can restore, then render
pixel skip notes.md --coded -o n.skp  # the shortened text with escape marks
pixel unskip n.skp                    # the original, restored exactly
```

`pixel/tinylm.py` is a 247,680-weight character transformer written from scratch in numpy and shipped with trained weights. `skip` asks it to guess each next character and leaves out the ones it gets right with confidence, so "compression" is shown as "compr". Only lowercase letters in plain words are dropped; numbers and codes are written in full. On three unseen papers, exact pages with `--skip` answered 36 of 36 questions for 4.7x fewer tokens than plain text, against 3.5x without it. The quiz only asked for figures, so how well abbreviated prose is understood is untested. Tell the reader the text is abbreviated.

## Safety net and model check

```
pixel verify answer.txt notes.md.px.png   # lists numbers, codes and identifiers in the answer that are nowhere in the source
pixel calibrate make cal/                 # one known random page per preset, for a model to transcribe
pixel calibrate score cal/                # which preset that model can read, or plain text
```

`verify` catches a misread digit because the wrong string almost never exists in the source. It cannot catch a correct number taken from the wrong place, and it does not rescue the `dense` preset on documents full of tables. See [bench/RESULTS.md](bench/RESULTS.md).

## The word-pixel format

The image is a row-major stream of 24-bit values, one per pixel:

```
magic "PX1" | word count | dictionary byte count | one pixel per word | dictionary bytes, 3 per pixel | padding
```

A word is a run of letters or digits, or one punctuation mark, with its leading space attached. The dictionary is the file's distinct words as zlib-compressed JSON, most frequent first. A word's colour is its dictionary index times an odd constant mod 2^24, so common words get well separated colours and the mapping inverts exactly. Everything needed to decode is in the pixels, so the file survives tools that strip PNG metadata. It does not survive resizing or lossy formats.

## For agents

[skills/pixel/SKILL.md](skills/pixel/SKILL.md) is an Agent Skill that tells an agent when to render, when to read exact slices, and what not to trust.

## Develop

```bash
python3 -m pytest tests
python3 bench/blind.py make /tmp/blind     # new blind-test pages
python3 bench/blind.py score bench/runs/2026-12-15
```

The bundled font is DejaVu Sans Mono Bold. Its license is in `pixel/fonts/DejaVu-LICENSE`.
