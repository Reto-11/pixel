# Results

Run date 2026-12-15. Every number here comes from files in `bench/runs/2026-12-15/`. Rerun the scores with:

```bash
python3 bench/blind.py score bench/runs/2026-12-15
```

## The claim under test

Text drawn small on a page costs fewer tokens than the same text sent as text, and the model still reads it correctly.

An image costs `ceil(width/28) * ceil(height/28)` tokens whatever is drawn on it. So the saving is the number of characters that fit in one 28x28 patch and still read back.

## Blind transcription

Each page is 560x560 px (400 image tokens) of random names, numbers, hex values and codes, so the reader cannot fill gaps from context. One fresh model session per page saw only that image and wrote out what it read. One run per size.

| Font | Cell (px) | Chars correct | Numbers and codes correct |
|---|---|---|---|
| DejaVu Sans Mono Bold 11 px | 6.6 x 13 | 100% | 94/94 |
| **DejaVu Sans Mono Bold 10 px** (`exact`) | 6.0 x 11 | 100% | 166/166 |
| **DejaVu Sans Mono Bold 9 px** (`balanced`) | 5.4 x 10 | 99.83% | 185/187 (98.9%) |
| DejaVu Sans Mono Bold 8 px | 4.8 x 9 | 99.83% | 209/217 (96.3%) |
| **DejaVu Sans Mono Bold 7 px** (`dense`) | 4.2 x 8 | 99.62% | 223/234 (95.3%) |
| Spleen bitmap 8x16 | 8 x 16 | 100% | 73/73 |
| Spleen bitmap 6x12 | 6 x 12 | 99.85% | 147/152 (96.7%) |
| X11 fixed bitmap 6x10 | 6 x 10 | 99.33% | 175/188 (93.1%) |
| X11 fixed bitmap 6x9 | 6 x 9 | 98.94% | 199/223 (89.2%) |
| X11 fixed bitmap 5x8 | 5 x 8 | 98.48% | 204/227 (89.9%) |
| X11 fixed bitmap 5x7 | 5 x 7 | 97.58% | 209/259 (80.7%) |
| X11 fixed bitmap 4x6 | 4 x 6 | 89.06% | 96/316 (30.4%) |

What the table says:

- An antialiased bold font beats a 1-bit bitmap font at the same cell size. The 9 px antialiased font (98.9%) outreads the larger 6x12 bitmap (96.7%). The bitmap fonts were dropped.
- 10 px is the smallest size that read back with no error. Below it, the errors are digit swaps (3/8, 5/6, 0/8) and letter swaps in codes. Words survive much longer than digits.
- Reading collapses between a 5x7 and a 4x6 cell.

## Token reduction on real files

`python3 -m pixel bench <files>`, standard page (1092x1120). Text tokens are estimated at 3.3 characters per token. Image tokens are exact.

| File | Chars | Text tokens (est.) | exact | exact + flow | balanced + flow | dense + flow |
|---|---|---|---|---|---|---|
| pstack README.md | 33,785 | 10,238 | 1.85x | 3.55x | 4.30x | 6.91x |
| poteto-mode SKILL.md | 15,156 | 4,593 | 2.06x | 3.46x | 4.21x | 6.93x |
| pixel/cli.py | 5,234 | 1,587 | 1.47x | 3.39x | 4.07x | 5.81x |

Flow mode fills every row, which is why it nearly doubles the saving. Column mode keeps line numbers and line shape and pays for the ragged right edge.

## Question answering on real pages

The pstack README rendered with `--preset balanced --flow` is 2 pages and 2,379 image tokens. A fresh session that saw only those pages answered 10 lookup questions. 9 were right, including a 19-digit ID, two install commands and four issue numbers. The miss was a table lookup that returned the right row plus the row below it. Flow mode removes the row breaks that keep table rows apart.

## What limits the number

- **Why not double?** The limiter is glyph size. Halving the cell from 5x7 to 4x6 took numbers from 81% to 30% correct.
- **Why not 50x?** 50x by sight needs about 165 characters in each 28x28 patch, which is under 5 square pixels per character. The smallest cell that read back exactly is 66 square pixels. Reading text off a page tops out near 3.5x exact and 7x for gist on this model.
- **What the estimate hides.** No API credentials were available, so text tokens are `chars / 3.3`. If real text runs 3.0 chars per token the reductions are 10% higher, at 3.6 they are 8% lower. Pass `--model` to count exactly.
- **What was not measured.** One run per size, one model, one harness. The `hires` page (1932x1932) was not read by a model. Thinking and output tokens are unchanged by any of this.

## Negative result: colour-interlaced lines

Idea: pack lines closer than the font is tall and give neighbouring lines different ink colours, so the overlap can be separated by colour. If it worked, a 10 px font at a 6 px line pitch would nearly double the exact-reading density.

It does not work. Pages are in `bench/runs/2026-12-15-interlace/`, made by `bench/interlace.py`, one blind run each.

| Encoding | Chars per image token | Chars correct | Numbers and codes correct |
|---|---|---|---|
| 10 px, normal 11 px pitch (reference) | 8.9 | 100% | 166/166 |
| 10 px, 6 px pitch, all black (control) | 16.6 | 83.6% | 80/309 (25.9%) |
| 10 px, 6 px pitch, red and blue alternating | 16.6 | 80.6% | 96/310 (31.0%) |
| 10 px, 4 px pitch, cyan, magenta, yellow | 24.4 | 34.0% | 128/456 (28.1%) |

Colour made no measurable difference against the black control. In the three-colour page the reader could only see the magenta lines. The model does not separate overlapping text by ink colour, so colour channels are not extra reading capacity on this model.

## Adaptive sizing: pixels in proportion to how hard a token is to guess

Idea, from rate-distortion theory: a reader recovers predictable text from little evidence and needs more evidence for text it cannot predict. So draw ordinary words small and draw digits, codes and identifiers at the size that reads exactly. Digits and capitals have no descenders, so both sizes fit one 9 px line pitch.

Pages are prose with random names, numbers and codes mixed in (about 9% of characters are numbers or codes). Files are in `bench/runs/2026-12-15-adaptive/`, made by `bench/adaptive.py`. One blind run each.

| Encoding | Chars per image token | Chars correct | Numbers and codes correct |
|---|---|---|---|
| All 10 px (the `exact` preset) | 10.3 | 99.98% | 60/61 |
| All 7 px (the `dense` preset) | 14.8 | 99.58% | 78/84 (92.9%) |
| **Words 7 px, hard tokens 10 px, 9 px pitch** (`adaptive`) | 13.4 | 100% | 82/82 |
| Words 6 px, hard tokens 10 px, 8 px pitch | 15.2 | 99.35% | 86/89 (96.6%) |
| Words 5 px, hard tokens 10 px, 8 px pitch | 17.2 | 98.99% | 95/97 (97.9%) |

- The adaptive page carried 30% more text per token than the all-exact page and read back with no errors.
- Below 7 px the reader does not fail visibly. It substitutes a plausible word: "cache" became "export", "Zane" became "Sato", "platform" became "data". Of 19 wrong tokens on the 5 px page, 17 were words or names swapped this way. That is the unsafe kind of error, so `adaptive` stops at 7 px.
- The 10 px control missed 1 of 61 here, so differences of one or two items are inside the noise of a single run.

On real files `pixel render --preset adaptive` gives 4.8x to 5.6x fewer tokens than text (estimated at 3.3 chars per token), against 3.4x to 3.55x for `exact --flow`.

Question test: the pstack README as 2 adaptive pages is 1,989 image tokens. A fresh reader got 9 of 10 lookups right, and flagged the tenth as uncertain: one digit wrong in a 19-digit ID. The earlier `balanced --flow` run (2,379 tokens) also got 9 of 10, with a different miss.

## Negative result: Chinese characters as a denser alphabet

Idea: one Chinese character carries about 11.9 bits when drawn from the 3,755 common characters, against about 6 for a letter or digit. If the model read them as small as Latin text, each image token would carry more.

It does not. Pages of random common characters, Noto Sans SC and WenQuanYi Zen Hei, one blind run each. Files in `bench/runs/2026-12-15-hanzi/`, scored by `bench/hanzi_score.py`.

| Size | Chars per image token | Chars correct |
|---|---|---|
| 14 px | 4.0 | 60.0% |
| 12 px (Noto) | 5.3 | 26.9% |
| 12 px (WenQuanYi) | 5.3 | 26.7% |
| 10 px | 7.8 | 3.1% |
| 9 px | 9.6 | 1.2% |

Even at 14 px the page delivers roughly 25 bits per image token. Latin text at 10 px delivers about 10 characters per token with essentially no errors. Random characters are a harsh test, since real Chinese text can be guessed from context, but the guessing is exactly the silent-substitution failure seen above.
