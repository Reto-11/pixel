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


## Replication study (2026-12-15)

Everything above this line came from one run per condition on one model. This section repeats the work. Scripts: `bench/study.py` (blind transcription of one full 560x560 page, 400 image tokens, made by the shipped renderer) and `bench/quality.py`. Raw pages, truths and transcriptions are in `bench/runs/2026-12-15-study/`. The older one-off scripts moved to `bench/archive/` and still carry scratch-folder paths.

### Repeated runs, largest model

Each run is a fresh page with new random names, numbers and codes, read by a fresh session.

| preset | runs | chars per image token | characters correct, mean (worst run) | numbers and codes correct | per run |
|---|---|---|---|---|---|
| exact + flow (10 px) | 5 | 11.4 | 99.96% (99.91%) | 320/326 = 98.2% | 65/67, 68/68, 61/63, 64/64, 62/64 |
| adaptive (7 px words, 10 px hard tokens) | 5 | 18.9 | 99.83% (99.71%) | 533/564 = 94.5% | 112/114, 105/113, 105/116, 102/107, 109/114 |
| dense + flow (7 px) | 3 | 22.8 | 99.12% (98.97%) | 270/397 = 68.0% | 87/130, 88/130, 95/137 |

What changed against the single runs:

- The 10 px size is not exact. The first run scored 166/166. Over five more runs two were perfect and three had one to three wrong digits or letters. Typical errors: `7204` read as `7294`, `GC-7000` as `CC-7000`.
- Adaptive sizing does not keep hard tokens as safe as the uniform 10 px page. The first run scored 82/82. Over five runs it averaged 94.5%, against 98.2% for uniform 10 px, although the hard tokens are drawn at the same size in both. The likely cause is the tighter 9 px line pitch and the denser page, but that was not isolated. Of 42 wrong words, 31 were hard tokens and 11 were ordinary words.
- Adaptive is still far better than uniform 7 px on numbers (94.5% against 68.0%) for 17% fewer characters per token, so the idea has an effect. It is a trade, not a free gain.
- Errors are single wrong digits with no visible sign of doubt, which is the dangerous kind.

### Other models

Two pages per preset per model, same script. Model tiers are named by family size, since the session cannot verify exact versions.

| model tier | exact: characters, numbers and codes | adaptive: characters, numbers and codes |
|---|---|---|
| largest (above) | 99.96%, 98.2% | 99.83%, 94.5% |
| second | 99.82%, 131/135 = 97.0% | 99.51%, 206/227 = 90.7% |
| mid | 99.64%, 126/135 = 93.3% | 58.4%, 117/227 = 51.5% (one page mostly abandoned) |
| small | 51.6%, 50/135 = 37.0% | 22.0%, 36/227 = 15.9% |

The method depends on the reader. The small model said outright that most of the page was illegible. Sample sizes are tiny (two pages each), so treat the lower rows as direction, not measurement.

### Standard benchmark: QuALITY

Four articles from the QuALITY dev set (v1.0.1, htmlstripped), ten questions each, answered by fresh sessions of the largest model. Article text and page images are not committed because some sources are not freely redistributable. `bench/quality.py make` rebuilds them from the public dev file with seed 7.

| condition | correct | input tokens for the articles | saving |
|---|---|---|---|
| plain text | 40/40 | 22,584 (estimated at 3.3 chars per token) | 1x |
| exact + flow pages | 40/40 | 6,435 | 3.51x |
| adaptive pages | 40/40 | 3,861 | 5.85x |
| no article at all (control) | 37/40 | 0 | |

The control makes this result nearly worthless as evidence. The model answers 37 of 40 questions without seeing the article, so the benchmark is either memorised or guessable from the options, and a perfect score with pages shows only that pages did not make things worse. A valid comprehension test needs documents written after the model's training cutoff and questions with unguessable answers. That has not been done.

### Reading of the related papers

Ten papers were read in full or in the relevant parts (Glyph, DeepSeek-OCR critiques, VTCBench, VIST, Jenq et al., FocusVTC, LensVLM, the measure transport paper, the decode-aware cost paper, the autoencoding critique).

- Per-token sizing by guessability with no query: not found in any of them. Nearest are Jenq et al. (font size per chunk, driven by a query and a reranker), AGAR as described by FocusVTC (enlarges spans picked by attention in a second pass; not read directly), and VIST (treats rare tokens as important, but only in a training loss).
- Shared line pitch for two sizes: not found.
- Legibility against font size on random text: already done. FocusVTC sweeps 15 fonts at 8 sizes on random strings for an open model and reports that CER at 5 pt is about 2% on natural text against about 65% on random text. Only the choice of a closed model is new here.
- Silent substitution of plausible words: partly known. The "Linguistic Crutch" paper documents the same behaviour for DeepSeek-OCR.
- Skim a page, then fetch exact text: already done at page level by LensVLM, including a prompt-only version on a frozen commercial model.
- The saving itself is disputed. The decode-aware cost paper finds only 1.1x to 2x input saving on general models once accuracy is protected, and finds that reasoning models think 1.5x to 3.5x longer when reading images, which can cancel the saving. This project has measured input tokens only. Output and thinking tokens were never measured, and they cost five times as much per token.
- Colour interlacing and Chinese characters as a dense alphabet: no paper tests either. They remain small negative results.


## Fixes tried (2026-12-16)

Three fixes for the problems above: `pixel verify`, `pixel calibrate`, and a quiz on documents the model has not seen.

### pixel verify

`pixel verify ANSWER SOURCE` lists every number, code and identifier in what the model wrote that occurs nowhere in the source text. It costs no input tokens. On the random-page transcriptions above it would catch 27 of 31 misreads on adaptive pages, 5 of 6 on exact pages and 122 of 127 on dense pages for the largest model. The few it misses are misreads that happen to match another token on the page.

### pixel calibrate

`pixel calibrate make DIR` writes one known random page per preset. A fresh session of the model under test transcribes each. `pixel calibrate score DIR` reports accuracy and recommends the densest preset that reads at least 90% of numbers and codes and 98% of words, or plain text. Run on the existing transcriptions it recommends adaptive for the two largest tiers, exact for the mid tier and text for the small tier. The thresholds are a judgement, not a measurement.

### Quiz on unseen documents

Three 22,000-character excerpts of papers published after the model's training cutoff (two) or just before it (one), 12 questions each, written by a separate session, each answered by one exact figure that appears verbatim in the excerpt. Readers of pages answered by eye first, then ran `pixel verify` and could search the source for flagged answers only. The verify step tokens are the characters those commands printed, at 3.3 per token. One run per cell. Script: `bench/fresh.py`. The excerpts and pages are not committed.

```
condition   read only  after verify  page or text tokens  verify step tokens  saving
none            2/36          2/36                     0                   0        
text           36/36         36/36                 19716                   0   1.00x
exact          36/36         36/36                  5655                 175   3.38x
adaptive       32/36         34/36                  3510                 793   4.58x
dense          20/36         27/36                  2925                4313   2.72x
```

- The control works this time: 2 of 36 without the document.
- Exact pages matched plain text, 36 of 36, for 3.4x fewer input tokens. Nothing needed correcting.
- Adaptive pages read 32 of 36 and reached 34 of 36 after verify, for 4.6x fewer tokens after paying for the lookups. One remaining miss was a value from the wrong table cell, which exists in the source so verify cannot see it. The other was flagged but the reader did not find the right value in its two allowed searches.
- Dense pages are not rescued. They read 20 of 36, and verify lifted that to 27 of 36 while costing more in lookups than the page itself, leaving 2.7x. These documents are full of tables, so a misread is often another real number from the same table, and a presence check passes it. The 98% catch rate on synthetic pages does not carry over to number-dense documents.
- Verify also flagged the two-digit question labels in the answer files, an artefact of the quiz format that readers ignored.

Conclusion: verify is a cheap safety net that helps most where misreads are few and isolated. It does not make very small text usable, and it cannot catch a correct number read from the wrong place.

### Surprise from a small language model as the sizing signal

`bench/surprisal.py` trains the numpy transformer in `demo/tiny_transformer.py` (about 110,000 weights at this size, 2,500 steps, about four minutes on a CPU) on the pstack markdown, then asks how well each word's surprise predicts whether the vision model misread it. AUC is the chance that a misread word scores higher than a correctly read one. 0.5 is useless, 1.0 is perfect.

| pages | words | misread | surprise from the small model | the current regex |
|---|---|---|---|---|
| largest model, dense | 4,683 | 144 | 0.929 | 0.908 |
| largest model, adaptive | 6,499 | 42 | 0.933 | 0.824 |
| second model, adaptive | 2,595 | 33 | 0.882 | 0.774 |

The small model beats the regex in all three. The dense row is the fair comparison, because on adaptive pages the regex's own picks were already drawn larger. The gain there is small. What the model adds is words the regex cannot see: the misread ordinary words on dense pages were mostly invented names (Mavrel, Ilyane, Yarrow), and those sit at the 85th percentile of surprise among non-flagged words. The score is summed over a word's characters, so part of it is word length. This is one training run on synthetic test pages, and sizing by surprise has not been rendered or read back.

### Pages sized by surprise, read back

`bench/surprise_pages.py` renders three versions of a full 400-token page and has each read blind by the largest model, three fresh pages per version. "Surprise" draws the same number of tokens large as the rule does, chosen by surprise per character. "Union" keeps the rule's tokens and adds the most surprising other words.

| version | chars per token | numbers and codes wrong | names and weekdays wrong | other words wrong | all wrong |
|---|---|---|---|---|---|
| rule (shipped) | 18.9 | 25 of 365 | 3 of 266 | 4 of 3,235 | 32 |
| surprise | 18.9 | 23 of 365 | 2 of 266 | 0 of 3,235 | 25 |
| union | 18.5 | 17 of 356 | 2 of 260 | 3 of 3,168 | 22 |

No version is clearly better. The differences are a handful of words across three pages each, which is inside the run-to-run spread seen in the replication study. Two things are worth noting. Surprise sizing moved about a fifth of the rule's tokens down to the small size (mostly underscore identifiers made of ordinary words) and gave the space to names and weekdays, and accuracy did not fall. And the errors that remain in every version are digits and codes that are already drawn at the large size, so choosing which tokens to enlarge is no longer the limit. The limit is that 10 px digits on a 9 px line pitch are misread a few percent of the time. The surprise signal is not adopted in the shipped renderer.
