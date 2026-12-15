---
name: pixel
description: Read a large text file for fewer input tokens by rendering it as dense image pages, then pull exact lines with the lossless reader. Use when a file is long, you need its gist or structure more than every character, and you can read images.
---

# pixel

A page image costs `ceil(w/28) * ceil(h/28)` tokens whatever is drawn on it. Small text on a page is cheaper than the same text as text. Measured reductions and error rates are in `bench/RESULTS.md`.

## When to use it

- The file is over about 2,000 tokens and you need to understand it, find something in it, or decide which part matters.
- Skip it for short files, for files you will edit, and when you cannot read images.

## Steps

1. Pack once, so exact text is always one command away:
   `pixel pack FILE` writes `FILE.px.png`.
2. Render and read the pages:
   - Prose and docs: `pixel render FILE --preset adaptive` (about 5x; words small, numbers and codes large)
   - Prose where every character must be safe: `pixel render FILE --flow`
   - Code, tables, logs: `pixel render FILE` (columns, line number every 5 lines)
   - Only the gist: add `--preset dense`
   Read each `page-NNN.png` it lists with your image-reading tool.
3. Before you quote, act on, or copy anything exact, fetch it as text:
   - `pixel read FILE.px.png --grep 'PATTERN' -C 2`
   - `pixel read FILE.px.png --lines A:B`

## Rules

- A number, hash, ID, path, version or command read off any page is a lead, not a fact. Before you finish, run `pixel verify YOUR_ANSWER FILE.px.png` and look up everything it lists with `pixel read --grep`. A value that passes can still be from the wrong row or cell, so fetch as text anything that matters. In repeated tests even the `exact` preset misread about 2% of random numbers and codes, and `adaptive` about 5%.
- Pages were only read reliably by the largest model tested. A mid-size model managed `exact` pages but not `adaptive` ones, and a small model could read neither. If you are not sure you can read a page, use `pixel read` instead.
- Never write code or edit a file from a page reading. Fetch the lines as text first.
- In `--flow` pages a pilcrow marks a line break, and neighbouring table rows can blur together. Use column mode when row identity matters.
- Do not attach a `.px.png` for a model to look at. It is storage that only `pixel read` can decode.
- Do not resize, crop or re-encode a page before reading it. The font sizes are the smallest that work.

## Skip coding

`pixel render FILE --skip` first leaves out letters that a small built-in language model can restore, then renders the shorter text. Numbers and codes are always written in full. On three unseen papers this took exact pages from 3.5x to 4.7x fewer tokens than plain text with 36 of 36 figure lookups still correct. Tell the reader that words are abbreviated. Comprehension of abbreviated prose has not been tested, so do not use it where the argument matters more than the figures. `pixel skip FILE --coded` and `pixel unskip` give an exact round trip.
