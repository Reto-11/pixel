import random

import pytest
from PIL import Image

from pixel import optical, wordpx
from pixel.tokens import TIERS, image_tokens


@pytest.mark.parametrize("text", ["", "a", "one two", "  lead\ttab\n\n trail  ", "café 你好 a_b-c: d!", "x\n" * 5000])
def test_word_pixels_round_trip(text):
    assert wordpx.decode(wordpx.encode(text)) == text


def test_one_pixel_per_word():
    im = wordpx.encode("the quick brown fox saw the lazy dog saw the end")
    assert wordpx.word_count(im) == 11
    px = [im.getpixel((i % im.width, i // im.width)) for i in range(wordpx.HEADER, wordpx.HEADER + 11)]
    assert px[5] == px[9] and px[4] == px[8]  # " the" and " saw" repeat as the same colour
    assert len(set(px)) == 9


def test_round_trip_survives_png(tmp_path):
    r = random.Random(1)
    text = " ".join(r.choice(["alpha", "beta", "gamma", "42", "\n", "x_y", "!"]) for _ in range(20000))
    wordpx.encode(text).save(tmp_path / "t.png")
    assert wordpx.decode(Image.open(tmp_path / "t.png")) == text


def test_decode_rejects_other_images():
    with pytest.raises(ValueError):
        wordpx.decode(Image.new("RGB", (8, 8), "white"))


def test_image_token_formula():
    assert image_tokens(28, 28) == 1
    assert image_tokens(29, 28) == 2
    assert image_tokens(1092, 1120) == 1560


@pytest.mark.parametrize("preset", list(optical.PRESETS))
@pytest.mark.parametrize("tier", list(optical.PAGES))
@pytest.mark.parametrize("flow", [False, True])
def test_pages_fit_the_tier_and_cover_every_line(preset, tier, flow):
    text = "\n".join(f"line {i} " + "word " * (i % 40) for i in range(1, 1500))
    pages = optical.render(text, preset, tier, flow=flow)
    edge, cap = TIERS[tier]
    for p in pages:
        assert max(p.image.size) <= edge and p.tokens <= cap
    if not flow:
        assert pages[0].first_line == 1 and pages[-1].last_line == 1499
        assert all(a.last_line <= b.first_line <= a.last_line + 1 for a, b in zip(pages, pages[1:]))


def test_flow_is_denser_than_columns():
    text = "\n".join("short line %d" % i for i in range(400))
    cost = lambda flow: sum(p.tokens for p in optical.render(text, "exact", flow=flow))
    assert cost(True) < cost(False)


def test_index_outline_and_read_on_plain_text(tmp_path, capsys):
    from pixel.cli import main

    (tmp_path / "a.md").write_text("---\ndescription: \"Alpha notes\"\n---\n# One\nx\n## Two\ny 42\n")
    main(["index", str(tmp_path)])
    assert "a.md" in capsys.readouterr().out
    main(["outline", str(tmp_path / "a.md")])
    assert capsys.readouterr().out.splitlines() == ["4:5  # One", "6:8  ## Two"]
    main(["read", str(tmp_path / "a.md"), "--grep", "42"])
    assert capsys.readouterr().out == "7:y 42\n"


def test_adaptive_pages_fit_and_beat_exact_flow_on_prose():
    text = "\n".join("The nightly review of the billing pipeline found that queue depth had drifted to %d again." % i for i in range(300))
    pages = optical.render_adaptive(text)
    assert all(max(p.image.size) <= 1568 and p.tokens <= 1568 for p in pages)
    assert sum(p.tokens for p in pages) < sum(p.tokens for p in optical.render(text, "exact", flow=True))


def test_verify_flags_tokens_absent_from_source(tmp_path, capsys):
    from pixel import calibrate
    from pixel.cli import main
    src = tmp_path / "src.txt"
    src.write_text("Latency settled near 7204 ms on host GC-7000 after retry_cache_ms was raised.\n")
    assert calibrate.missing("7204 ms on GC-7000", src.read_text()) == []
    ans = tmp_path / "ans.txt"
    ans.write_text("Latency was 7294 ms on host GC-7000 (retry_cache_ms).")
    assert main(["verify", str(ans), str(src)]) == 1
    assert "NOT IN SOURCE: 7294" in capsys.readouterr().out
    ans.write_text("Latency was 7204 ms on host GC-7000.")
    assert main(["verify", str(ans), str(src)]) == 0


def test_calibrate_recommends_by_reading_quality(tmp_path):
    from pixel import calibrate
    names = calibrate.make(tmp_path, seed=3)
    assert len(names) == 3
    for n in names:
        truth = (tmp_path / "truth" / f"{n}.txt").read_text()
        (tmp_path / "out" / f"{n}.txt").write_text(truth if n.startswith("exact") else "nothing legible")
    assert calibrate.recommend(calibrate.score(tmp_path)) == "exact"
    for n in names:
        (tmp_path / "out" / f"{n}.txt").write_text("nothing legible")
    assert calibrate.recommend(calibrate.score(tmp_path)) == "text"


def test_skip_code_restores_exactly_with_any_model():
    from pixel import skip
    from pixel.tinylm import TinyLM
    lm = TinyLM(16, 2, 1, 16)
    text = "the cat sat on the mat. the cat sat on the mat. 1,451 cats sat on 3 mats and mask 0x4DA6.\n" * 2
    from pixel.tinylm import ids_of
    lm.train(ids_of(text * 20), steps=400, batch=16, log=lambda s: None)
    text = "the cow sat on the moon. the cap set on a mast. then 1,451 cats ate 3 maps and retry_cat_ms was 0x4DA6.\n"  # unseen: guesses go wrong too
    seen = set()
    for tau, lead in ((0.1, 0), (0.3, 0), (0.5, 1), (0.9, 2)):
        c = skip.encode(text, lm, tau, lead)
        assert skip.decode(c.coded, lm, tau, lead) == text
        seen.add((c.skipped > 0, c.escapes > 0))
        assert [ch for ch in c.display if ch.isdigit()] == [ch for ch in text if ch.isdigit()]
    assert (True, True) in seen  # the test really exercised skipped characters and marked wrong guesses


def test_tinylm_gradients_match_numeric():
    import numpy as np
    from pixel.tinylm import TinyLM
    lm, rng = TinyLM(16, 2, 2, 8, dtype=np.float64), np.random.default_rng(1)
    x, y = rng.integers(0, lm.V, (2, 8)), rng.integers(0, lm.V, (2, 8))
    _, g = lm.loss_and_grads(x, y)
    for k in ("tok", "0.q", "1.w1", "out", "0.ln1_g"):
        i = tuple(rng.integers(0, n) for n in lm.p[k].shape)
        old = lm.p[k][i]
        lm.p[k][i] = old + 1e-5; up, _ = lm.loss_and_grads(x, y)
        lm.p[k][i] = old - 1e-5; down, _ = lm.loss_and_grads(x, y)
        lm.p[k][i] = old
        assert abs((up - down) / 2e-5 - g[k][i]) < 1e-6


def test_grouped_gradients_match_numeric():
    import numpy as np
    from pixel.tinylm import TinyLM
    lm, rng = TinyLM(16, 2, 2, 8, dtype=np.float64, groups=2), np.random.default_rng(1)
    x, y = rng.integers(0, lm.V, (2, 8)), rng.integers(0, lm.V, (2, 8))
    _, g = lm.loss_and_grads(x, y)
    for k in ("tok", "0.q", "1.w1", "out", "0.ln1_g", "lnf_b"):
        i = tuple(rng.integers(0, n) for n in lm.p[k].shape)
        old = lm.p[k][i]
        lm.p[k][i] = old + 1e-5; up, _ = lm.loss_and_grads(x, y)
        lm.p[k][i] = old - 1e-5; down, _ = lm.loss_and_grads(x, y)
        lm.p[k][i] = old
        assert abs((up - down) / 2e-5 - g[k][i]) < 1e-6


def test_nested_model_equals_weighted_sum_of_small_models():
    import numpy as np
    from pixel.nest import nest
    from pixel.tinylm import TinyLM
    small = [TinyLM(16, 2, 2, 8, seed=s, dtype=np.float64) for s in (1, 2, 3)]
    for m in small:  # move the normalisation weights off their starting values
        for k in m.p:
            if "ln" in k:
                m.p[k] = m.p[k] + np.random.default_rng(len(k)).normal(0, 0.3, m.p[k].shape)
    big = nest(small, [0.5, 0.3, 0.2])
    assert (big.D, big.H, big.G) == (48, 6, 3)
    x = np.random.default_rng(0).integers(0, big.V, (3, 8))
    want = sum(w * m.forward(x)[0] for w, m in zip([0.5, 0.3, 0.2], small))
    assert np.abs(big.forward(x)[0] - want).max() < 1e-12
