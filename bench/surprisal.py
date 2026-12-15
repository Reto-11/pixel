"""Does a small language model's surprise predict which words a vision model misreads?

    python3 bench/surprisal.py 2500

Trains demo/tiny_transformer.py on the markdown in /home/user/pstack, then scores the words of the
replication study pages. One-off experiment with fixed paths.
"""
import sys, glob, difflib, string, pickle
import numpy as np
sys.path.insert(0, '/home/user/pixel'); sys.path.insert(0, '/home/user/pixel/demo')
import tiny_transformer as tt
from pixel import optical
from pathlib import Path

CACHE = Path(__file__).parent / "runs" / "surprisal-weights.npz"
ok = set(string.printable) - set("\t\r\x0b\x0c")
tt.chars = sorted(ok); tt.V = len(tt.chars); tt.to_id = {c: i for i, c in enumerate(tt.chars)}
tt.T, tt.D = 48, 64
p = {}


def load(steps=2500):
    """Train on the pstack markdown, or reuse the weights from the last run."""
    if CACHE.exists():
        p.update(np.load(CACHE))
        return
    files = sorted(glob.glob('/home/user/pstack/**/*.md', recursive=True))
    text = "\n".join(open(f, errors='replace').read() for f in files)
    text = "".join(c if c in ok else "?" for c in text)
    data = np.array([tt.to_id[c] for c in text])
    tt.make_stream = lambda: data
    print(len(files), 'files', len(text), 'chars')
    p.update(tt.init())
    tt.train(p, steps=steps, batch=48)
    np.savez(CACHE, **p)


def surprisal(s):
    s = "".join(c if c in ok else "?" for c in s)
    ids = np.array([tt.to_id[c] for c in "\n" + s])
    out = np.zeros(len(s)); T = tt.T
    starts = list(range(0, len(ids) - 1, T // 2))
    for b in range(0, len(starts), 128):
        ch = starts[b:b + 128]
        X = np.zeros((len(ch), T), int); L = []
        for r, st in enumerate(ch):
            w = ids[st:st + T]; X[r, :len(w)] = w; L.append(len(w))
        lg, _ = tt.forward(p, X)
        lg = lg - lg.max(-1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
        for r, st in enumerate(ch):
            lo = 0 if st == 0 else T // 2 - 1
            for j in range(lo, L[r] - 1 if st + T < len(ids) else L[r] - 1):
                if st + j + 1 < len(ids): out[st + j] = -lp[r, j, ids[st + j + 1]]
    return out

def auc(score, y):
    score, y = np.array(score), np.array(y); pos, neg = score[y == 1], score[y == 0]
    return (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()


def main():
    load(int(sys.argv[1]) if len(sys.argv) > 1 else 2500)
    R = Path('/home/user/pixel/bench/runs/2026-12-15-study')
    for m, c in (('fable', 'dense'), ('fable', 'adaptive'), ('opus', 'adaptive')):
        S, H, Y, W = [], [], [], []
        for t in sorted((R / m / 'truth').glob(c + '-*.txt')):
            T_ = " ".join(t.read_text().split()); G = (R / m / 'out' / t.name).read_text().replace(optical.NEWLINE, ' ').split()
            s = surprisal(T_); tw = T_.split(); pos = 0; right = [0] * len(tw)
            for b in difflib.SequenceMatcher(None, tw, G, autojunk=False).get_matching_blocks():
                for i in range(b.a, b.a + b.size): right[i] = 1
            for i, w in enumerate(tw):
                a = T_.index(w, pos); pos = a + len(w)
                S.append(s[a:pos].sum()); H.append(1 if optical.HARD.search(w) else 0); Y.append(1 - right[i]); W.append(w)
        print(m, c, 'words', len(Y), 'misread', sum(Y), 'AUC surprisal %.3f' % auc(S, Y), 'AUC regex %.3f' % auc(H, Y))
        if c == 'dense':
            easy = [(S[i], W[i]) for i in range(len(W)) if not H[i]]
            easy.sort(); print('  lowest surprisal words:', [w for _, w in easy[:8]], ' highest among non-hard:', sorted({w for _, w in easy[-40:]})[:10])
            miss = [i for i in range(len(W)) if Y[i] and not H[i]]
            ranks = np.argsort(np.argsort([S[i] for i in range(len(W)) if not H[i]])) / max(1, sum(1 - h for h in H))
            nh = [i for i in range(len(W)) if not H[i]]
            print('  misread ordinary words:', sorted({W[i] for i in miss}), 'mean surprisal rank %.2f' % np.mean([ranks[nh.index(i)] for i in miss]))


if __name__ == "__main__":
    main()
