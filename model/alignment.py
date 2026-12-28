"""Normalized local protein similarity with no interaction labels or fitted corpus."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sqlite3
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices


@lru_cache(maxsize=1)
def local_aligner():
    a = PairwiseAligner(mode="local")
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score = -11, -1
    return a


def alignment_kernel(seqs, cache):
    aligner = local_aligner()
    alphabet = set(aligner.substitution_matrix.alphabet)
    seqs = ["".join(c if c in alphabet else "X" for c in s.upper()) for s in seqs]
    digest = [sha256(s.encode("ascii")).hexdigest() for s in seqs]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache/"blosum62_local_open11_extend1_v1.sqlite",timeout=120)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS scores (a TEXT,b TEXT,value REAL,PRIMARY KEY(a,b))")
        raw = np.empty((len(seqs),len(seqs)))
        for i,s in enumerate(seqs):
            # Store each symmetric pair once, independent of query order or training split.
            prior = dict(db.execute("SELECT b,value FROM scores WHERE a=?", (digest[i],)))
            prior.update(db.execute("SELECT a,value FROM scores WHERE b=?", (digest[i],)))
            new = []
            for j in range(i+1):
                value = prior.get(digest[j])
                if value is None:
                    value = aligner.score(s,seqs[j])
                    new.append((*sorted((digest[i],digest[j])),value))
                raw[i,j] = raw[j,i] = value
            if new:
                with db:
                    db.executemany("INSERT OR IGNORE INTO scores VALUES (?,?,?)",new)
        diag = np.sqrt(raw.diagonal().clip(min=1.))
        return np.clip(raw/diag[:,None]/diag[None,:], 0., 1.)
    finally:
        db.close()
