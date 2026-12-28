"""Mean-pooled, sequence-only ESM-2 features. No interaction labels enter this API."""
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np


class SequenceEncoder:
    def __init__(self, weights, cache):
        self.weights = Path(weights)
        checksum = hashlib.sha256()
        with self.weights.open("rb") as src:
            for block in iter(lambda: src.read(1 << 20), b""):
                checksum.update(block)
        self.cache = Path(cache) / ("esm2_t30_mean_chunk1022_" + checksum.hexdigest())
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None

    def __call__(self, sequence):
        seq = "".join(sequence.upper().split())
        if not seq or not seq.isalpha() or not seq.isascii():
            raise ValueError("Expected a nonempty protein sequence")
        dest = self.cache / (hashlib.sha256(seq.encode()).hexdigest() + ".npy")
        if dest.exists():
            vec = np.load(dest, allow_pickle=False)
            if vec.shape != (640,) or not np.isfinite(vec).all():
                raise ValueError(f"Invalid ESM cache entry {dest}")
            return vec
        import torch
        import esm
        if self.model is None:
            data = torch.load(self.weights, map_location="cpu", weights_only=False)
            model, alphabet = esm.pretrained.load_model_and_alphabet_core(
                "esm2_t30_150M_UR50D", data, regression_data=None)
            self.model = model.eval()
            self.batch = alphabet.get_batch_converter()
        seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYX" else "X" for c in seq)
        total = np.zeros(640, dtype=np.float64)
        with torch.inference_mode():
            for offset in range(0, len(seq), 1022):
                chunk = seq[offset:offset + 1022]
                _, _, tokens = self.batch([("protein", chunk)])
                result = self.model(tokens, repr_layers=[30])
                total += result["representations"][30][0, 1:1+len(chunk)].sum(0).numpy()
        vec = total / len(seq)
        if not np.isfinite(vec).all() or np.linalg.norm(vec) == 0:
            raise ValueError("Invalid ESM representation")
        with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as temp:
            np.save(temp, vec)
        os.replace(temp.name, dest)
        return vec
