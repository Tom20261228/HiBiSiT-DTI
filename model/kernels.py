import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator

def protein_kernels(ids, seqs, train, encoder):
    seqs = [seqs[i] for i in ids]
    tri = CountVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False)
    tri.fit([seqs[i] for i in train])
    counts = tri.transform(seqs)
    esm = np.stack([encoder(s) for s in seqs])
    base = .65*cosine_similarity(counts) + .35*cosine_similarity(esm)**4
    return base

def encode(train, query):
    combined = train + query
    drugs = sorted({r["drug_id"] for r in combined})
    targets = sorted({r["protein_id"] for r in combined})
    di = {v: i for i, v in enumerate(drugs)}
    ti = {v: i for i, v in enumerate(targets)}
    pairs = np.array([(di[r["drug_id"]], ti[r["protein_id"]]) for r in combined])
    assert len(combined) == len({r["pair_id"] for r in combined}) == len(np.unique(pairs, axis=0))
    smiles = {r["drug_id"]: r["SMILES"] for r in combined}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(Chem.MolFromSmiles(smiles[d])) for d in drugs]
    chem = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    return pairs[:len(train)], pairs[len(train):], (len(drugs), len(targets)), chem
