# Model and reproduction guide

## Inputs and outputs

Use UTF-8 CSV. Each input must contain exactly pair_id, drug_id, protein_id, SMILES and Protein. Add Y only to the training table, using 0 or 1. Provide pre-curated canonical entity identifiers, valid RDKit structures and uppercase amino-acid sequences. Different identifiers must not alias a molecule or sequence. Curate duplicates before use. Use a consistent identity map across all partitions. Repeated pair IDs or repeated drug–protein ID pairs are rejected. Labels are not accepted in queries. The small example illustrates the schema. Use sufficiently dense training data for four outer and three nested stratified folds with valid single-endpoint masks.

The only output columns are pair_id and score, in query order. Each invocation fits one classifier. Use the frozen fold exports for numerical reproduction of the reported results.

## Model command

- --demo selects the built-in synthetic tables and deterministic mock embeddings. Omit it for the ESM-2 pipeline.
- --train and --queries specify the labeled and unlabeled tables. Both are required without --demo.
- --weights specifies the local file for esm2_t30_150M_UR50D. Only used without --demo.
- --output is required and must be a new file in an existing directory.
- --cache defaults to cache/ in the current directory. It stores sequence vectors and a SQLite local-alignment cache. Use a trusted writable directory. Cache keys refer to molecular inputs, not interaction labels.
- --sparse enables the optional sparse implementation for projection and response features. Omit for KIBA and Davis. The remaining matrices are still dense. Set appropriate memory limits before a full-scale run.

The optional adapter accepts five positional arguments. They are the benchmark directory, dataset (KIBA or Davis), regime (random_pair, cold_drug or cold_protein), existing fold number (1 through 5) and new output directory. It reads the archived order and omits validation rows and query labels. For example

```sh
python -B prepare_inputs.py ../benchmark Davis cold_drug 1 inputs
python -B model/run.py --train inputs/train.csv --queries inputs/queries.csv --weights esm2_t30_150M_UR50D.pt --output new_scores.csv
```

## Frozen design

Morgan radius 2, 2048 bits, Tanimoto similarity. Protein similarity combines training-vocabulary trigram cosine (weight 0.65) and fourth-power ESM-2 cosine (weight 0.35). The encoder averages layer 30 over residues, with chunks up to 1022 residues. Selectivity uses local BLOSUM62 alignment, gap open −11 and extension −1. Statistics derived from interactions are built from the current reference fold only. Missing interactions remain missing.

The initial model uses 17 history descriptors, two counts and four transfer estimates. Each direction uses ridge regularization 0.5 and similarity exponent 6. Within a training partition, four-fold cross-fitting creates ordinary views and masks one endpoint type at a time. Three nested folds generate correction offsets. Seed 20260912. The histogram gradient booster uses 160 iterations, 15 leaves, rate 0.06, L2 penalty 4 and no early stopping. The correction uses 96 regression trees with at most 12 leaves, at least 40 samples per leaf and rate 0.055. Unseen drugs bypass this correction.

## Validation scope

The portable modules extract the CD0 computation and remove project-specific paths, scheduler hooks and unused model families. The source hashes refer to inputs of that extraction. On the original project environment both synthetic demo paths produced 44 identical score rows. A separate example using the authentic ESM-2 weights also produced 44 scores. These checks use synthetic labels. Full-size equivalence of newly refitted portable models has not been tested.

The original project used Python 3.10.14, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.2, RDKit 2024.3.6, Biopython 1.84, fair-esm 2.0.0 and torch 2.3.1+cu121. The portable example supports CPU execution. Backend and package differences can change newly trained tree ensembles.
