# Data and replay

## Source files

Use the original bytes from [KIBA](https://github.com/hkmztrk/DeepDTA/tree/master/data/kiba) and [Davis](https://github.com/hkmztrk/DeepDTA/tree/master/data/davis). See the [KIBA study](https://doi.org/10.1021/ci400709d) and the [Davis study](https://doi.org/10.1038/nbt.1990). Preserve filenames and line endings. The archive's data/input_files.json lists exact SHA-256 digests and matrix dimensions. Raw molecules, sequences, affinity matrices and pretrained weights are obtained separately.

Place Y, ligands_iso.txt and proteins.txt in raw/KIBA/ and raw/Davis/. The following command needs only the two Y files. Replace ARCHIVE with the location of the extracted archive. Run from the code directory.

~~~sh
python -m pip install numpy==1.26.4
python -B reproduce.py --archive ARCHIVE --raw raw --bootstrap --output reproduced
~~~

The reader verifies each input digest and extracts numeric bytes without executing pickle instructions. The archived source_rows.csv.gz maps each retained pair to zero-based ligand and protein positions. Use the recorded cohort rather than rebuilding the experimental universe from all finite values. KIBA scores of at least 12.1 are positive. Davis Kd values at or below 1,000 nM are positive and values at or above 10,000 nM are negative. The intermediate range is excluded. AP uses recall increments and AUPR uses trapezoidal integration. Tied scores enter together. Thresholded metrics use the archived fold thresholds.

## Refit HiBiSiT-DTI on an existing split

Install requirements-esm.txt and obtain the [ESM-2 checkpoint](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt). The runner checks SHA-256 881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62 before loading. Run the commands below from the archive's code directory. For a separate GitHub checkout, first set the HIBISIT_ARCHIVE environment variable to the absolute extracted archive directory. Use fresh paths for generated files.

~~~sh
python -m pip install -r requirements-esm.txt
python -B from_deepdta.py Davis raw/Davis Davis.csv
python -B match_inputs.py Davis Davis.csv benchmark
python -B prepare_inputs.py benchmark Davis cold_drug 1 inputs
python -B model/run.py --train inputs/train.csv --queries inputs/queries.csv --weights esm2_t30_150M_UR50D.pt --output scores.csv
~~~

The first step after installation checks molecular identity against stored digests, including parent standardization and neutralization. The second matches the curated rows to the original numbering. Do these once per dataset. Choose KIBA or Davis, random_pair, cold_drug or cold_protein and a fold number 1–5. Preparation writes labeled training pairs and unlabeled test queries only. Validation rows stay separate. Fit exclusively on train.csv. The archived fold scores are evaluation references and never model features. See [model settings](MODEL.md).

## Scope of validation

Both datasets informed development. Cross-dataset validation is retrospective. For each direction the model was fit on the source dataset. Replay checks presence or absence of exact entities and support counts on the recorded destination subset. The selection files document additional chemistry, sequence and accession filters. Replay does not rerun those filters. The optional bootstrap samples the cold entity with replacement 2,000 times per group (seed 20260912) and reports the 2.5th and 97.5th percentiles of valid draws.
