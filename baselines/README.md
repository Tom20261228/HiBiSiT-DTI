# Running the nine baseline adapters

Use the [version registry](../baseline_sources.csv) and the [adaptation notes](../docs/BASELINES.md) together. This directory provides project integration code and a deterministic source preparation step. Original author projects, third-party model weights and large feature stores are separate inputs. All commands below run from the repository root or from the archive's code directory.

## 1. Choose a task

To check the published numbers, follow [the replay guide](../docs/DATA.md). Replaying all 270 baseline fold results from held-out scores and the two source Y files needs no training dependencies. To fit a model, prepare the benchmark with from_deepdta.py and match_inputs.py as described there. Use the benchmark produced by these scripts, with local integer row keys. Do not use a random split or feed test outcomes to a trainer.

## 2. Prepare the required author files

Review the [third-party terms](../THIRD_PARTY.md) first. Place authorized, unmodified files from the linked revisions under a local sources directory. The first directory column below is case sensitive. Preserve source bytes, including line endings. [The checksum table](../docs/baseline_files.csv) gives every expected file. Strip the leading rerun6/upstream/ or retained3/sources/ from each original path to obtain the path relative to sources. For the Zenodo deposit, place the three named Python files directly in sources/HyperAttentionDTI. The project does not need the complete upstream histories.

| Method argument | Directory in sources | Project runner | Extra inputs in runtime/features |
|---|---|---|---|
| 3DICE | 3DICE | [retained.py](retained.py) | 3DICE/drugs and 3DICE/proteins, per-entity .pt embeddings |
| DrugBAN | DrugBAN | [retained.py](retained.py) | DrugBAN/drugs DGL .bin graphs and DrugBAN/proteins integer .npy arrays |
| HyperAttentionDTI | HyperAttentionDTI | [retained.py](retained.py) | None |
| DTIAM | DTIAM | [tabular6.py](tabular6.py) | DTIAM/drugs and DTIAM/proteins, upstream embedding vectors as .npy |
| DeepConv-DTI | DeepConv-DTI | [neural6.py](neural6.py) | None |
| DeepDTA-binary | DeepDTA | [neural6.py](neural6.py) | None |
| NRLMF-inductive | PyDTI | [matrix6.py](matrix6.py) | Local alignments are computed from sequences and cached |
| Komet-inductive | komet | [matrix6.py](matrix6.py) | komet/kiba_v1_la.npz or komet/davis_v1_la.npz, original local alignment kernel |
| ConPLex-filtered | ConPLex | [contrast6.py](contrast6.py) | ConPLex screened chemistry, indices, triples and protein features |

Example for one method, using Python 3.10 or 3.12 without optimization. Replace ARCHIVE with the extracted archive root. Use absolute paths or paths relative to your current directory.

~~~sh
python -B baselines/prepare.py --sources sources --runtime runtime --method NRLMF-inductive
python -B baselines/train.py NRLMF-inductive Davis cold_drug 1 --archive ARCHIVE --benchmark benchmark --runtime runtime --check
~~~

For the complete set, omit --method when preparing sources. The preparation script verifies 21 original files, reconstructs seven modules, generates the [differences](diff/README.md) locally under runtime/diff and checks their archived SHA-256 values and verifies the module hashes. Four methods use unedited upstream files. Generated files stay in runtime. The split check verifies the source files, entity keys, fold order and cold-entity boundary. It does not load feature caches or test accelerator availability.

## 3. Fit one method and score it separately

~~~sh
python -B baselines/train.py NRLMF-inductive Davis cold_drug 1 --archive ARCHIVE --benchmark benchmark --runtime runtime --output runs/nrlmf_davis_cd1
python -B baselines/evaluate.py runs/nrlmf_davis_cd1 --archive ARCHIVE --benchmark benchmark
~~~

Use an unused output directory per method and fold. Substitute the exact method argument from the table, KIBA or Davis, random_pair, cold_drug or cold_protein, and an integer from 1 to 5. The training entry point restores original cache keys and keeps train, validation and test partitions separate. Only the first two frames have a Y column. Legacy batching uses dummy labels for unlabeled query tensors. The selected model is recorded before scoring. The output contains predictions.csv and sealed.json. Evaluation checks the prediction digest and test order, then reports AP, trapezoidal AUPR and AUROC. Komet scores are margins. Threshold-based results for the original experiments are covered by the archive replay.

## 4. Environment and feature requirements

Use separate environments. The main project's requirements.txt covers its own example only. These are the experiment reference versions, not a single combined environment.

- NRLMF, Komet, ConPLex and retained networks used NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, SciPy 1.13.1 and RDKit 2024.3.6 on Python 3.10. Use Biopython 1.84 for NRLMF. Komet needs PyTorch and psutil. Neural adapters use PyTorch 2.3.1 with CUDA. For 3DICE install yacs and torch-geometric. DrugBAN needs yacs, DGL and DGLLife compatible with PyTorch.
- DeepConv-DTI and DeepDTA use Python 3.10, TensorFlow 2.15.1 with GPU support, Keras 2.15.0, h5py 3.16.0 and the same NumPy, pandas, scikit-learn and RDKit pins. Training requires a visible GPU.
- DTIAM uses Python 3.9, AutoGluon Tabular 0.5.2, pandas 1.4.4, NumPy 1.22.4, scikit-learn 1.0.2 and SciPy 1.7.3. Generate the matched benchmark in the main environment first.

For 3DICE, DrugBAN and DTIAM, feature filenames use D_ or P_ followed by the first 20 hexadecimal characters of SHA-256 of the exact curated SMILES or protein sequence, respectively. The entity digest tables in the archive provide those keys. Use the corresponding upstream feature pipeline. Komet requires the original kernel with gram and sha arrays in sorted unique protein order. [matrix6.py](matrix6.py) lists the accepted digests. ConPLex requires chemistry.npz (bits, triples), chemistry.json, indices.json, embeddings.json and features/*.npy. [contrast6.py](contrast6.py) checks the screened auxiliary indices and vector shapes. These five methods need external feature artifacts for refitting. There is no fallback to unfiltered auxiliary pairs or substitute features.

The portable runners replace machine-specific scheduling and file paths. The [retained settings](retained.json) come from all 30 study protocols. All use seed 20260912. The other six methods retain the archived fitting logic with local entry points. Numerical replay of existing results and new model training are separate operations. Full retraining with these portable runners has not been verified.
