# HiBiSiT-DTI

HiBiSiT-DTI predicts binary drug–target interactions using training history, bidirectional conditional similarity transfer and a selectivity correction. This repository contains a portable model and tools to reproduce the KIBA and Davis analyses. Release candidate 0.1.0-rc4.

## Run the model on a small example

Use a clean Python 3.10–3.12 environment. Run from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -B demo_test.py
python -B model/run.py --demo --output scores.csv
~~~

The test checks 44 ordered predictions from 150 synthetic training pairs. The demo uses deterministic mock embeddings. Use a new output filename for each run. See the [training and prediction guide](docs/MODEL.md) for real inputs and the [input recipe](docs/DATA.md) for the original partitions.

## Reproduce the reported analysis

Extract the matching reproducibility archive. Replace ARCHIVE with the directory containing data, results and SHA256SUMS.

~~~sh
python -B reproduce.py --archive ARCHIVE --output reproduced
~~~

This verifies file integrity, partitions, held-out predictions, stored split checks and EGFR rankings. It reconstructs five-fold summaries, paired comparisons and three SVG figures from archived measurements. Python's standard library suffices. Add --raw and --bootstrap as described in [Data and replay](docs/DATA.md) for outcome-level recomputation and transfer confidence intervals.

## Source map

| Files | Function |
|---|---|
| model/run.py, model/sequence.py, model/kernels.py, model/alignment.py | Label-free query input, sequence encoding and molecular similarities |
| model/history*.py, model/shared.py, model/*evidence.py, model/cd_model.py | Historical evidence, cross-fitting, bidirectional transfer, classification and correction |
| example/ and demo_test.py | Self-contained smoke test |
| from_deepdta.py, match_inputs.py, prepare_inputs.py | Recover the fixed cohort, match entity identities and separate training labels from queries |
| reproduce.py, common.py, verify_data.py, verify_support.py | Run checks and validate archived aggregates |
| replay.py, transfer.py, figures.py | Recompute metrics, comparisons, transfer intervals and plots |

The [baseline registry](docs/BASELINES.md) specifies all nine implementations, adaptations and upstream revisions. The archive provides their fixed test predictions. The [baseline guide](baselines/README.md) covers the nine project runners, [source differences](baselines/diff/README.md), prerequisites and separate scoring. Original author files and feature caches are external inputs. Ancillary analyses replay archived measurements. The frozen measurements remain the numerical reference.

Contact XIWEI TANG <tangxiwei@hnfnu.edu.cn>

## Licensing

The project's original software, including the study's own baseline integration code and technical usage instructions, is released under the [MIT License](LICENSE). Original research data, examples, figures, tables and narrative reports are available under [CC BY 4.0](LICENSE-DATA.md). See [third-party notices](THIRD_PARTY.md) for upstream programs, datasets and weights. The release contains no original upstream model files or patches containing their source context. Generate those patches locally from permitted inputs.
