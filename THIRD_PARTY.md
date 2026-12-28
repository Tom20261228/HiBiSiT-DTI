# Third-party sources and scope

[MIT](LICENSE) covers the contributors' original implementation, evaluation scripts, independent integration code and accompanying technical instructions. [CC BY 4.0](LICENSE-DATA.md) covers the original research materials. Neither grant changes the terms of other people's work.

## Baselines

The following entries record the license evidence for the specific upstream snapshots used by this study. Links identify the authors' own repositories or records. Original baseline programs and generated adaptations are separate local dependencies. Consult their terms before using or distributing them.

| Reference | Evidence at the pinned version |
|---|---|
| [3DICE](https://github.com/austinatose/3DICE/tree/74c53efc922e61b35f028b458cdef27489e0c2aa) | [BSD 3-Clause](https://github.com/austinatose/3DICE/blob/74c53efc922e61b35f028b458cdef27489e0c2aa/LICENSE) |
| [DrugBAN](https://github.com/peizhenbai/DrugBAN/tree/9923f8c99959e00263103ff9ac61ba0eaccc8e02) | [MIT](https://github.com/peizhenbai/DrugBAN/blob/9923f8c99959e00263103ff9ac61ba0eaccc8e02/LICENSE.md) |
| [HyperAttentionDTI](https://zenodo.org/records/5039589) | [CC BY 4.0 in the deposit metadata](https://zenodo.org/records/5039589) |
| [DTIAM](https://github.com/CSUBioGroup/DTIAM/tree/61d68b8148a86b2aea657a3e9d707a491de70ad8) | [Apache License 2.0](https://github.com/CSUBioGroup/DTIAM/blob/61d68b8148a86b2aea657a3e9d707a491de70ad8/LICENSE) |
| [DeepConv-DTI](https://github.com/GIST-CSBL/DeepConv-DTI/tree/527d0fa049caed96b7fcab09151f870c025dddb2) | [GNU GPL version 3 text](https://github.com/GIST-CSBL/DeepConv-DTI/blob/527d0fa049caed96b7fcab09151f870c025dddb2/LICENSE) |
| [DeepDTA-binary](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623) | [No explicit license located at this revision](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623) |
| [NRLMF-inductive](https://github.com/stephenliu0423/PyDTI/tree/96b132d86f5f45e0520b9edbec4a8b87e31db107) | [GNU GPL version 2 text](https://github.com/stephenliu0423/PyDTI/blob/96b132d86f5f45e0520b9edbec4a8b87e31db107/LICENSE) |
| [Komet-inductive](https://github.com/Guichaoua/komet/tree/83dcd0c15d4942e6c85430c89431e94c96027c39) | [MIT](https://github.com/Guichaoua/komet/blob/83dcd0c15d4942e6c85430c89431e94c96027c39/LICENSE) |
| [ConPLex-filtered](https://github.com/samsledje/ConPLex/tree/ccd8c804a76dff41649e58f692293b55c8907129) | [MIT](https://github.com/samsledje/ConPLex/blob/ccd8c804a76dff41649e58f692293b55c8907129/LICENSE) |

The HyperAttentionDTI entry refers to the deposit by Qichang Zhao, Haochen Zhao, Kai Zheng and Jianxin Wang, DOI 10.5281/zenodo.5039589. For DeepDTA, verify applicable permissions with the authors before copying, modifying or redistributing the software. Public access alone does not supply a redistribution license. The GPL entries identify the version of the license text found in the repository. Consult any file-specific notices for applicable version choices.

The [preparation script](baselines/prepare.py) accepts locally supplied, authorized files. It checks the [file fingerprints](docs/baseline_files.csv) and generates the modified modules and corresponding diffs locally. These outputs may contain third-party code. Retain the original notices and follow the relevant terms for each dependency and derivative. Do not treat files in the local runtime or sources directories as MIT-licensed project files. The [adaptation guide](baselines/diff/README.md) records which changes are internal to the study.

## Datasets and dependencies

- KIBA and Davis are credited in the [data guide](docs/DATA.md) with source studies and the matrix distribution. Obtain the inputs from their providers under the applicable terms. The archive indexes a selected cohort and reports model outputs. It does not distribute the original affinity matrices, structures or sequences.
- References in the EGFR evidence table credit external publications, ChEMBL and PubChem. Consult those sources for the terms of their records.
- The [ESM-2 model](https://github.com/facebookresearch/esm), third-party Python packages, upstream feature stores and auxiliary data are separately obtained. Their terms remain with their providers.
