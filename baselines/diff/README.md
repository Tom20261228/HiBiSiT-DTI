# How to read the differences

[prepare.py](../prepare.py) generates seven unified diffs from the exact authorized upstream inputs and places them in the local runtime/diff directory. The [patch manifest](patches.json) records their original SHA-256 values. Generation fails if any difference or module diverges from the study version. Patch headers refer to whole files or extracted definitions. Run the preparation script for the correct extraction steps. See the [third-party terms](../../THIRD_PARTY.md) before using the resulting files.

| Method | Original selection | Change or project integration |
|---|---|---|
| DeepConv-DTI | DeepConvDTI.py | Legacy Adam and eager initialization (`DeepConvDTI.py.diff`) |
| DeepDTA-binary | build_combined_categorical in run_experiments.py and full datahelper.py | Binary output and objective (`deepdta.py.diff`), import cleanup (`datahelper.py.diff`) |
| DTIAM | TabularPredictor block of training_validation.py | Explicit validation and resource controls (`dtifit.py.diff`). The pack function is unchanged. |
| NRLMF-inductive | PyDTI/nrlmf.py | Python compatibility and observation mask (`nrlmf.py.diff`) |
| ConPLex-filtered | Class block starting at Cosine and ending before SimpleCoembeddingSigmoid, plus step and contrastive_step | Model imports (`coembed.py.diff`), training imports (`steps.py.diff`). Auxiliary screening is part of the input design. |
| DrugBAN | Original model, loss and configuration | [Batching change](DrugBAN-batching.diff) compares the two project batch functions. Domain adaptation is disabled in the wrapper. |
| 3DICE | Original model, configuration and collate_fn | [ThreeDICEAdapter](../retained.py) loads per-entity embeddings, batches pairs and scores the positive class. |
| HyperAttentionDTI | Original AttentionDTI, character maps and hyperparameters | [HyperAttentionDTIAdapter](../retained.py) handles class weighting, sequence limits and cyclic scheduling. |
| Komet-inductive | Original Morgan_FP, Nystrom_X_cn and SVM_bfgs | [komet](../matrix6.py) restricts landmarks and projection fitting to the training prefix. |

The last four methods use the original upstream modules without edits. The DrugBAN difference is internal to the study runner. Their project wrappers document the behavioral differences. The [source file table](../../docs/baseline_files.csv) identifies the exact reference bytes.
