# How to read the differences

Seven archived unified diffs describe edits to whole upstream files or extracted definitions. The filenames in the headers are logical names. Use [prepare.py](../prepare.py) to reconstruct and verify the modules. Applying patches directly to a whole repository would skip the extraction steps.

| Method | Original selection | Change or project integration |
|---|---|---|
| DeepConv-DTI | DeepConvDTI.py | [Legacy Adam and eager initialization](DeepConvDTI.py.diff) |
| DeepDTA-binary | build_combined_categorical in run_experiments.py and full datahelper.py | [Binary output and objective](deepdta.py.diff), [import cleanup](datahelper.py.diff) |
| DTIAM | TabularPredictor block of training_validation.py | [Explicit validation and resource controls](dtifit.py.diff). The pack function is unchanged. |
| NRLMF-inductive | PyDTI/nrlmf.py | [Python compatibility and observation mask](nrlmf.py.diff) |
| ConPLex-filtered | Class block starting at Cosine and ending before SimpleCoembeddingSigmoid, plus step and contrastive_step | [Model imports](coembed.py.diff), [training imports](steps.py.diff). Auxiliary screening is part of the input design. |
| DrugBAN | Original model, loss and configuration | [Batching change](DrugBAN-batching.diff) compares the two project batch functions. Domain adaptation is disabled in the wrapper. |
| 3DICE | Original model, configuration and collate_fn | [ThreeDICEAdapter](../retained.py) loads per-entity embeddings, batches pairs and scores the positive class. |
| HyperAttentionDTI | Original AttentionDTI, character maps and hyperparameters | [HyperAttentionDTIAdapter](../retained.py) handles class weighting, sequence limits and cyclic scheduling. |
| Komet-inductive | Original Morgan_FP, Nystrom_X_cn and SVM_bfgs | [komet](../matrix6.py) restricts landmarks and projection fitting to the training prefix. |

The last four methods use the original upstream modules without edits. The DrugBAN difference is internal to the study runner. Their project wrappers document the behavioral differences. The [source file table](../../docs/baseline_files.csv) identifies the exact reference bytes.
