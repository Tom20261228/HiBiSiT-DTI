# Baseline implementations

Each dataset contributes three settings and five folds, with identical test pairs for all methods. The retained implementations contribute 90 records and the six reruns contribute 180. Together they form 54 five-fold groups.

| Method | Implementation and adaptation | Fold records |
|---|---|---|
| [3DICE](https://github.com/austinatose/3DICE/tree/74c53efc922e61b35f028b458cdef27489e0c2aa) | Original model and batching functions with cached representations and a shared training entry point | Retained |
| [DrugBAN](https://github.com/peizhenbai/DrugBAN/tree/9923f8c99959e00263103ff9ac61ba0eaccc8e02) | Original network and loss with domain adaptation disabled and single-sample final batches handled separately | Retained |
| [HyperAttentionDTI](https://zenodo.org/records/5039589) | Original AttentionDTI model and character encoding | Retained |
| [DTIAM](https://github.com/CSUBioGroup/DTIAM/tree/61d68b8148a86b2aea657a3e9d707a491de70ad8) | Original pack function and AutoGluon configuration with validation AUROC for selection | Author-based rerun |
| [DeepConv-DTI](https://github.com/GIST-CSBL/DeepConv-DTI/tree/527d0fa049caed96b7fcab09151f870c025dddb2) | Original Keras model with updated session and optimizer interfaces | Author-based rerun |
| [DeepDTA-binary](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623) | Original dual convolutional network and encoding with binary output and loss | Author-based rerun |
| [NRLMF-inductive](https://github.com/stephenliu0423/PyDTI/tree/96b132d86f5f45e0520b9edbec4a8b87e31db107) | Original optimizer with unlabeled pairs masked from the loss and fitting restricted to training entities | Author-based rerun |
| [Komet-inductive](https://github.com/Guichaoua/komet/tree/83dcd0c15d4942e6c85430c89431e94c96027c39) | Original kernel method and solver with projections fitted on training entities | Author-based rerun |
| [ConPLex-filtered](https://github.com/samsledje/ConPLex/tree/ccd8c804a76dff41649e58f692293b55c8907129) | Original embedding network, loss and training steps with filtered auxiliary DUD-E data | Author-based rerun |

## Adaptations and selection

- **DTIAM.** The upstream classification entry point targets other datasets and ten folds. KIBA and Davis originally used regression. The adapted pipeline retains the authors’ pack function, entity embeddings and AutoGluon 0.5.2 classifier. It uses a separate validation partition and selects by AUROC, replacing the earlier AP rule. Only models required for inference are retained.
- **DeepConv-DTI.** The authors’ Keras model replaces the earlier PyTorch implementation. TensorFlow 2.15.1 uses a compatible Adam interface without legacy session initialization. Inputs are radius-2, 2,048-bit fingerprints and sequences up to 2,500 residues. Convolution widths are 10, 15, 20, 25 and 30. Train 15 epochs in batches of 32 and select by validation AP.
- **DeepDTA-binary.** Use the authors’ Keras dual convolution and character encoding with sigmoid output and binary cross-entropy. Drug and protein kernel widths are 4 and 8 with 32 first-layer channels. Maximum lengths are 100 and 1,000 for KIBA, 85 and 1,200 for Davis. Verify structural equivalence for out-of-vocabulary representations. Train batches of 256 up to 100 epochs, stopping after ten epochs without validation AP improvement.
- **NRLMF-inductive.** The original PyDTI objective retained a unit negative term at unobserved positions even with W set to zero. The adapted loss includes only labeled training pairs. The training graph contains training entities only. Preserve initialization, alternating optimization, convergence and prediction. Positive weight and neighbor count are both 5. Average the five tied neighbors equally if all similarities vanish. Select among four settings by validation AP, with up to 100 iterations each.
- **Komet-inductive.** The authors’ Morgan_FP, Nystrom_X_cn and SVM_bfgs replace the earlier projection and bilinear training code. Order training drugs first. Set n_max to their count with at most 3,000 landmarks and 1,000 dimensions. Fit centering and the protein local alignment kernel decomposition on training entities. Project unseen entities against this reference. Regularization is 10⁻⁶ with 50 outer iterations and no validation tuning.
- **ConPLex-filtered.** Use SimpleCoembeddingNoSigmoid, margin.py and the authors’ classification and contrastive training steps. The filtered DUD-E pool excludes held-out entities from auxiliary supervision. Reuse screened triples and entity features. Train 50 epochs with classification batches of 32 and contrastive batches of 256. Select by validation AP.

[Pinned upstream revisions](../baseline_sources.csv) · [File fingerprints](baseline_files.csv)

## Running the study adapters

See the [run guide](../baselines/README.md), [differences by method](../baselines/diff/README.md) and [reference training settings](../baselines/retained.json). The software supplies project adapters, source reconstruction and validation scripts. Obtain the pinned files separately under their [respective terms](../THIRD_PARTY.md). The seven upstream differences are generated locally and checked against archived digests. Archived predictions support metric replay without refitting.
