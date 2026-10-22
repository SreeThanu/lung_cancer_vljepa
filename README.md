# LIDC-IDRI Nodule Malignancy: Leakage-Free Baseline and Pipeline Pitfalls

Code and evidence for the paper *"Pitfalls in LIDC-IDRI Pulmonary Nodule Malignancy Classification: A Leakage-Free Baseline and a Case Study of a Silent Image–Label Mismatch"* (Saira Banu J and Sree Thanu Bhuvanesh Ganesa Kumar, Vellore Institute of Technology).

The repository contains:

1. **A reference result:** a 3D DenseNet-121 evaluated by 10-fold patient-grouped cross-validation on LIDC-IDRI.
2. **A case study:** a self-supervised JEPA pipeline whose downstream evaluation silently paired labels with images from the wrong patients. The notebook outputs documenting it are kept unchanged as evidence.

> The repository name (`lung_cancer_vljepa`) dates from the project's original JEPA focus. The paper makes **no claim about JEPA's performance** on LIDC-IDRI; see "Case study" below.

---

## Reference result: DenseNet-121

| Setting | Value |
|---|---|
| Labelling protocol | ≥ 3 readers; benign if mean score ≤ 2.5, malignant if ≥ 3.5; 2.5 < mean < 3.5 excluded |
| Task | Nodule-level binary classification |
| Data | 807 nodules from 506 patients (422 benign, 385 malignant) |
| Input | 32³ crop at 1 mm isotropic spacing (random crop from 40³ in training, centre crop in validation) |
| Model | MONAI DenseNet-121 (3D), stem replaced by a 3³ stride-1 convolution with no max-pool; 11.2 M parameters |
| Evaluation | 10-fold `GroupKFold` on patient ID, with an assertion that train and validation patients are disjoint in every fold; threshold fixed at 0.5; 8-flip test-time augmentation |

| Metric | Mean ± SD over folds | Pooled out-of-fold |
|---|---|---|
| ROC-AUC | 0.9785 ± 0.0078 | 0.9724 |
| Accuracy | 0.9145 ± 0.0189 | 0.9145 |
| Sensitivity | 0.9057 ± 0.0516 | 0.9013 |
| Specificity | 0.9310 ± 0.0412 | 0.9265 |
| MCC | 0.8269 ± 0.0375 | 0.8286 |

Per-fold results: [`experiments/densenet_cv_summary.txt`](experiments/densenet_cv_summary.txt). Full training log: [`notebooks/07_densenet_cv.ipynb`](notebooks/07_densenet_cv.ipynb). Label file: [`data/processed/labels_v2.csv`](data/processed/labels_v2.csv).

Within each fold, the checkpoint with the best validation AUC is reported, so per-fold numbers carry an optimistic model-selection bias (see the paper's Limitations).

---

## Case study: the JEPA evaluation (evidence only)

A 3D ViT encoder (6 layers, d = 384, 12.3 M parameters) was pre-trained with JEPA on 12,750 unlabelled 96³ nodule patches ([`notebooks/03_pretrain_jepa.ipynb`](notebooks/03_pretrain_jepa.ipynb)); pre-training converged normally. The downstream evaluation in [`notebooks/04_linear_probe.ipynb`](notebooks/04_linear_probe.ipynb) is **invalid**:

- Patient IDs were derived from the folder names of the XML annotation package, which do not correspond to patients. 541 CT series were mapped to only **5 "patients"**; the cell output of the train/validation split reports 4 training patients and 1 validation patient.
- Patches were loaded by that patient ID, so every label was paired with images from an unrelated scan.
- The result (accuracy 0.929, balanced accuracy 0.500, MCC 0.000, ROC-AUC 0.484) therefore carries **no information about JEPA**.

These notebook outputs are deliberately left unchanged because the paper cites them. Do not reuse `04_linear_probe.ipynb` for evaluation. The DenseNet pipeline takes patient IDs from the DICOM headers and is not affected.

---

## Repository layout

```
configs/
  densenet_config.yaml     # DenseNet-121 CV configuration (reference result)
  jepa_config.yaml         # JEPA configuration (case study)
data/processed/
  labels_v2.csv            # 807 nodules, labels for the reference result
experiments/
  densenet_cv_summary.txt  # per-fold and pooled metrics
  densenet_cv_results.png
notebooks/
  01–02                    # data exploration and preprocessing
  03_pretrain_jepa.ipynb   # JEPA pre-training (case study)
  04_linear_probe.ipynb    # INVALID evaluation; kept as case-study evidence
  05_densenet_training.ipynb  # single-fold sanity check
  07_densenet_cv.ipynb     # 10-fold CV (reference result)
scripts/
  phase1_fix_xml.py        # de-duplicate XML annotation files by SeriesInstanceUid
  phase2_labels_v2.py      # build labels_v2.csv (≥ 3 readers, ambiguous band removed)
  prepare_transfer.py      # centre-crop 96³ patches to 40³
src/
  preprocessing/preprocess.py   # DICOM → resampled, HU-clipped volumes; nodule patches
  models/densenet_3d.py         # modified-stem DenseNet-121
  training/cross_validation.py  # patient-grouped 10-fold CV
```

---

## Reproducing the reference result

**Data.** Download LIDC-IDRI (CT images and XML annotations) from [The Cancer Imaging Archive](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX). Point the code at your data directory with:

```bash
export LUNG_DATA_DIR=/path/to/data   # contains raw/ and processed/
```

**Environment.** The reported runs used torch 2.5.1+cu121 with MONAI 1.6.0 on an NVIDIA RTX A4000 (see the comments in [`requirements-lab.txt`](requirements-lab.txt) for how to reproduce that pairing exactly):

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
grep -v '^monai' requirements-lab.txt > /tmp/req-no-monai.txt
pip install -r /tmp/req-no-monai.txt
pip install monai==1.6.0 --no-deps   # last, so pip does not upgrade torch
```

**Steps.**

1. Preprocess the scans and extract 96³ nodule patches: `src/preprocessing/preprocess.py` (or `notebooks/02_data_preprocessing.ipynb`).
2. Build the labels: `python scripts/phase2_labels_v2.py`.
3. Crop the patches to 40³: `python scripts/prepare_transfer.py`.
4. Run the 10-fold CV: `notebooks/07_densenet_cv.ipynb`.

**Fold assignments are not portable.** Regenerating `GroupKFold` folds on a different machine reproduced the fold sizes but placed different patients in each fold (documented in the paper). To compare models on identical folds, save the fold assignments to a file once and reuse that file.

---

## Citation

If you use this code or the checklist, please cite the paper (citation to be added on publication) and the LIDC-IDRI dataset:

- S. G. Armato III *et al.*, "The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans," *Medical Physics*, 38(2):915–931, 2011.
- Data from LIDC-IDRI, The Cancer Imaging Archive, doi:10.7937/K9/TCIA.2015.LO9QL9SX.
- K. Clark *et al.*, "The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository," *Journal of Digital Imaging*, 26(6):1045–1057, 2013.

## Disclaimer

Research code only. Not for clinical use.
