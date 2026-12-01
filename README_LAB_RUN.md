# Reviewer rerun (DenseNet-121 only) — what to do at the lab

10-fold patient-grouped **stratified** cross-validation of the paper's DenseNet-121 3D, with fixed folds.

## Folder layout

```
lung_cancer_vljepa/
├── README_LAB_RUN.md
├── requirements-lab.txt
├── configs/densenet_config.yaml       same settings as the submitted run
├── data/processed/
│   ├── labels_v2.csv                  807 nodules, 506 patients
│   ├── folds_v2_stratified.csv        FIXED folds, never regenerate
│   └── patches_40/                    <- copy the LIDC-IDRI-xxxx folders here from the T7
├── notebooks/
│   ├── 08_reviewer_rerun_cv.ipynb     checks + starts + monitors the run (lab, GPU)
│   └── 09_results_for_paper.ipynb     tables, CIs, significance tests (any machine)
├── scripts/  make_folds.py (record only), oof_stats.py
└── src/
    ├── models/   densenet_3d.py, baselines_3d.py (model builder used by the CV script)
    ├── training/ cross_validation.py
    └── utils/    dataloader.py, device.py, paths.py
```

## Using it with a fresh `git clone` of the repo

Copy everything in this folder into the clone and let it overwrite (src/, configs/, scripts/, notebooks/,
data/processed/, requirements-lab.txt). Then copy the patches from the T7 into data/processed/patches_40/.
(Or skip the clone and use this folder on its own; it has everything the run needs.)

## Steps

1. Start Jupyter (or VS Code) from the repo folder, using a Python environment with CUDA PyTorch.
2. Open `notebooks/08_reviewer_rerun_cv.ipynb`, run cells 1 to 6.
   - Cell 2 installs anything missing (no sudo). If it installs something: restart the kernel, start again at cell 1.
   - Cell 3 must print `all 807 patches present` and `identical patches ... 0`.
   - Cell 4 must say `OK`. If `TOO CLOSE`, lower `batch_size` in configs/densenet_config.yaml (and note it in the paper).
   - Cell 6 starts the run in the background. You can close the notebook; it keeps going.
3. Check progress any time: cell 1, then cell 7. The first fold's AUC should be around 0.97.
4. When cell 7 says FINISHED: run cell 9 and take `results/` home.
5. At home: put `results/` in the repo folder and run `notebooks/09_results_for_paper.ipynb`.

If the machine reboots mid-run: run cells 1 and 5, then cell 6 again (it restarts from fold 1).
To stop: cell 8 with `STOP = True`. Logs: `logs/cv_densenet.log`, `logs/launcher.log`.
