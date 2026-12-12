# MS-APNet

Research code for *Cross-Corpus Dynamic Music Emotion Modeling via Multi-Scale Acoustic-Physiological Representations*.

The original scripts use Python with NumPy, pandas, SciPy, scikit-learn, PyTorch, XGBoost, LightGBM and SHAP. The optional check_and_find_data.py checks the environment and searches public dataset listings online.

## Running the experiments

Set BASE_DIR in both experiment scripts to the project directory. The following prepared inputs are included in this release. See [Data access and variable definitions](DATA.md) for original sources, row order and array keys. Verify the five archived files with `sha256sum -c SHA256SUMS`.

- data/DEAM/deam_song_level_features.csv
- data/PMEmo2019/pmemo_song_level_520_eda.csv
- data/PMEmo2019/pmemo_dynamic_seq.npz

Run python run_experiments.py first. Back up results/ before running python upgrade_proposed.py, which updates the JSON summary and overwrites selected prediction arrays. Use a fresh results directory to avoid losing previous runs.

This release does not include the full raw-to-feature preparation pipeline. The neural training code uses validation-fold losses to select predictions, so the reported validation scores are not independent test estimates.
