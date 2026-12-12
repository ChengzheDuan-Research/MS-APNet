# Data access and variable definitions

## Original sources

- [DEAM, University of Geneva](https://cvml.unige.ch/databases/DEAM/) provides audio, annotations and openSMILE features. See Aljanaki, Yang and Soleymani (2017), [Developing a benchmark for emotional analysis of music](https://doi.org/10.1371/journal.pone.0173392).
- [PMEmo, provider repository](https://github.com/HuiZhangDB/PMEmo) links to the [2019 release](https://drive.google.com/drive/folders/1qDk6hZDGVlVXgckjLq9LvXLZ9EgK9gw0?usp=sharing). See Zhang et al. (2018), [The PMEmo Dataset for Music Emotion Recognition](https://doi.org/10.1145/3206025.3206037).

This repository distributes the processed inputs used by the scripts. Obtain original recordings, annotations, participant traces and source features from the providers above. Please cite both sources and follow their terms. No license to redistribute third-party recordings is granted here.

## Song-level inputs

Keep CSV rows in file order to align with saved predictions. Each song has 260 acoustic descriptors, each summarized by its temporal mean and standard deviation. The scripts sort mean columns by name and pair the corresponding standard deviations in that order.

| File | Rows | ID | Targets |
| --- | ---: | --- | --- |
| [DEAM](data/DEAM/deam_song_level_features.csv) | 1802 | song_id | valence_mean and arousal_mean, each transformed as (x - 1) / 8. The two rating standard deviations are not targets. |
| [PMEmo](data/PMEmo2019/pmemo_song_level_520_eda.csv) | 767 | musicId | Valence(mean) and Arousal(mean), used directly. |

PMEmo includes 29 eda_ columns. They summarize raw and normalized electrodermal activity, tonic slope, phasic activity, first and second differences, skin conductance responses (scr), between-listener dispersion, inter-subject correlation (isc) and listener count. The model selects these columns alphabetically.

## Dynamic PMEmo input

[pmemo_dynamic_seq.npz](data/PMEmo2019/pmemo_dynamic_seq.npz) stores 761 songs at 2 Hz. song_ids identifies the song and lengths gives the number of frames to use per song (36,422 in total). Slice each array with [i, :lengths[i]] to exclude padding up to 146 frames. X_ac has 260 channels named in ac_cols. X_eda has five aggregate channels whose individual names are not stored in the archive. Y_va contains valence then arousal.

## Saved outputs

[Summary](results/all_experiment_results.json) includes static and dynamic metrics, transfer, ablation, paired tests and SHAP summaries. [Prediction archive](results/oof_predictions.npz) contains selected song-level arrays, with valence first and arousal second. Y_deam and Y_pmemo are the reference targets. deam_msap and pmemo_msap_mm hold hybrid predictions after the upgrade script. pmemo_msap_ac is the acoustic neural model, not the acoustic hybrid. The acoustic hybrid predictions are not in this archive. Other suffixes identify LightGBM (lgb), FT-Transformer (ft) and the EDA-only model (eda_only).

Use a separate working copy for retraining because the scripts overwrite outputs.
