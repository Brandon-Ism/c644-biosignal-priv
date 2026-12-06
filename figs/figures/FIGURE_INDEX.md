# Figure index

Every figure exists in two renderings with the same file name: `report/` (6.5 x 4 in, 300 dpi) and `slides/` (16:9, 200 dpi, larger type). All numbers are read from the files listed under Source; nothing is typed in by hand. Tables are in `tables/` as CSV and Markdown.

Note on inputs: `parquet_clean_full` and `parquet_split_full` were deleted during the full run to save disk, so minute-level figures (3, 4, 6, 7, 9) were recomputed from the full grids in `data/parquet` with the same cleanse rules (see `figures_src/aggregate.py`). The recomputed totals match the pipeline: 130,186 participant-days, 90,084 kept, 129,720,960 clean minute-rows.

## A. Data and pipeline

### Figure 1: `01_pipeline.png`

Processing steps of the pipeline, in order. Each box names the stage and the main PySpark tool used; all stages run on local Spark with Parquet between stages.

- Source: pipeline scripts 01 to 14
- Key number: none (diagram)

### Figure 2: `02_attrition.png`

Attrition from ingest to the final analysis set. 69.2% of participant-days pass the 600 valid wake minute rule, and 11,729 participants keep at least six valid days. Percentages are relative to the first bar in each panel.

- Source: results_full/pipeline_stats.json
- Key number: final N = 11,729

### Figure 3: `03_valid_wake_minutes.png`

Distribution of valid wake minutes over all 130,186 ingested participant-days, recomputed from the full grids with the cleanse rules. Days below 600 minutes (gray) are dropped; 90,084 days are kept (blue).

- Source: data/parquet grids via figures/cache/day_summary.parquet
- Key number: 40,102 days dropped (30.8%)

### Figure 4: `04_minute_composition.png`

Share of minutes in each wear category, for all ingested days and for kept days. Flagged minutes count as flagged whatever their wear label; non-wear, unknown and flagged minutes have movement masked. Flagged minutes are too rare to see (0.19% of all ingested minutes).

- Source: data/parquet grids via figures/cache/day_summary.parquet
- Key number: wake share on kept days = 62.5%

### Figure 5: `05_age_gender.png`

Final analysis set (11,729 participants) by the fixed age bands used in the controls and by recorded gender.

- Source: data/parquet_features_raw_full
- Key number: largest group: 60-80 Female (1,356)

### Figure 6: `06_population_heatmap.png`

Mean movement in each clock hour over all kept days for 100 randomly chosen participants of the final set (11,729), one row each, sorted by the hour of peak movement. Light gray cells are hours with no unmasked minutes.

- Source: data/parquet grids via figures/cache/participant_hour.parquet
- Key number: 100 participants shown

### Figure 6b: `06_population_heatmap_300.png`

Mean movement in each clock hour over all kept days for 300 randomly chosen participants of the final set (11,729), one row each, sorted by the hour of peak movement. Light gray cells are hours with no unmasked minutes.

- Source: data/parquet grids via figures/cache/participant_hour.parquet
- Key number: 300 participants shown

### Figure 7: `07_example_traces.png`

Minute-level movement for one kept day of four participants from the final set, chosen by a fixed hash of the ID. Gray bands are sleep-labelled minutes; gaps are masked or missing minutes (for example, a recording that starts at midday).

- Source: data/parquet grids via figures/cache/traces.parquet
- Key number: 4 participants, 1,440 minutes each

### Figure 8: `08_profile_by_age.png`

Mean movement in each 15-minute clock bin, averaged within age band. Each participant contributes the mean of their gallery and probe halves (raw Stage 6 diurnal features).

- Source: data/parquet_features_raw_full
- Key number: peak bin 03-11: 12.12 h, 60-80: 12.12 h

### Figure 9: `09_weekday_weekend.png`

Mean movement by clock hour over kept days of the final set, split by day of week (NHANES PAXDAYWM: 1 = Sunday, 7 = Saturday). Hourly means are weighted by the number of unmasked minutes.

- Source: data/parquet grids via figures/cache/weekday_hour.parquet
- Key number: largest weekend minus weekday gap at hour 7: -0.302

## B. Re-identification

### Figure 10: `10_accuracy_vs_chance.png`

Share of the 11,729 probes whose true gallery entry is the nearest (rank-1) or among the five nearest (rank-5) by Euclidean distance on 113 standardized features. Dashed lines show chance (1/N and 5/N). A log-scale version is 10_accuracy_vs_chance_log.png.

- Source: results_full/match_summary.csv
- Key number: rank-1 2.94% vs chance 0.0085%; rank-5 7.08%

### Figure 11: `11_sample_vs_full.png`

Rank-1 accuracy (left) and the same accuracy divided by chance (right) for the sample and the full population. Raw accuracy falls as the gallery grows, while accuracy relative to chance rises.

- Source: data/parquet_match_results (sample), results_full/match_summary.csv
- Key number: 154x chance (sample) vs 345x (full)

### Figure 12: `12_cmc_curve.png`

Share of probes whose true gallery entry is within the k nearest candidates, against the chance line k/N. 12_cmc_curve_log.png shows k up to N = 11,729 on a log axis.

- Source: results_full/per_probe_matches.csv
- Key number: top 10: 9.72%, top 100: 26.17% (chance 0.85%); median rank 524

### Figure 13: `13_rank_histogram.png`

Histogram of the rank of each probe's true gallery entry, on log-spaced bins. The dashed line is the count expected if ranks were uniform (no identifying signal).

- Source: results_full/per_probe_matches.csv
- Key number: 1,140 probes (9.72%) rank their true match in the top 10

### Figure 14: `14_confidence_ratio.png`

Distribution of d1/d2 (distance to the nearest gallery entry over distance to the second nearest) for correct and incorrect top matches, as densities. 14_confidence_ratio_box.png shows the same as box plots.

- Source: results_full/per_probe_matches.csv
- Key number: median ratio 0.948 (correct) vs 0.974 (incorrect)

### Figure 15: `15_accuracy_vs_coverage.png`

Probes sorted by d1/d2 from most to least confident; the curve gives rank-1 accuracy among the kept fraction. An attacker who acts only on confident matches is right far more often than average.

- Source: results_full/per_probe_matches.csv
- Key number: most confident 1% (118 probes): 33.90% correct

### Figure 16: `16_gallery_vs_probe_profiles.png`

Raw diurnal features (mean movement per 15-minute bin) for the gallery and probe halves of the most confidently correct probe (left) and the median-rank incorrect probe (right). Only the 96 diurnal features are drawn; matching also uses 17 activity and sleep features.

- Source: data/parquet_features_raw_full, results_full/per_probe_matches.csv
- Key number: left d1/d2 = 0.540; right true rank = 570

## C. Controls

### Figure 17: `17_controls_summary.png`

Rank-1 accuracy for the baseline, matching only within the same age band and gender, after shuffling the probe's minutes across its three days, and for three random 3 + 3 day splits (error bar: min to max). Dashed orange marks show each control's chance level; within-group chance is higher because each probe has fewer candidates.

- Source: results_full/controls_overview.csv, results_full/controls_runs.csv
- Key number: baseline 2.94%, within group 7.14%, shuffled 0.051%

### Figure 18: `18_within_group_accuracy.png`

Rank-1 accuracy when each probe is compared only with gallery entries of the same age band and gender; dashed marks show each group's chance (1 / group size). Pooled over gender, within-group accuracy goes from 4.5% at 03-11 to 11.1% at 60-80, rising with age except for a small dip at 18-29.

- Source: results_full/controls_strata.csv
- Key number: highest: 60-80 Male 12.41%

### Figure 19: `19_times_chance_by_group.png`

Within-group rank-1 accuracy divided by that group's chance level. Because chance is 1 / group size and every probe has its true match in its group, this equals the number of correct matches.

- Source: results_full/controls_strata.csv
- Key number: highest: 60-80 Male 155x

### Figure 20: `20_unrestricted_vs_within.png`

For the probes in each age-gender group, rank-1 accuracy against the whole gallery (gray) and against their own group only (blue). Restricting candidates to the right demographic group raises accuracy in every group.

- Source: results_full/controls_strata.csv
- Key number: median within / unrestricted ratio 2.6

### Figure 21: `21_split_stability.png`

The same six days per participant assigned to gallery and probe in four ways: chronologically (baseline) and by three seeded random 3 + 3 splits, each refitting imputation and scaling. Labels give accuracy and the number of correct matches.

- Source: results_full/controls_runs.csv
- Key number: random splits 3.54% to 3.99% vs baseline 2.94%

### Figure 22: `22_shuffle_test.png`

Shuffling each probe's minute records across its three days keeps every value but destroys timing. Gallery features and scaling are unchanged. Accuracy falls close to chance, so the signal is in when activity happens, not only in how much.

- Source: results_full/controls_runs.csv
- Key number: 2.94% to 0.051% (chance 0.0085%)

## D. Machine learning (MLlib)

### Figure 23: `23_gender_metrics.png`

Accuracy, support-weighted F1 and ROC AUC for predicting recorded gender from the 113 features of one gallery half per participant, with an 80/20 participant split and preprocessing fitted on training participants only. The majority baseline always predicts the training majority class; the dotted line marks 0.5.

- Source: results_full/mllib_gender_metrics.csv
- Key number: random forest accuracy 0.606, AUC 0.647

### Figure 24: `24_confusion_matrices.png`

Counts of held-out participants by recorded and predicted gender; percentages are within each recorded class (row), and cell shading follows the row percentage.

- Source: results_full/mllib_gender_confusion.csv
- Key number: random forest correct: 851 female, 571 male of 2,346

### Figure 25: `25_roc_curves.png`

ROC curves from the predicted probability of the male class for each held-out participant. AUC values recomputed from these scores match the stored metrics.

- Source: data/parquet_mllib_full/gender_predictions, results_full/mllib_gender_metrics.csv
- Key number: AUC 0.637 (logistic) and 0.647 (forest)

### Figure 26: `26_rf_feature_importance.png`

The 20 most important of the 113 features in the gender random forest, mapped from vector index to the Stage 6 feature order. Diurnal labels give the start of the 15-minute bin. 26_rf_importance_by_group.png sums importance by feature group.

- Source: mllib_models_full/random_forest, parquet_features_parameters_full (via figures/cache/rf_importances.csv)
- Key number: top feature activity_p95 (0.0460); activity group total 0.17

### Figure 27: `27_exact_vs_lsh.png`

Rank-1 accuracy (left) and total time including hashing (right) for exact matching and two fixed LSH settings over the same probes and gallery. On this single machine, LSH is not faster than the broadcast exact search.

- Source: results_full/mllib_matching_metrics.csv
- Key number: exact 2.94% in 39 s; best LSH 2.91% in 82 s

### Figure 28: `28_lsh_candidates_vs_agreement.png`

Average number of gallery entries each probe is compared with, against the share of probes whose LSH nearest neighbor is the same as the exact one. More candidates buy more agreement.

- Source: results_full/mllib_matching_metrics.csv
- Key number: LSH (bucket 0.5, 3 tables): 4,272 candidates, 63.0%; LSH (bucket 1, 5 tables): 9,229 candidates, 96.5%

## E. Streaming

### Figure 29: `29_streaming_cumulative.png`

Running total of probes matched by the Structured Streaming job, using the processing time of each micro-batch. Probe files are dropped into the landing folder 100 at a time.

- Source: results_full/streaming_per_batch.csv, results_full/streaming_summary.json
- Key number: 11,729 probes in 5.5 minutes

### Figure 30: `30_streaming_batches.png`

Number of probes in each micro-batch (top) and the gap between consecutive batch processing times (bottom). The trigger interval and file drop interval are both 2 seconds.

- Source: results_full/streaming_per_batch.csv
- Key number: 118 batches, max 100 probes, median gap 2.8 s

### Figure 31: `31_streaming_running_accuracy.png`

Cumulative rank-1 accuracy of the streamed matches after each micro-batch. It converges exactly to the batch result: 0 of 11,729 probes differ from Stage 7.

- Source: data/stream_demo_full/match_results, results_full/streaming_summary.json
- Key number: final streaming 2.94% = batch 2.94%

## F. Scale and engineering

### Figure 32: `32_stage_runtimes.png`

Wall-clock time per stage from the START, END and FAILED lines of the two full-run logs. The gray bar is the first 13_mllib attempt, which ran out of disk in the LSH join; the stage was fixed and resumed.

- Source: logs/full_run_20261128_073721.log, logs/full_run_resume13_20261128_082708.log
- Key number: successful stages total 37.0 min; longest 12_controls (17.7 min)

### Figure 33: `33_rows_per_stage.png`

Row counts recorded by the pipeline at each stage, on a log scale: minute-level tables (raw grids, clean, split), then participant-level tables (days, feature rows, matched probes).

- Source: results_full/pipeline_stats.json
- Key number: 187,467,840 raw minute-rows down to 11,729 matched probes

### Figure 34: `34_sample_vs_full_table.png`

Headline numbers for the 3,000-participant sample run and the full-population run side by side. The same table is in tables/sample_vs_full.md.

- Source: data/parquet_match_results, csv_controls, csv_mllib, stream_demo (sample); results_full (full)
- Key number: rank-1 6.40% vs 2.94%; times chance 154 vs 345

## Skipped figures

None. Every requested figure was produced (some needed recomputed inputs; see the note above).

## Tables

- `tables/controls.md`
- `tables/headline_results.md`
- `tables/lsh_vs_exact.md`
- `tables/minute_composition.md`
- `tables/mllib_gender_metrics.md`
- `tables/per_stratum.md`
- `tables/pipeline_attrition.md`
- `tables/rf_top20_importances.md`
- `tables/sample_vs_full.md`
- `tables/selective_accuracy.md`
- `tables/stage_runtimes.md`
