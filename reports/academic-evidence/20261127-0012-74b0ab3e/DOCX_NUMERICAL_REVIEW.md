# DOCX numerical and claim review

Scope: read-only comparison of `report-refinement/final/Nhom_08_Final.docx` with the current academic evidence package and saved primary experiment bundle. The DOCX was not modified.

## Confirmed cohort and denominators

- Source cohort: 32,547 images; subject-wise split seed 42: train 22,269, validation 4,911, test 5,367 (5,207 / 1,116 / 1,115 subjects). Local source manifest confirms each user occurs in one split.
- Derived preprocessing: 29,778 accepted, 2,769 rejected, all recorded as `no_hand`; test 4,715 accepted and 652 rejected. Test coverage is 4,715/5,367 = 87.85%.
- The 1,084/1,115 test subjects appear in the legacy cohort. Evidence supports historical exposure; it does not establish how many were in legacy training because the legacy split membership was not available in the inspected artifacts.
- Source success denominator is all 5,367 source test images; conditional accuracy denominator is 4,715 accepted test images. At seed 42, RF/MLP/CNN correctly classify 4,603/4,634/4,621 source images. These equal source success 85.76/86.34/86.10%, while conditional accuracies are 97.62/98.28/98.01%.

## Three-seed means (sample standard deviation)

| Model | Conditional accuracy | Macro-F1 | Source success | Source macro-recall |
|---|---:|---:|---:|---:|
| RF | 97.62% (0.07 pp) | 97.55% (0.08 pp) | 85.76% (0.07 pp) | 85.66% (0.07 pp) |
| MLP | 98.21% (0.06 pp) | 98.17% (0.07 pp) | 86.28% (0.06 pp) | 86.20% (0.06 pp) |
| CNN / selected MobileNetV3-Small | 98.15% (0.15 pp) | 98.12% (0.15 pp) | 86.23% (0.13 pp) | 86.16% (0.13 pp) |

The academic package recalculation agrees with the saved summary and independent confusion-derived checks. The audit executive summary's earlier “CNN source success 86.19%” is an aggregation discrepancy; the verified recalculation is 86.23%. The DOCX's seed-level source table has 86.23% for seed 43 and 86.36% for seed 44, and its summary/conclusion gives 86.23% mean, consistent with the recalculation. For MLP source macro-recall, the mean is 86.20% (86.204% unrounded), not source success 86.28%; preserve the metric labels.

Three seeds share the same test cohort. Report their sample mean/SD as training-seed variability, not as three independent test cohorts. The stored bootstrap is seed 42 only, resamples 1,115 users over 2,000 draws (seed 42, percentile 95% CI); do not describe these as external-cohort uncertainty. No statistical-significance claim is supported merely by the three seeds.

## Selection and application claims

- Selected CNN architecture is MobileNetV3-Small, selected via validation; final test results are from three seeds. The primary verified bundle records 15 training runs and 9 final checkpoints.
- Webcam statements should stay qualitative: the report itself says labeled webcam accuracy and controlled FPS remain unverified. The historical camera sessions used different inputs and are not a same-video model comparison.
- Keep the 1,084/1,115 historical exposure explicit; do not call the current test cohort wholly unseen across project history. No external holdout is evidenced.

## Main evidence paths

- `reports/academic-evidence/20261127-0012-74b0ab3e/tables/recalculated_source_metrics_by_seed.csv`
- `reports/academic-evidence/20261127-0012-74b0ab3e/tables/recalculated_source_metrics_summary.csv`
- `reports/academic-evidence/20261127-0012-74b0ab3e/tables/seed_summary.csv`
- `reports/academic-evidence/20261127-0012-74b0ab3e/tables/bootstrap_seed42.csv`
- `reports/academic-evidence/20261127-0012-74b0ab3e/verification/primary_bundle_verification.json`
- `reports/academic-evidence/20261127-0012-74b0ab3e/metrics/source_and_preprocessing_reports.json`
- `results_v2/revision_20261025/source_data/metadata/source_report.json`
- `results_v2/revision_20261025/derived_data/metadata/preparation_report.json`
- `results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run/verified_full/`
- DOCX: `report-refinement/final/Nhom_08_Final.docx`
