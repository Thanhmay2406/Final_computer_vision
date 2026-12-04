# Academic evidence package 2026-11-27

Evidence is drawn from the preserved subject-wise revision bundle and the recalculation described in `metrics/recalculation_protocol.json`. The package does not modify the source DOCX or historical experiment files.

- `tables/`: verified existing seed, per-class, bootstrap, validation-selection, and benchmark tables; plus independently recalculated source success metrics and model complexity.
- `figures/`: selected final experiment PNGs. Vietnamese captions, experiment identifiers, scope, and source generator are recorded in `figure_captions.csv`; detailed upstream provenance is copied into `figure_sources.json`.
- `metrics/`: metric denominator and recalculation protocol.
- `protocols/`: existing webcam protocol reference, empty annotation schema for future consented evaluation, and preregistered paired runtime comparison protocol.
- `verification/runtime_pair/`: same-input comparison on 300 validation images across MediaPipe 0.10.21 and 1.1.0, including landmarks, downstream predictions, conditional accuracy and macro-F1, checkpoint compatibility audit, and processing latency.
- `verification/`: saved primary bundle verifier output and fresh local hashes for 35 manifest, detector, pretrained, and checkpoint files. It is explicitly identified as a saved run record where applicable.
- `experiment_registry.json`: nine per-seed/model entries with primary Kaggle kernel ID and provenance fields.
- `artifact_manifest.json`: SHA-256 and byte sizes for packaged evidence artifacts.
- Related chapter map: `docs/remediation/20261127-0012-74b0ab3e/12_ACADEMIC_REPORT_UPDATE_GUIDE.md`.

Limitations: the test cohort was opened; 1,084/1,115 subject IDs matched historically to legacy data; no external holdout or common labeled webcam video is available. The paired MediaPipe 0.10.21/1.1.0 comparison on 300 validation images is recorded in `verification/runtime_pair/`; it supports only static validation-image compatibility and does not establish webcam or external-domain equivalence.
