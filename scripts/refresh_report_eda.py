#!/usr/bin/env python3
"""Rebuild title-free EDA from the manifests used by all 15 full runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_report_figures import (
    ROOT, BASE, Exporter, load_inputs, dataset_figures, digest, number, INK,
)

OUTPUT = ROOT / 'reports/final/figures_eda_verified_20261029'
EXPERIMENT = BASE / 'report_completion_20261028/retry_locked_bundle/binary_run/full_experiment'


class CleanExporter(Exporter):
    def save(self, figure, stem):
        for ax in figure.axes:
            ax.set_title('')
        if figure._suptitle is not None:
            figure._suptitle.remove()
            figure._suptitle = None
        if stem == 'F03a_phan_bo_anh':
            # Stacks retain source totals above them; show valid cohort inside.
            for ax in figure.axes:
                accepted = ax.containers[0]
                ax.bar_label(accepted, labels=[number(p.get_height()) for p in accepted],
                             label_type='center', color='white', fontsize=9)
                ax.set_ylabel('Số ảnh nguồn')
            for legend in figure.legends:
                legend.get_texts()[0].set_text('Hợp lệ (dùng cho phân loại)')
        return super().save(figure, stem)


def main():
    if OUTPUT.exists():
        raise ValueError('Use a new directory; do not overwrite prior exports')
    export = CleanExporter(OUTPUT)
    source, accepted, gestures, prep = load_inputs(export)
    expected_manifest = digest(BASE / 'derived_data/metadata/manifest.csv')
    runs = []
    for seed in (42, 43, 44):
        for architecture in ['rf', 'mlp', 'gap', 'spatial', 'mobilenet_v3_small']:
            branch = 'runs' if architecture in ['rf', 'mlp'] else 'candidates'
            path = EXPERIMENT / f'seed_{seed}' / branch / architecture / 'run.json'
            run = json.loads(path.read_text())
            assert run['protocol']['manifest_sha256'] == expected_manifest
            assert run['protocol']['smoke_test'] is False
            assert run['protocol']['seed'] == seed
            assert run['protocol']['preprocessing_fingerprint'] == prep['preprocessing_fingerprint']
            runs.append({'path': export.source(path), 'sha256': digest(path)})
    test = accepted.loc[accepted.split.eq('test')].set_index('sample_id')
    for seed in (42, 43, 44):
        for model in ['rf', 'mlp', 'cnn']:
            path = EXPERIMENT / f'seed_{seed}/final/{model}/test_predictions.csv'
            predictions = pd.read_csv(path)
            assert predictions.sample_id.is_unique and set(predictions.sample_id) == set(test.index)
            assert np.array_equal(predictions.y_true, test.loc[predictions.sample_id].class_id)
            export.source(path)
    OUTPUT.mkdir()
    tables = {
        'class_counts': source.groupby('gesture').accepted.agg(source='size', accepted='sum').reindex(gestures),
        'split_counts': source.groupby('split').accepted.agg(source='size', accepted='sum').reindex(['train', 'validation', 'test']),
    }
    for name, table in tables.items():
        table['rejected'] = table.source - table.accepted
        table['coverage_pct'] = 100 * table.accepted / table.source
        if name == 'split_counts':
            table['source_people'] = source.groupby('split').user_id.nunique()
            table['accepted_people'] = accepted.groupby('split').user_id.nunique()
        table.to_csv(OUTPUT / f'{name}.csv')
    source.groupby(['split', 'gesture']).accepted.mean().unstack().reindex(
        index=['train', 'validation', 'test'], columns=gestures).mul(100).to_csv(OUTPUT/'coverage_by_split_class.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#bac9d3', 'svg.fonttype': 'none'})
    dataset_figures(export, source, accepted, gestures)
    counts = source.groupby('user_id').size()
    ratio = source.width / source.height
    assert ratio.between(.3, 2.4).all(), 'Aspect histogram must include all source images'
    summary = dict(source_images=len(source), accepted_images=len(accepted),
        rejected_images=len(source)-len(accepted), source_people=source.user_id.nunique(),
        accepted_people=accepted.user_id.nunique(), coverage_pct=100*len(accepted)/len(source),
        person_images_mean=float(counts.mean()), person_images_median=float(counts.median()),
        person_images_max=int(counts.max()), single_image_people=int(counts.eq(1).sum()),
        portrait_images=int(ratio.lt(1).sum()), landscape_images=int(ratio.gt(1).sum()),
        square_images=int(ratio.eq(1).sum()), histogram_omitted_images=0)
    (OUTPUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    record = dict(source_manifest_sha256=digest(BASE/'source_data/metadata/manifest.csv'),
        derived_manifest_sha256=expected_manifest, full_runs_matched=len(runs),
        final_prediction_cohorts_matched=9, full_run_records=runs,
        previous_eda_matches_current_manifest=True, inputs=export.inputs,
        figures=export.figures, generator='scripts/refresh_report_eda.py',
        outputs={p.name: digest(p) for p in sorted(OUTPUT.iterdir()) if p.is_file()})
    (OUTPUT/'verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    print(f'Verified 15 full runs and 9 test cohorts; rebuilt 5 EDA PNG/SVG pairs: {OUTPUT}')


if __name__ == '__main__':
    main()
