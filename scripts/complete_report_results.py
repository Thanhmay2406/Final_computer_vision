#!/usr/bin/env python3
"""Verify full registered artifacts, benchmark CPU, and populate report results.

Never fits a model. Missing runs/checkpoints are errors, not a CPU training fallback.
Use the isolated Python 3.11 / MediaPipe 0.10.21 environment for this script.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

BASE = ROOT / 'results_v2/revision_20261025'
MODELS = ['rf', 'mlp', 'cnn']
LABELS = ['fist', 'one', 'peace', 'three', 'four', 'palm']
NAMES = {'rf': 'RF', 'mlp': 'MLP', 'cnn': 'CNN', 'gap': 'CNN GAP',
         'spatial': 'CNN spatial', 'mobilenet_v3_small': 'MobileNetV3-Small'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def verified_results(experiment):
    from handgesture.data import load_dataset
    from handgesture.training import read_run, verify_outputs
    from handgesture.revision import choose_cnn_across_seeds, checkpoint_identity, validate_final_matches_runs
    from handgesture.source_evaluation import join_source_predictions, summarize_source, bootstrap_source
    experiment = Path(experiment)
    # Check completeness before loading data or producing any output.
    runs = {}
    for seed in (42, 43, 44):
        for kind, architecture in [('rf', 'rf'), ('mlp', 'mlp'), ('cnn', 'gap'),
                                   ('cnn', 'spatial'), ('cnn', 'mobilenet_v3_small')]:
            folder = experiment / f'seed_{seed}' / ('candidates' if kind == 'cnn' else 'runs') / architecture
            run = read_run(folder)
            if run['protocol']['smoke_test'] is not False or run['protocol']['seed'] != seed:
                raise ValueError('Need full runs with registered seeds')
            if run['model'] != kind or run['config']['architecture'] != architecture:
                raise ValueError('Wrong model/architecture')
            runs[seed, architecture] = run
    frame, preparation = load_dataset(BASE / 'derived_data')
    if frame.split.value_counts().to_dict() != dict(train=20442, test=4715, validation=4621):
        raise ValueError('Wrong classifier cohort')
    manifest_hash = sha(BASE / 'derived_data/metadata/manifest.csv')
    for run in runs.values():
        if (run['protocol']['manifest_sha256'] != manifest_hash
                or run['protocol']['preprocessing_fingerprint'] != preparation['preprocessing_fingerprint']):
            raise ValueError('Run differs from locked data')
        predictions = pd.read_csv(Path(run['directory']) / 'validation_predictions.csv')
        truth = frame.loc[frame.split.eq('validation')].set_index('sample_id')
        if set(predictions.sample_id) != set(truth.index) or not np.array_equal(predictions.y_true, truth.loc[predictions.sample_id].class_id):
            raise ValueError('Validation truth differs from manifest')
    candidates = [r for r in runs.values() if r['model'] == 'cnn']
    chosen = choose_cnn_across_seeds(candidates)
    selection = read(experiment / 'cross_seed_selection.json')
    for key, value in chosen.items():
        if selection[key] != value:
            raise ValueError('CNN choice differs from validation matrix')
    if (selection['checkpoint_sha256'] != checkpoint_identity(candidates)
            or selection['derived_manifest_sha256'] != manifest_hash
            or selection['source_manifest_sha256'] != sha(BASE / 'source_data/metadata/manifest.csv')
            or selection['smoke_test'] is not False):
        raise ValueError('Selection provenance mismatch')
    source = pd.read_csv(BASE / 'source_data/metadata/manifest.csv')
    source_test = source.loc[source.split.eq('test')]
    accepted = frame.loc[frame.split.eq('test'), 'sample_id']
    finals, source_metrics = {}, {}
    bootstrap = None
    for seed in (42, 43, 44):
        seed_root = experiment / f'seed_{seed}'
        finals[seed] = verify_outputs(seed_root / 'final', BASE / 'derived_data')
        registered = {m: runs[seed, m] for m in ('rf', 'mlp')}
        registered['cnn'] = runs[seed, chosen['selected_architecture']]
        validate_final_matches_runs(finals[seed], registered)
        predictions = {m: result['predictions'] for m, result in finals[seed].items()}
        joined = join_source_predictions(source_test, accepted, predictions)
        source_metrics[seed] = summarize_source(joined)
        stored = read(seed_root / 'source_test_metrics.json')
        if stored != source_metrics[seed]:
            raise ValueError('Source metrics differ from recomputed predictions')
        saved = pd.read_csv(seed_root / 'source_test_predictions.csv').set_index('sample_id').loc[joined.sample_id]
        for col in joined:
            if not np.array_equal(saved[col].to_numpy() if col != 'sample_id' else saved.index.to_numpy(), joined[col].to_numpy()):
                raise ValueError(f'Source prediction mismatch: {col}')
        if seed == 42:
            bootstrap = bootstrap_source(joined)
            if bootstrap != read(seed_root / 'source_test_bootstrap.json'):
                raise ValueError('Bootstrap differs from registered resampling')
    return runs, selection, finals, source_metrics, bootstrap


def num(value, decimals=2):
    if not np.isfinite(value):
        return '—'
    return f'{value:.{decimals}f}'.replace('.', ',')


def pct(value):
    return num(100 * value) + '%'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def interval(value):
    return f"[{pct(value['lower'])}; {pct(value['upper'])}]"


def replace_marker(text, prefix, content):
    pattern = r'\[CHỜ KẾT QUẢ: ' + re.escape(prefix) + r'[^\n]*\]'
    text, count = re.subn(pattern, lambda _: content, text)
    if count != 1:
        raise ValueError(f'Expected one report marker: {prefix}, found {count}')
    return text


def export_result_tables(work, runs, selection, finals, source_metrics, bootstrap, benchmark):
    tables = Path(work)/'tables'
    tables.mkdir(exist_ok=False)
    training, candidates, measured, per_class = [], [], [], []
    source = pd.read_csv(BASE/'source_data/metadata/manifest.csv')
    support = source.loc[source.split.eq('test')].groupby('class_id').size()
    for (seed, architecture), run in sorted(runs.items()):
        history = pd.read_csv(Path(run['directory'])/'history.csv')
        training.append(dict(seed=seed, architecture=architecture, model=run['model'],
            actual_epochs=None if architecture=='rf' else len(history),
            best_epoch=run['config'].get('best_epoch'), training_time_s=run['training_time_s'],
            fit_wall_time_s=run['fit_wall_time_s'], device=run['environment']['device'],
            cpu=run['environment']['cpu'], cpu_count=run['environment'].get('cpu_count'),
            gpu=run['environment'].get('gpu')))
        if run['model']=='cnn':
            candidates.append(dict(seed=seed, architecture=architecture,
                validation_macro_f1=run['validation_metrics']['macro_f1'],
                validation_loss=run['validation_loss'],
                selected=architecture==selection['selected_architecture'],
                checkpoint_sha256=run['artifact_sha256']['model.pt']))
    for seed in (42,43,44):
        for model in MODELS:
            metrics=finals[seed][model]['metrics']; source_row=source_metrics[seed][model]
            measured.append(dict(seed=seed,model=model,architecture=metrics['config']['architecture'],
                **{key:metrics[key] for key in ['accuracy','macro_precision','macro_recall','macro_f1']},
                correct=source_row['correct'],accepted_samples=source_row['accepted_samples'],
                source_samples=source_row['source_samples'],success_source=source_row['success_source'],
                macro_recall_source=source_row['macro_recall_source']))
            for class_id,gesture in enumerate(LABELS):
                row=metrics['classification_report'][gesture]
                per_class.append(dict(seed=seed,model=model,class_id=class_id,gesture=gesture,
                    precision=row['precision'],recall=row['recall'],f1=row['f1-score'],
                    accepted_support=int(row['support']),source_support=int(support[class_id]),
                    source_recall=source_row['source_recall_by_class'][str(class_id)]))
    pd.DataFrame(training).to_csv(tables/'training_runs.csv',index=False)
    pd.DataFrame(candidates).to_csv(tables/'cnn_validation_candidates.csv',index=False)
    measured=pd.DataFrame(measured)
    measured.to_csv(tables/'test_metrics_all_seeds.csv',index=False)
    pd.DataFrame(per_class).to_csv(tables/'per_class_all_seeds.csv',index=False)
    summary=[]
    for model in MODELS:
        group=measured.loc[measured.model.eq(model)]
        for metric in ['accuracy','macro_precision','macro_recall','macro_f1','success_source','macro_recall_source']:
            summary.append(dict(model=model,metric=metric,seeds=3,mean=float(group[metric].mean()),
                                sample_std=float(group[metric].std(ddof=1))))
    pd.DataFrame(summary).to_csv(tables/'seed_summary.csv',index=False)
    intervals=[]
    for model,metrics in bootstrap['models'].items():
        for metric,ci in metrics.items():
            intervals.append(dict(model=model,model_seed=42,metric=metric,**ci,
                confidence_level=bootstrap['confidence_level'],resampling_unit=bootstrap['resampling_unit'],
                people=bootstrap['people'],bootstrap_samples=bootstrap['bootstrap_samples'],
                bootstrap_seed=bootstrap['seed']))
    pd.DataFrame(intervals).to_csv(tables/'bootstrap_seed42.csv',index=False)
    benchmark.to_csv(tables/'benchmark_summary.csv',index=False)
    lines=['# Kết quả đầy đủ đã xác minh','',
           f"CNN được chọn bằng validation: **{NAMES[selection['selected_architecture']]}**.",'',
           'Các tỷ lệ trong CSV dùng miền [0, 1]. Độ lệch chuẩn là độ lệch chuẩn mẫu của ba seed trên cùng split; CI bootstrap chỉ áp dụng cho model seed 42.','',
           table(['Seed','Mô hình','Accuracy','Macro-F1','Đúng / nguồn'],
                 [[r.seed,NAMES[r.model],pct(r.accuracy),pct(r.macro_f1),f'{r.correct} / {r.source_samples}'] for r in measured.itertuples()]),'',
           'Benchmark CPU giữ ranh giới inference-only và RGB pipeline; không suy FPS webcam. Camera chỉ được minh họa định tính bằng ảnh lịch sử.','',
           'Nguồn và kiểm tra: [full_verification.json](full_verification.json). CSV tổng hợp: [tables/](tables/).','']
    (Path(work)/'results_summary.md').write_text('\n'.join(lines))
    write(tables/'table_manifest.json',dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        ratios='fractions in [0,1]; multiply by 100 for percent',
        source_manifest_sha256=sha(BASE/'source_data/metadata/manifest.csv'),
        derived_manifest_sha256=sha(BASE/'derived_data/metadata/manifest.csv'),
        outputs={p.name:sha(p) for p in tables.glob('*.csv')}))


def figures(output, runs, selection, finals, source_metrics, bootstrap, benchmark):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new figure directory; existing figures are immutable')
    output.mkdir(parents=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    def save(fig, name):
        fig.savefig(output / (name + '.png'), dpi=240)
        fig.savefig(output / (name + '.svg'))
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 7.4), layout='constrained')
    for ax, key, title in zip(axes.flat[:3], ['accuracy', 'macro_f1', 'success_source'],
                               ['Accuracy — ảnh hợp lệ', 'Macro-F1 — ảnh hợp lệ', 'Tỷ lệ đúng — toàn nguồn']):
        for seed in (42, 43, 44):
            values = [100 * (source_metrics[seed][m][key] if key == 'success_source' else finals[seed][m]['metrics'][key]) for m in MODELS]
            ax.plot(range(3), values, marker='o', label=f'Seed {seed}')
        ax.set(title=title, ylabel='%', xticks=range(3), xticklabels=['RF', 'MLP', 'CNN'])
        ax.grid(axis='y', alpha=.2); ax.legend(fontsize=9)
    ax = axes.flat[3]
    for i, m in enumerate(MODELS):
        value = 100 * source_metrics[42][m]['success_source']; ci = bootstrap['models'][m]['success_source']
        ax.errorbar(i, value, yerr=[[value-100*ci['lower']], [100*ci['upper']-value]], fmt='o', capsize=4)
    ax.set(title='Seed 42 — CI 95% theo người', ylabel='Tỷ lệ đúng nguồn (%)', xticks=range(3), xticklabels=['RF', 'MLP', 'CNN'])
    save(fig, 'F09_chat_luong_mo_hinh')
    architecture = selection['selected_architecture']
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 7.2), layout='constrained')
    for row, model in enumerate(['mlp', architecture]):
        run = runs[42, model]; history = pd.read_csv(Path(run['directory']) / 'history.csv')
        for col, metric in enumerate(['loss', 'macro_f1']):
            ax = axes[row, col]
            for split in ['train', 'validation']:
                ax.plot(history.epoch, history[f'{split}_{metric}'], label=split)
            ax.axvline(run['config']['best_epoch'], color='#444444', linestyle='--', linewidth=.9, label='Epoch được chọn')
            if model == 'mobilenet_v3_small':
                ax.axvline(5.5, color='#aaaaaa', linestyle=':', linewidth=1)
            ax.set(title=f"{NAMES[model]} — {'loss' if metric == 'loss' else 'macro-F1'}", xlabel='Epoch')
            ax.legend(fontsize=9); ax.grid(alpha=.15)
    save(fig, 'F10_dien_bien_huan_luyen')
    count_scale_max = int(finals[42]['rf']['predictions'].y_true.value_counts().max())
    for normalized, suffix in [(False, 'a_so_dem'), (True, 'b_chuan_hoa')]:
        fig, axes = plt.subplots(3, 1, figsize=(6.6, 9.5), layout='constrained')
        for ax, m in zip(axes, MODELS):
            p = finals[42][m]['predictions']; cm = confusion_matrix(p.y_true, p.y_pred, labels=range(6))
            values = cm / cm.sum(axis=1, keepdims=True) if normalized else cm
            ax.imshow(values, cmap='Blues', vmin=0, vmax=1 if normalized else count_scale_max)
            ax.set(title=NAMES[m] + (' (%)' if normalized else ''), xticks=range(6), xticklabels=LABELS, yticks=range(6), yticklabels=LABELS,
                   xlabel='Dự đoán', ylabel='Nhãn thật')
            for label in ax.get_xticklabels():
                label.set_rotation(30)
                label.set_ha('right')
            for i in range(6):
                for j in range(6):
                    label = f'{100*values[i,j]:.1f}' if normalized else str(cm[i,j])
                    ax.text(j, i, label, ha='center', va='center', fontsize=9,
                            color='white' if values[i,j] > .5 * (1 if normalized else count_scale_max) else '#111111')
        save(fig, 'F11' + suffix)
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.8), layout='constrained')
    for ax, scope, title in zip(axes, ['inference_only', 'source_pipeline_all', 'source_pipeline_success'],
                                ['Inference-only', 'RGB pipeline — toàn bộ mẫu', 'RGB pipeline — mẫu thành công']):
        rows = benchmark.loc[benchmark.scope.eq(scope)].set_index('model').loc[MODELS]
        for shift, metric in [(-.18, 'p50_ms'), (.18, 'p95_ms')]:
            ax.bar(np.arange(3)+shift, rows[metric], width=.34, label='Median' if metric == 'p50_ms' else 'p95')
        ax.set(title=title, ylabel='Độ trễ (ms)', xticks=range(3), xticklabels=['RF', 'MLP', 'CNN'])
        if scope == 'inference_only':
            ax.set_yscale('log')
            ax.set_title('Inference-only — thang log')
            positive = rows[['p50_ms', 'p95_ms']].to_numpy()
            positive = positive[positive > 0]
            ax.set_ylim(10**np.floor(np.log10(positive.min())), 10**np.ceil(np.log10(positive.max())))
        ax.legend(); ax.grid(axis='y', alpha=.2)
    save(fig, 'F12_chi_phi_xu_ly')


def populate(text, output, runs, selection, finals, source_metrics, bootstrap, benchmark, benchmark_protocol):
    import os
    relative = os.path.relpath(output, ROOT / 'reports/final')
    # Number figures by their order in the report; asset IDs remain unchanged.
    text = re.sub(r'Hình ([67])(?=[. và])', lambda m: 'Hình ' + {'6': '10', '7': '11'}[m[1]], text)
    text = text.replace('batch size 1, một luồng và 20 lượt làm nóng.',
                        'batch size 1 và 20 lượt làm nóng. PyTorch và các thư viện được threadpoolctl quản lý được giới hạn một luồng; số luồng nội bộ của MediaPipe không được khẳng định là một.')
    text = text.replace('Các chỉ số huấn luyện, phân loại và benchmark được dành các mục riêng; khi chưa có hồ sơ đầy đủ đã xác minh, báo cáo đánh dấu phần còn chờ thay vì sử dụng kết quả của một phiên khác.',
                        'Các mục 4.5–4.9 sử dụng kết quả đầy đủ của 15 lượt huấn luyện, chín checkpoint cuối và benchmark CPU đã đối chiếu với manifest hiện tại. Các metric được kiểm tra lại từ dự đoán; số liệu của phiên dữ liệu khác và kiểm tra kỹ thuật rút gọn không được sử dụng. '
                        + f'Nguồn số liệu và định danh checkpoint được lưu trong [hồ sơ kết quả đã xác minh]({relative}/figure_sources.json).')
    text = text.replace('Hai mốc này là mục tiêu dự án, không phải tiêu chuẩn chung cho mọi hệ thống nhận diện cử chỉ và chưa được coi là kết quả đã đạt của phiên thực nghiệm hiện tại.',
                        'Hai mốc này là mục tiêu dự án, không phải tiêu chuẩn chung cho mọi hệ thống nhận diện cử chỉ. Mốc Accuracy được đối chiếu với kết quả từng seed tại mục 4.6; mốc FPS camera chưa được nghiệm thu định lượng.')
    text = text.replace('Môi trường thực chạy, thời gian train, thời gian toàn pha fit, số epoch thực tế và checkpoint tốt nhất cần được tổng hợp từ từng lượt đầy đủ.',
                        'Môi trường thực chạy, thời gian train, thời gian toàn pha fit, số epoch thực tế và checkpoint tốt nhất được tổng hợp từ từng lượt đầy đủ.')
    text = text.replace('Các chỉ số cần báo cáo gồm Accuracy, macro-Precision, macro-Recall và macro-F1',
                        'Các chỉ số được báo cáo gồm Accuracy, macro-Precision, macro-Recall và macro-F1')
    def image(stem, caption):
        return f'![{caption}]({relative}/{stem}.png)\n\n*{caption}*'
    architecture = selection['selected_architecture']
    env = runs[42, 'mlp']['environment']; versions = env['versions']
    cpus = ', '.join(sorted({r['environment']['cpu'] for r in runs.values()}))
    gpus = ', '.join(sorted({r['environment']['gpu'] for r in runs.values() if r['environment'].get('gpu')}))
    timing = []
    for (seed, model), run in sorted(runs.items()):
        history = pd.read_csv(Path(run['directory']) / 'history.csv')
        timing.append([seed, NAMES[model], '—' if model == 'rf' else len(history),
                       run['config'].get('best_epoch', '—'), num(run['training_time_s']/60), num(run['fit_wall_time_s']/60)])
    block = (f"Các lượt mạng nơ-ron được thực hiện trên GPU {gpus}; các máy chạy ghi nhận CPU {cpus}, Python {env['python']}, "
             f"PyTorch {versions['torch']}, torchvision {versions['torchvision']}, MediaPipe {versions['mediapipe']} và scikit-learn {versions['scikit-learn']}. "
             "RF sử dụng CPU. Bảng thời gian dưới đây tổng hợp đủ 15 lượt đầy đủ. Thời gian train của RF là thời gian `fit`; "
             "đối với mạng nơ-ron, đây là tổng thời gian các batch huấn luyện, gồm nạp dữ liệu và loại trừ validation. "
             "Thời gian toàn pha fit còn gồm validation và thao tác trong vòng fit; không gồm cài đặt môi trường hoặc chuẩn bị dữ liệu.\n\n"
             + '**Bảng 8. Thời gian huấn luyện và checkpoint được chọn của 15 lượt đầy đủ.**\n\n'
             + table(['Seed', 'Mô hình', 'Epoch thực chạy', 'Epoch tốt nhất', 'Train (phút)', 'Toàn pha fit (phút)'], timing)
             + '\n\nCác lượt phục hồi và lượt tiếp nối sử dụng cùng giao thức; dữ liệu của lượt tiếp nối được sao chép sang ổ làm việc và xác minh lại hash. '
               'Khác biệt đường dẫn lưu trữ có thể ảnh hưởng thời gian nạp ảnh, nên thời gian fit không được dùng để tách tác động riêng của kiến trúc.')
    text = replace_marker(text, 'Môi trường thực chạy', block)
    text = replace_marker(text, 'Hình diễn biến huấn luyện', image('F10_dien_bien_huan_luyen',
        f'Hình 6. Loss và macro-F1 của MLP và {NAMES[architecture]} ở seed 42; đường đứt chỉ epoch được chọn bằng validation.'
        + (' Đường chấm phân tách giai đoạn đóng băng và fine-tune.' if architecture == 'mobilenet_v3_small' else '')))
    rows = []
    for a in ['gap', 'spatial', 'mobilenet_v3_small']:
        group = [runs[s, a] for s in (42, 43, 44)]
        rows.append([NAMES[a], *[pct(r['validation_metrics']['macro_f1']) for r in group],
                     pct(np.mean([r['validation_metrics']['macro_f1'] for r in group])),
                     num(np.mean([r['validation_loss'] for r in group]), 4)])
    chosen_hashes = [[s, runs[s, architecture]['artifact_sha256']['model.pt']] for s in (42, 43, 44)]
    text = replace_marker(text, 'Bảng lựa chọn ba ứng viên',
        '**Bảng 9. Lựa chọn kiến trúc CNN bằng validation trên ba seed.**\n\n'
        + table(['Ứng viên', 'F1 seed 42', 'F1 seed 43', 'F1 seed 44', 'F1 trung bình', 'Loss trung bình'], rows)
        + f"\n\nKiến trúc được chọn là **{NAMES[architecture]}**, theo macro-F1 validation trung bình của ba seed và quy tắc phá hòa đã đăng ký. "
          'Các checkpoint tương ứng được định danh bằng SHA-256; lựa chọn kiến trúc được lưu trước khi đánh giá test.\n\n'
        + '**Bảng 10. Định danh checkpoint của kiến trúc CNN được chọn.**\n\n'
        + table(['Seed', 'SHA-256 checkpoint CNN'], chosen_hashes))
    rows = []
    for seed in (42, 43, 44):
        for m in MODELS:
            metrics = finals[seed][m]['metrics']
            rows.append([seed, NAMES[m], *[pct(metrics[k]) for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']],
                         source_metrics[seed][m]['correct']])
    summary = []
    for m in MODELS:
        cells = []
        for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']:
            values = [finals[s][m]['metrics'][k] for s in (42, 43, 44)]
            cells.append(f'{pct(np.mean(values))} ± {num(100*np.std(values, ddof=1))} điểm %')
        summary.append([NAMES[m], *cells])
    cis = [[NAMES[m], interval(bootstrap['models'][m]['accuracy_conditional']),
            interval(bootstrap['models'][m]['macro_f1_conditional'])] for m in MODELS]
    target_note = 'Đối chiếu mốc Accuracy 92% trên test hợp lệ: ' + '; '.join(
        f"{NAMES[m]} đạt ở {sum(finals[s][m]['metrics']['accuracy'] >= .92 for s in (42,43,44))}/3 lượt seed"
        for m in MODELS) + '. Đây là đối chiếu trên cohort hiện tại, không thay thế đánh giá camera hoặc cam kết chất lượng trên phân bố khác.'
    mlp_f1 = np.mean([finals[s]['mlp']['metrics']['macro_f1'] for s in (42,43,44)])
    cnn_f1 = np.mean([finals[s]['cnn']['metrics']['macro_f1'] for s in (42,43,44)])
    paired = bootstrap['differences']['cnn_minus_mlp']['macro_f1_conditional']
    pair_low, pair_high = -paired['upper'], -paired['lower']
    paired_note = (f"Chênh lệch macro-F1 trung bình giữa MLP và CNN là {num(100*(mlp_f1-cnn_f1))} điểm phần trăm. "
                   f"Ở seed 42, CI bootstrap 95% theo người của chênh lệch MLP − CNN là [{num(100*pair_low)}; {num(100*pair_high)}] điểm phần trăm. "
                   + ('Khoảng này bao gồm 0; nhóm chỉ mô tả thứ hạng điểm và không khẳng định ưu thế thống kê rõ ràng của MLP so với CNN ở seed 42. '
                      if pair_low <= 0 <= pair_high else 'Khoảng này không bao gồm 0 trong phép so sánh cố định ở seed 42. ')
                   + 'CI của cặp checkpoint seed 42 không được diễn giải thành CI của chênh lệch trung bình ba seed.')
    text = replace_marker(text, 'Accuracy, macro-Precision',
        '**Bảng 11. Chất lượng phân loại trên cùng 4.715 ảnh test hợp lệ.**\n\n'
        + table(['Seed', 'Mô hình', 'Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1', 'Số đúng / 4.715'], rows)
        + '\n\n**Bảng 12. Trung bình ± độ lệch chuẩn mẫu trên ba seed.**\n\n'
        + table(['Mô hình', 'Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1'], summary)
        + '\n\n**Bảng 13. Khoảng bootstrap 95% theo người, chỉ áp dụng cho checkpoint seed 42.**\n\n'
        + table(['Mô hình', 'CI Accuracy', 'CI macro-F1'], cis) + '\n\n' + paired_note + '\n\n' + target_note + '\n\n'
        + image('F09_chat_luong_mo_hinh', 'Hình 7. Chất lượng trên ba seed và khoảng tin cậy theo người của seed 42; CI không đại diện trung bình ba seed.'))
    rows = []
    for m in MODELS:
        for c, gesture in enumerate(LABELS):
            r = finals[42][m]['metrics']['classification_report'][gesture]
            rows.append([NAMES[m], gesture, *[pct(r[k]) for k in ['precision', 'recall', 'f1-score']],
                         int(r['support']), pct(source_metrics[42][m]['source_recall_by_class'][str(c)])])
    text = replace_marker(text, 'Precision, Recall, F1 từng lớp',
        'Bảng dưới đây sử dụng checkpoint seed 42 đã định trước; các lượt seed khác được lưu trong hồ sơ thực nghiệm.\n\n'
        + '**Bảng 15. Chất lượng từng lớp trên ảnh hợp lệ và recall trên nguồn, seed 42.**\n\n'
        + table(['Mô hình', 'Lớp', 'Precision', 'Recall', 'F1', 'Support hợp lệ', 'Recall nguồn'], rows))
    text = replace_marker(text, 'Ma trận nhầm lẫn',
        image('F11a_so_dem', 'Hình 8a. Ma trận nhầm lẫn số đếm của RF, MLP và CNN, seed 42, cùng 4.715 ảnh test hợp lệ.')
        + '\n\n' + image('F11b_chuan_hoa', 'Hình 8b. Ma trận nhầm lẫn chuẩn hóa theo nhãn thật (%), cùng thứ tự lớp và checkpoint với Hình 8a.'))
    error_notes = []
    for m in MODELS:
        p = finals[42][m]['predictions']
        pairs = p.loc[p.y_true.ne(p.y_pred)].groupby(['y_true', 'y_pred']).size().sort_values(ascending=False).head(3)
        examples = ', '.join(f'{LABELS[int(a)]} → {LABELS[int(b)]}: {int(count)} ảnh' for (a,b), count in pairs.items())
        error_notes.append(f"{NAMES[m]}: {examples if examples else 'không có ảnh phân loại sai'}")
    old_errors = 'Gallery lỗi, nếu bổ sung, phải ghép ảnh nguồn, ROI, nhãn thật và dự đoán theo cùng ID. Các giải thích về nhãn, tư thế, ánh sáng hoặc ROI chỉ được coi là nguyên nhân sau khi có kiểm tra phù hợp. Quan sát một số ví dụ không đủ để ước lượng tỷ lệ của từng nguyên nhân trong toàn test.'
    text = text.replace(old_errors, 'Ở seed 42, các cặp nhầm có số ảnh lớn nhất là: ' + '; '.join(error_notes)
                        + '. Đây là thống kê số đếm; mức độ rủi ro theo lớp cần được xem cùng recall và support. '
                          'Các dự đoán sai chưa được gán nguyên nhân bằng một quy trình đánh giá thủ công, nên nhóm không quy lỗi cho ánh sáng, tư thế hoặc chất lượng ROI chỉ từ ma trận nhầm lẫn.', 1)
    rows = [[s, NAMES[m], source_metrics[s][m]['correct'], pct(source_metrics[s][m]['success_source']),
             pct(source_metrics[s][m]['macro_recall_source'])] for s in (42, 43, 44) for m in MODELS]
    cirows = [[NAMES[m], interval(bootstrap['models'][m]['success_source']),
               interval(bootstrap['models'][m]['macro_recall_source'])] for m in MODELS]
    text = replace_marker(text, 'Số ảnh đúng, tỷ lệ đúng',
        '**Bảng 16. Hiệu quả trên toàn bộ test nguồn, giữ cả ảnh không tạo được đầu vào.**\n\n'
        + table(['Seed', 'Mô hình', 'Số đúng / 5.367', 'Tỷ lệ đúng nguồn', 'Macro-recall nguồn'], rows)
        + '\n\n**Bảng 17. Khoảng bootstrap 95% theo người cho hiệu quả nguồn, checkpoint seed 42.**\n\n'
        + table(['Mô hình', 'CI tỷ lệ đúng nguồn', 'CI macro-recall nguồn'], cirows)
        + f"\n\nVới MLP, Accuracy có điều kiện trung bình là {pct(np.mean([finals[s]['mlp']['metrics']['accuracy'] for s in (42,43,44)]))}, "
          f"còn tỷ lệ đúng trên nguồn trung bình là {pct(np.mean([source_metrics[s]['mlp']['success_source'] for s in (42,43,44)]))}. "
          'Chênh lệch phản ánh việc 652 ảnh nguồn không tạo được đầu vào, bên cạnh các ảnh bị classifier dự đoán sai. '
          'Với cách xử lý hiện tại, ngay cả classifier dự đoán đúng mọi ảnh hợp lệ thì tỷ lệ đúng nguồn cũng không vượt coverage test 87,85%.')
    scopes = {'inference_only': 'Inference-only', 'source_pipeline_all': 'RGB — toàn nguồn',
              'source_pipeline_success': 'RGB — thành công'}
    rows = [[NAMES[r.model], scopes[r.scope], r.samples, num(r.p50_ms), num(r.p95_ms)] for r in benchmark.itertuples()]
    cpu = benchmark_protocol['environment']
    fastest_inference = benchmark.loc[benchmark.scope.eq('inference_only')].sort_values('p50_ms').iloc[0]
    fastest_rgb = benchmark.loc[benchmark.scope.eq('source_pipeline_all')].sort_values('p50_ms').iloc[0]
    text = replace_marker(text, 'Benchmark CPU',
        f"Benchmark sử dụng CPU {cpu['cpu']}, Python {cpu['python']}, PyTorch {cpu['versions']['torch']} và MediaPipe {cpu['versions']['mediapipe']}; "
        'PyTorch và các thư viện do threadpoolctl quản lý được giới hạn một luồng; số luồng nội bộ của MediaPipe không được khẳng định là một. Batch size là 1, warm-up 20 lượt. Danh sách 200 ảnh nguồn được chọn cố định bằng seed 42; '
        'inference-only dùng phần ảnh hợp lệ trong danh sách này.\n\n'
        + '**Bảng 18. Benchmark CPU theo phạm vi xử lý, checkpoint seed 42.**\n\n'
        + table(['Mô hình', 'Phạm vi', 'Số mẫu', 'Median (ms)', 'p95 (ms)'], rows) + '\n\n'
        + 'Số ảnh tạo được dự đoán trong phép đo RGB: '
        + '; '.join(f"{NAMES[m]}: {int(benchmark.loc[benchmark.model.eq(m) & benchmark.scope.eq('source_pipeline_success'), 'samples'].iloc[0])}/200" for m in MODELS)
        + '. Đây là tỷ lệ xử lý thành công trên tập benchmark, không phải Accuracy.\n\n'
        + f"Trên cấu hình đã đo, {NAMES[fastest_inference['model']]} có median inference-only thấp nhất, {num(fastest_inference['p50_ms'])} ms. "
          f"Trong phạm vi RGB pipeline toàn nguồn, {NAMES[fastest_rgb['model']]} cũng có median thấp nhất, {num(fastest_rgb['p50_ms'])} ms, "
          f"với p95 {num(fastest_rgb['p95_ms'])} ms. Chênh lệch giữa hai ranh giới timing cho thấy inference-only không đại diện thời gian từ ảnh RGB đến nhãn; "
          'kết quả này chưa gồm lọc dự đoán theo thời gian và hiển thị camera.\n\n'
        + image('F12_chi_phi_xu_ly', 'Hình 9. Chi phí xử lý CPU của checkpoint seed 42; ô inference-only dùng thang log. RGB pipeline loại trừ giải mã ảnh, camera và hiển thị; không quy đổi thành FPS webcam.'))
    mean_f1 = {m: np.mean([finals[s][m]['metrics']['macro_f1'] for s in (42, 43, 44)]) for m in MODELS}
    ranked = max(mean_f1, key=mean_f1.get)
    conclusion = (f"Thực nghiệm đầy đủ gồm 15 lượt huấn luyện trên ba seed. {NAMES[architecture]} được chọn làm nhánh CNN bằng validation. "
                  f"Trong ba pipeline cuối, {NAMES[ranked]} có macro-F1 test trung bình cao nhất, đạt {pct(mean_f1[ranked])}. "
                  'Thứ hạng này mô tả cohort và giao thức hiện tại, không chứng minh ưu thế trên mọi phân bố dữ liệu. '
                  'Benchmark CPU đã phân biệt inference-only và RGB pipeline; ảnh giao diện chỉ hỗ trợ đánh giá định tính hai chế độ hiển thị. '
                  'Chưa có phép đo định lượng để kết luận hệ thống đạt mục tiêu FPS camera.')
    old = 'Chưa có đầy đủ kết quả huấn luyện và benchmark của phiên hiện tại được xác minh để kết luận mô hình nào tốt nhất, mức Accuracy nào đã đạt hoặc hệ thống có đáp ứng mốc FPS mục tiêu hay không. Các kết luận về ưu thế mô hình và triển khai camera chỉ được đưa ra sau khi có bằng chứng đúng phiên dữ liệu và checkpoint.'
    if old not in text:
        raise ValueError('Conclusion changed; review before applying results')
    text = text.replace(old, conclusion, 1)
    old = 'Ưu tiên tiếp theo là hoàn tất đánh giá đầy đủ theo giao thức đã khóa, xác minh dự đoán và checkpoint, sau đó bổ sung các chỉ số có điều kiện, chỉ số nguồn, biến thiên seed và khoảng bootstrap theo người. Benchmark cần giữ hai ranh giới timing rõ ràng trước khi mở rộng sang đo trải nghiệm camera.'
    text = text.replace(old, 'Ưu tiên tiếp theo là đánh giá trên một tập người và phiên chụp độc lập hơn, đồng thời mở rộng phép đo từ ảnh offline sang luồng camera có nhãn. Các thí nghiệm tiếp nối cần giữ rõ ranh giới timing, mẫu số đánh giá và quy trình lựa chọn mô hình bằng validation.', 1)
    abstract_end = 'nhằm phản ánh ảnh hưởng của bước phát hiện tay đến khả năng vận hành của hệ thống.'
    text = text.replace(abstract_end, abstract_end + f' Thực nghiệm ba seed chọn {NAMES[architecture]} cho nhánh CNN; {NAMES[ranked]} đạt macro-F1 test trung bình {pct(mean_f1[ranked])}, cao nhất trong ba pipeline được đối chiếu.', 1)
    text = text.replace('Nhánh CNN cuối chỉ được xác định sau khi kiểm tra đủ ma trận ba kiến trúc × ba seed.', 'Nhánh CNN cuối được xác định từ ma trận đầy đủ ba kiến trúc × ba seed.')
    text = text.replace('Bảng 8 xác định các mẫu số', 'Bảng 14 xác định các mẫu số')
    text = text.replace('**Bảng 8. Mẫu số đánh giá', '**Bảng 14. Mẫu số đánh giá')
    text = text.replace('Kết quả sau này vẫn cần', 'Kết quả vẫn cần')
    if '[CHỜ KẾT QUẢ:' in text:
        raise ValueError('Some pending markers remain; do not publish partial completion')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--figures', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--apply-report', action='store_true')
    args = parser.parse_args()
    report = ROOT / 'reports/final/bao_cao_chinh_sua.md'
    initial_hash = sha(report)
    runs, selection, finals, source_metrics, bootstrap = verified_results(args.experiment)
    args.work.mkdir(parents=True, exist_ok=True)
    write(args.work / 'full_verification.json', dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),
          experiment=str(args.experiment.resolve()), full_runs=15, final_checkpoints=9,
          selected_architecture=selection['selected_architecture'],
          manifest_sha256=sha(BASE / 'derived_data/metadata/manifest.csv'),
          run_json_sha256={f'{s}/{a}': sha(Path(r['directory'])/'run.json') for (s,a),r in runs.items()},
          final_files_sha256={f'seed_{s}/{m}/{name}':sha(Path(result['directory'])/name)
              for s,models in finals.items() for m,result in models.items()
              for name in ['metrics.json','test_predictions.csv','run.json']},
          bootstrap_sha256=sha(args.experiment/'seed_42/source_test_bootstrap.json')))
    if args.verify_only:
        print('Verified 15 full runs, nine final checkpoints, source metrics and bootstrap'); return
    from handgesture.benchmark import benchmark_repair
    from handgesture.runtime import atomic_json
    import importlib.metadata
    if importlib.metadata.version('mediapipe') != '0.10.21':
        raise ValueError('Benchmark requires locked MediaPipe 0.10.21')
    benchmark_dir = args.work / 'cpu_benchmark'
    if benchmark_dir.exists():
        raise ValueError('Existing benchmark needs explicit review; use a new work directory')
    benchmark = benchmark_repair(args.experiment/'seed_42/final', BASE/'derived_data', BASE/'source_data',
                                 ROOT/'assets/mediapipe/hand_landmarker.task', benchmark_dir)
    protocol = read(benchmark_dir/'protocol.json')
    export_result_tables(args.work, runs, selection, finals, source_metrics, bootstrap, benchmark)
    if args.figures is None:
        raise ValueError('--figures is required to generate the results pack')
    figures(args.figures, runs, selection, finals, source_metrics, bootstrap, benchmark)
    text = populate(report.read_text(), args.figures, runs, selection, finals, source_metrics, bootstrap, benchmark, protocol)
    write(args.figures/'figure_sources.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
          generator='scripts/complete_report_results.py', selection=selection,
          verification=str((args.work/'full_verification.json').resolve()),
          bootstrap=bootstrap, benchmark_protocol=protocol,
          figures=[
              dict(id='F09',report_figure='7',stem='F09_chat_luong_mo_hinh',
                   model_seeds=[42,43,44],ci_model_seed=42,scope='paired classifier and source test; subject bootstrap CI'),
              dict(id='F10',report_figure='6',stem='F10_dien_bien_huan_luyen',
                   model_seed=42,models=['mlp',selection['selected_architecture']],scope='recorded train and validation history'),
              dict(id='F11a',report_figure='8a',stem='F11a_so_dem',model_seed=42,
                   scope='test confusion counts',class_order=LABELS),
              dict(id='F11b',report_figure='8b',stem='F11b_chuan_hoa',model_seed=42,
                   scope='test confusion normalized by true class',class_order=LABELS),
              dict(id='F12',report_figure='9',stem='F12_chi_phi_xu_ly',model_seed=42,
                   scope='CPU inference-only and IMAGE RGB pipeline; not webcam FPS')],
          outputs={p.name: sha(p) for p in args.figures.iterdir() if p.suffix in {'.png','.svg'}}))
    (args.work/'bao_cao_completed_preview.md').write_text(text)
    if args.apply_report:
        if sha(report) != initial_hash:
            raise ValueError('Report changed during processing; inspect the preview')
        report.write_text(text)
    atomic_json(args.work/'completion.json', dict(verified=True, benchmark_complete=True,
                figures_complete=True, report_applied=args.apply_report, docx_modified=False,
                report_sha256=sha(report)))
    print(args.work/'completion.json')


if __name__ == '__main__':
    main()
