#!/usr/bin/env python3
"""Export report figures from locked local data; never train, open a camera or fetch.

Run with the existing shared environment. Output must be a new/empty directory.
Source images, old figures, checkpoints and the DOCX are read-only inputs.
"""
from pathlib import Path
import argparse
import ast
from datetime import datetime
import hashlib
import json
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results_v2/revision_20261025'
DEFAULT_OUTPUT = ROOT / 'reports/final/figures_revision_20261025'
EXPECTED_SOURCE = 'fdd5bf3d422c0fadf973cf5450bda649bdd243a647e800b62a62cc8c4a90dadf'
EXPECTED_DERIVED = '85a5073b86e6c92898162abea5c5fc9d9adead1bf53711c04dd1ce3639d7a75c'
METHOD_SAMPLE = 'train_val_peace/761b2d18-ca44-4af1-b47f-39f3bc71c7ac.jpg'
GREEN, ORANGE, BLUE, INK = '#168575', '#db8625', '#3474a7', '#203344'
SPLITS = ['train', 'validation', 'test']
SPLIT_LABELS = ['Train', 'Validation', 'Test']
CAMERA_CROP = (25, 101, 665, 581)  # Recorded camera area; discard only window chrome.
COUNT_SCREENSHOTS = [
    ('0', '09-26-56'), ('1', '09-23-39'), ('2', '09-24-15'),
    ('3', '09-24-37'), ('4', '09-25-05'), ('5', '09-26-16'),
]
RPS_SCREENSHOTS = [
    ('Kéo', '09-28-19'), ('Búa', '09-27-18'),
    ('Bao', '09-27-57'), ('Ngoài bộ cử chỉ', '09-28-34'),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text())


def constant(path, name):
    """Read literal constants without importing application/vision libraries."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Missing literal constant: {name}')


def safe_image(root, name, expected):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), 'Image path escapes input root')
    require(digest(path) == expected, f'Image hash mismatch: {path}')
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB')).copy()
    return path, rgb


class Exporter:
    def __init__(self, output):
        self.output = output
        self.inputs = {}
        self.figures = []

    def source(self, path):
        path = Path(path)
        self.inputs[relative(path)] = digest(path)
        return relative(path)

    def save(self, figure, stem):
        for suffix in ['.png', '.svg']:
            figure.savefig(self.output / (stem + suffix), dpi=300,
                           facecolor='white', bbox_inches='tight')
        plt.close(figure)
        return [stem + '.png', stem + '.svg']

    def record(self, figure_id, caption, files, sources, **extra):
        self.figures.append(dict(id=figure_id, caption=caption, files=files,
                                 sources=sources, **extra))


def load_inputs(export):
    source_root, derived_root = BASE / 'source_data', BASE / 'derived_data'
    src_path = source_root / 'metadata/manifest.csv'
    der_path = derived_root / 'metadata/manifest.csv'
    require(digest(src_path) == EXPECTED_SOURCE, 'Wrong source manifest')
    require(digest(der_path) == EXPECTED_DERIVED, 'Wrong derived manifest')
    prep = read_json(derived_root / 'metadata/preparation_report.json')
    require(prep['smoke_test'] is False, 'Cannot use a smoke dataset')
    require(prep['split_protocol'] == 'subject_disjoint', 'Need subject-disjoint data')
    require(prep['preprocessing']['detector_input_padding'] == 0, 'Wrong detector padding')
    require(prep['identity']['source_manifest_sha256'] == EXPECTED_SOURCE, 'Source identity differs')
    for folder, record in [(source_root, read_json(source_root / 'metadata/source_report.json')),
                           (derived_root, prep)]:
        for name, expected in record['artifact_sha256'].items():
            path = folder / 'metadata' / name
            require(path.resolve().is_relative_to((folder / 'metadata').resolve()), 'Unsafe metadata path')
            require(digest(path) == expected, f'Metadata hash mismatch: {name}')
            export.source(path)
    for path in [derived_root / 'metadata/preparation_report.json',
                 source_root / 'metadata/source_report.json',
                 ROOT / 'reports/revision_20261025/eda/gallery_samples.csv',
                 ROOT / 'handgesture/data.py', ROOT / 'handgesture/live.py',
                 ROOT / 'handgesture/preprocessing.py', ROOT / 'handgesture/revision.py',
                 ROOT / 'scripts/run_repair_training.py', Path(__file__)]:
        export.source(path)
    source = pd.read_csv(src_path, dtype={'user_id': str}, float_precision='round_trip')
    accepted = pd.read_csv(der_path, dtype={'user_id': str}, float_precision='round_trip')
    rejected = pd.read_csv(derived_root / 'metadata/rejections.csv', dtype={'user_id': str})
    require((len(source), len(accepted), len(rejected)) == (32547, 29778, 2769), 'Unexpected counts')
    require((source.user_id.nunique(), accepted.user_id.nunique()) == (7438, 7221), 'Unexpected person counts')
    for frame in [source, accepted, rejected]:
        require(frame.sample_id.is_unique, 'Duplicate sample IDs')
        require(frame.user_id.notna().all(), 'Missing user_id')
        require(set(frame.split) == set(SPLITS), 'Unexpected split values')
    require(source.groupby('user_id').split.nunique().max() == 1, 'Subjects cross splits')
    require(not set(accepted.sample_id) & set(rejected.sample_id), 'Accepted/rejected overlap')
    require(set(accepted.sample_id) | set(rejected.sample_id) == set(source.sample_id), 'Unaccounted source IDs')
    truth = source.set_index('sample_id')
    for frame in [accepted, rejected]:
        for column in ['class_id', 'gesture', 'split', 'user_id']:
            require(np.array_equal(frame[column].to_numpy(), truth.loc[frame.sample_id, column].to_numpy()),
                    f'Derived source truth mismatch: {column}')
    require(accepted.groupby('split').size().reindex(SPLITS).tolist() == [20442, 4621, 4715],
            'Unexpected accepted split counts')
    gestures = constant(ROOT / 'handgesture/data.py', 'GESTURES')
    require(gestures == ['fist', 'one', 'peace', 'three', 'four', 'palm'], 'Class mapping changed')
    require(prep['class_mapping'] == [{'class_id': i, 'gesture': g} for i, g in enumerate(gestures)],
            'Preprocessing class mapping changed')
    require(constant(ROOT / 'handgesture/live.py', 'RPS_LABELS') ==
            {'fist': 'Búa', 'peace': 'Kéo', 'palm': 'Bao'}, 'RPS mapping changed')
    source['accepted'] = source.sample_id.isin(accepted.sample_id)
    return source, accepted, gestures, prep


def overview_diagram(export):
    fig, ax = plt.subplots(figsize=(8, 10.6))
    ax.set(xlim=(0, 10), ylim=(0, 14.9)); ax.axis('off')
    ax.text(5, 14.55, 'Nhận diện số 0–5 và kéo–búa–bao', ha='center', fontsize=17, weight='bold')
    ax.text(2.45, 13.96, 'A. Thiết kế offline', ha='center', fontsize=13, weight='bold')
    ax.text(7.6, 13.96, 'B. Ứng dụng webcam', ha='center', fontsize=13, weight='bold')

    def box(x, y, text, color='#eef5fa', width=4.45, height=1.42):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                     boxstyle='round,pad=0.06', facecolor=color, edgecolor='#91aabc', linewidth=.9))
        ax.text(x, y, text, ha='center', va='center', fontsize=10.4, linespacing=1.45)

    def arrow(a, b, **kwargs):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
                                    linewidth=1.2, color=INK, **kwargs))

    left = [
        '32.547 ảnh nguồn · 7.438 người\nChia theo người, split cố định\nTrain / validation / test',
        'MediaPipe IMAGE · padding 0%\n29.778 hợp lệ · 2.769 no_hand\nTrain 20.442 · Val 4.621 · Test 4.715',
        'Landmark 63 chiều → RF / MLP\nROI RGB → ba ứng viên CNN\nGAP / spatial / MobileNetV3-Small',
        'Huấn luyện: seed 42 / 43 / 44\nCheckpoint: chọn bằng validation\nCNN: macro-F1 val trung bình 3 seed',
        'Khóa lựa chọn trước đánh giá test\n4.715 hợp lệ / 5.367 ảnh nguồn\nChỉ số trên tập hợp lệ và toàn nguồn',
        'Lưu checkpoint, scaler và cấu hình\nGhi hash, seed, manifest\nKết quả full mới: chờ xác minh',
    ]
    right = [
        'Khung hình camera RGB\nNạp checkpoint và runtime\nđã xác định cho phiên chạy',
        'MediaPipe VIDEO + tracking\nDùng cấu hình thực thi của phiên\nGhi fingerprint riêng nếu đổi runtime',
        'Tạo đầu vào phù hợp model\nLandmark / scaler MLP\nhoặc resize, chuẩn hóa ROI',
        'Một bộ phân loại đã nạp\nRF / MLP / CNN\nDự đoán một trong sáu lớp',
        'Lọc dự đoán theo thời gian\nConfidence ≥ 0,7\nCửa sổ 7 frame, ít nhất 5 phiếu',
        'Hai chế độ hiển thị\nSố 0–5 / Kéo–Búa–Bao\nLớp 1/3/4: ngoài bộ ba RPS',
    ]
    ys = [12.85, 10.7, 8.55, 6.4, 4.25, 2.1]
    for i, y in enumerate(ys):
        box(2.45, y, left[i], '#edf6f2' if i == 5 else '#eef5fa')
        box(7.6, y, right[i], '#edf6f2' if i == 5 else '#eef5fa')
        if i:
            arrow((2.45, ys[i - 1] - .79), (2.45, y + .79))
            arrow((7.6, ys[i - 1] - .79), (7.6, y + .79))
    ax.text(5, .72, 'Sơ đồ thiết kế; không xác nhận huấn luyện full đã hoàn tất.\n'
            'Ảnh webcam lịch sử không đại diện checkpoint mới; không suy Accuracy webcam.',
            ha='center', va='center', fontsize=10, color='#526477', linespacing=1.5)
    files = export.save(fig, 'F01_quy_trinh')
    export.record('F01', 'Quy trình thiết kế offline và ứng dụng webcam; kết quả full mới còn chờ xác minh.',
                  files, ['handgesture/preprocessing.py', 'handgesture/revision.py',
                          'scripts/run_repair_training.py', 'handgesture/live.py'], kind='design')


def method_figure(export, source, accepted, *, clean=False):
    row = accepted.set_index('sample_id').loc[METHOD_SAMPLE]
    original = source.set_index('sample_id').loc[METHOD_SAMPLE]
    require(row.split == 'train' and original.split == 'train', 'Method sample must be train')
    src_path, rgb = safe_image(BASE / 'source_data', original.image_path, original.image_sha256)
    roi_path, roi = safe_image(BASE / 'derived_data', row.image_path, row.image_sha256)
    features = row[[f'lm_{i}' for i in range(63)]].to_numpy(dtype=float).reshape(21, 3)
    require(np.isfinite(features).all() and np.allclose(features[0], 0), 'Invalid normalized wrist')
    require(np.isclose(np.linalg.norm(features, axis=1).max(), 1, atol=1e-5), 'Invalid normalization')
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 4.2), layout='constrained')
    axes[0].imshow(rgb)
    left, top, right, bottom = json.loads(row.roi_bbox)
    axes[0].add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, edgecolor=ORANGE, linewidth=1.8))
    if not clean:
        axes[0].set_title('Ảnh train và hộp ROI')
    axes[0].axis('off')
    ax = axes[1]
    for a, b in constant(ROOT / 'handgesture/live.py', 'CONNECTIONS'):
        ax.plot(features[[a, b], 0], features[[a, b], 1], color=GREEN, linewidth=1.8)
    ax.scatter(features[:, 0], features[:, 1], color=BLUE, s=21, zorder=3)
    ax.scatter([0], [0], color=ORANGE, s=50, zorder=4)
    if not clean:
        ax.annotate('Cổ tay (0, 0)', (0, 0), xytext=(-85, 12), textcoords='offset points',
                    fontsize=9, arrowprops={'arrowstyle':'-', 'color':ORANGE})
    ax.axhline(0, color='#bbc8d2', linewidth=.6); ax.axvline(0, color='#bbc8d2', linewidth=.6)
    ax.invert_yaxis(); ax.set_aspect('equal', adjustable='datalim'); ax.margins(.3)
    ax.set(xlabel='x tương đối', ylabel='y tương đối')
    axes[2].imshow(roi); axes[2].axis('off')
    if not clean:
        ax.set_title('21 điểm đã chuẩn hóa')
        axes[2].set_title('ROI cùng mã mẫu')
        fig.suptitle('Từ ảnh RGB đến biểu diễn bàn tay', fontsize=16, weight='bold')
    files = export.save(fig, 'F02_landmark_roi')
    export.record('F02', 'Một mẫu peace thuộc train: ảnh nguồn với hộp ROI, phép chiếu x/y của 21 '
                  'landmark chuẩn hóa và ROI. Không phải landmark thô chồng lên ảnh; z vẫn thuộc vector 63 chiều.',
                  files, [export.source(src_path), export.source(roi_path)],
                  sample_ids=[METHOD_SAMPLE], split='train', raw_landmark_overlay=False)


def dataset_figures(export, source, accepted, gestures):
    classes = source.groupby('gesture').accepted.agg(source='size', accepted='sum').reindex(gestures)
    classes['rejected'] = classes.source - classes.accepted
    splits = source.groupby('split').accepted.agg(source='size', accepted='sum').reindex(SPLITS)
    splits['rejected'] = splits.source - splits.accepted
    splits['source_people'] = source.groupby('split').user_id.nunique()
    splits['accepted_people'] = accepted.groupby('split').user_id.nunique()
    coverage = source.groupby(['split', 'gesture']).accepted.mean().unstack().reindex(index=SPLITS, columns=gestures)*100
    # Cross-check published EDA numbers rather than trusting titles from old PNGs.
    eda = ROOT / 'reports/revision_20261025/eda'
    for name, table in [('class_counts.csv', classes), ('split_counts.csv', splits)]:
        old = pd.read_csv(eda / name, index_col=0).reindex(table.index)
        require(np.array_equal(old[table.columns].to_numpy(), table.to_numpy()), f'EDA differs: {name}')
        export.source(eda / name)
    srcs = ['results_v2/revision_20261025/source_data/metadata/manifest.csv',
            'results_v2/revision_20261025/derived_data/metadata/manifest.csv']
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.8), layout='constrained')
    for ax, table, labels, title in [(axes[0], classes, gestures, 'A. Phân bố sáu lớp'),
                                    (axes[1], splits, SPLIT_LABELS, 'B. Phân chia theo người')]:
        x = np.arange(len(table))
        ax.bar(x, table.accepted, color=GREEN, label='Hợp lệ')
        ax.bar(x, table.rejected, bottom=table.accepted, color=ORANGE, label='Không phát hiện tay')
        for i, row in enumerate(table.itertuples()):
            ax.text(i, row.source * 1.025, number(row.source), ha='center', fontsize=9)
        ax.set(xticks=x, xticklabels=labels, ylabel='Số ảnh', title=title, ylim=(0, table.source.max()*1.2))
        ax.tick_params(axis='x', labelsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc='lower center',
               bbox_to_anchor=(.5, -.07), ncol=2)
    fig.suptitle('32.547 ảnh nguồn · 29.778 ảnh hợp lệ', fontsize=15, weight='bold')
    files += export.save(fig, 'F03a_phan_bo_anh')
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.8), layout='constrained')
    ax = axes[0]
    ax.imshow(coverage, vmin=75, vmax=100, cmap='YlGnBu', aspect='auto')
    for i in range(3):
        for j in range(6):
            value = coverage.iloc[i, j]
            ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=9,
                    color='white' if value > 91 else INK)
    ax.set(xticks=np.arange(6), xticklabels=gestures, yticks=np.arange(3), yticklabels=SPLIT_LABELS,
           title='C. Coverage theo lớp và tập (%)')
    ax.tick_params(axis='x', labelsize=9)
    ax = axes[1]; x = np.arange(3); width = .35
    for shift, field, color, label in [(-width/2, 'source_people', BLUE, 'Nguồn'),
                                       (width/2, 'accepted_people', GREEN, 'Còn ảnh hợp lệ')]:
        bars = ax.bar(x+shift, splits[field], width, color=color, label=label)
        ax.bar_label(bars, labels=[number(v) for v in splits[field]], fontsize=9, padding=3)
    ax.set(xticks=x, xticklabels=SPLIT_LABELS, ylabel='Số người', ylim=(0, 6400), title='D. Người trong mỗi tập')
    ax.legend(frameon=False, fontsize=9)
    files += export.save(fig, 'F03b_coverage_nguoi')
    export.record('F03', 'Phân bố ảnh, tỷ lệ tạo đầu vào hợp lệ và số người. Ba tập không giao user_id '
                  'trong phiên này; coverage không phải Accuracy, không bảo đảm test chưa từng được dự án quan sát.',
                  files, srcs)

    counts = source.groupby('user_id').size()
    labels = ['1', '2', '3–5', '6–10', '11–20', '21–50', f'51–{counts.max()}']
    buckets = pd.cut(counts, [0,1,2,5,10,20,50,np.inf], labels=labels).value_counts(sort=False)
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout='constrained')
    bars = ax.bar(labels, buckets, color=BLUE)
    ax.bar_label(bars, labels=[number(v) for v in buckets], padding=4)
    ax.set(title='Số ảnh theo người trong dữ liệu nguồn', xlabel='Số ảnh mỗi người', ylabel='Số người',
           ylim=(0, buckets.max()*1.18))
    files = export.save(fig, 'F04a_anh_theo_nguoi')
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout='constrained')
    ax.hist(source.width/source.height, bins=np.linspace(.3,2.4,35), color=BLUE, edgecolor='white')
    ax.set(title='Tỷ lệ khung ảnh nguồn', xlabel='Chiều rộng / chiều cao', ylabel='Số ảnh')
    files += export.save(fig, 'F04b_ty_le_khung')
    area_percent = source.annotation_bbox.map(lambda value: 100*np.prod(json.loads(value)[2:]))
    labels = ['≤ 1%', '1–2%', '2–5%', '5–10%', '10–20%', '> 20%']
    area_bin = pd.cut(area_percent, [0,1,2,5,10,20,np.inf], labels=labels, include_lowest=True)
    area = source.assign(area_bin=area_bin).groupby('area_bin', observed=False).accepted.agg(source='size', accepted='sum')
    area['coverage_pct'] = area.accepted/area.source*100
    old_area = pd.read_csv(eda / 'bbox_area_coverage.csv', index_col=0)
    require(np.allclose(old_area.to_numpy(), area.to_numpy()), 'BBox coverage differs from EDA')
    export.source(eda / 'bbox_area_coverage.csv')
    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout='constrained')
    bars = ax.bar(labels, area.coverage_pct, color=GREEN)
    ax.bar_label(bars, labels=[f'{v:.1f}%\nn={number(n)}' for v,n in zip(area.coverage_pct, area.source)],
                 fontsize=10, padding=5)
    ax.set(title='Coverage theo tỷ lệ diện tích bàn tay', xlabel='Diện tích bbox annotation / diện tích ảnh',
           ylabel='Tạo đầu vào hợp lệ (%)', ylim=(0,116), yticks=[0,20,40,60,80,100])
    files += export.save(fig, 'F04c_coverage_dien_tich')
    export.record('F04', 'Đặc điểm ảnh nguồn và coverage. Bbox diện tích lấy từ annotation, '
                  'khác ROI landmark; quan hệ thống kê này chưa chứng minh nguyên nhân thất bại.', files, srcs)


def gallery_figures(export, source, accepted, gestures):
    gallery = pd.read_csv(ROOT / 'reports/revision_20261025/eda/gallery_samples.csv')
    require(gallery.gesture.tolist() == gestures and gallery.split.eq('train').all(), 'Unexpected gallery selection')
    require(gallery.sample_id.is_unique, 'Duplicate gallery IDs')
    original_index, accepted_index = source.set_index('sample_id'), accepted.set_index('sample_id')
    files, inputs = [], []
    rps = constant(ROOT / 'handgesture/live.py', 'RPS_LABELS')
    for part in range(2):
        fig, axes = plt.subplots(3, 2, figsize=(7, 9.2), layout='constrained')
        for offset in range(3):
            selected = gallery.iloc[part*3+offset]
            row, original = accepted_index.loc[selected.sample_id], original_index.loc[selected.sample_id]
            require(row.split == original.split == 'train', 'Gallery must use train')
            require(selected.source_image_path == original.image_path and selected.roi_image_path == row.image_path,
                    'Gallery path differs from locked manifest')
            path, rgb = safe_image(BASE / 'source_data', original.image_path, original.image_sha256)
            roi_path, roi = safe_image(BASE / 'derived_data', row.image_path, row.image_sha256)
            inputs += [export.source(path), export.source(roi_path)]
            number_label = gestures.index(row.gesture)
            label = f'{number_label} · {rps[row.gesture]}' if row.gesture in rps else f'{number_label} · Ngoài bộ RPS'
            ax = axes[offset,0]; ax.imshow(rgb)
            left, top, right, bottom = json.loads(row.roi_bbox)
            ax.add_patch(Rectangle((left,top),right-left,bottom-top,fill=False,edgecolor=ORANGE,linewidth=1.6))
            ax.set_title(f'{row.gesture} → {label}', fontsize=11)
            axes[offset,1].imshow(roi); axes[offset,1].set_title('ROI cùng mẫu', fontsize=11)
        for ax in axes.flat:
            ax.axis('off')
            ax.set_anchor('N')
        fig.suptitle('Ảnh train và vùng bàn tay · ' + ('0–2' if part == 0 else '3–5'),
                     fontsize=15, weight='bold')
        files += export.save(fig, f'F05{"a" if part == 0 else "b"}_nguon_roi')
    export.record('F05', 'Sáu mẫu train được giữ nguyên từ gallery đã khóa; ảnh nguồn và ROI cùng ID. '
                  'Khung cam là ROI landmark; ánh xạ lớp phục vụ số 0–5 và ba cử chỉ RPS.',
                  files, inputs, sample_ids=gallery.sample_id.tolist(), split='train', selection='existing gallery; no test-based selection')


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf' / name), size)


def screenshot_collage(export, figure_id, items, title, stem):
    tile_w, tile_h, gap, margin, header, label_height = 640, 480, 24, 24, 135, 48
    columns, rows = 2, (len(items)+1)//2
    canvas = Image.new('RGB', (2*margin+columns*tile_w+gap,
                       header+rows*(tile_h+label_height)+gap*(rows-1)+margin+98), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin,20), title, font=font(38,True), fill=INK)
    draw.text((margin,76), 'Ảnh lịch sử · chưa xác định đầy đủ checkpoint/runtime', font=font(25), fill='#526477')
    sources, positions, panel_files = [], [], []
    panel_dir = export.output / 'webcam_panels'
    panel_dir.mkdir(exist_ok=True)
    for i, (label, stamp) in enumerate(items):
        path = ROOT / 'reports/final/webcam' / f'Screenshot From 2026-10-20 {stamp}.png'
        with Image.open(path) as image:
            require(image.size == (690,626), f'Unexpected screenshot dimensions: {path}')
            crop = image.convert('RGB').crop(CAMERA_CROP)
        x = margin+(i%columns)*(tile_w+gap)
        y = header+(i//columns)*(tile_h+label_height+gap)
        draw.text((x,y), label, font=font(30,True), fill=INK)
        canvas.paste(crop,(x,y+label_height))  # Lossless paste: no resampling or label changes.
        source_name = export.source(path); sources.append(source_name)
        panel_name = f'webcam_panels/{figure_id}_{i+1:02d}.png'
        crop.save(export.output/panel_name, dpi=(300,300)); panel_files.append(panel_name)
        positions.append(dict(source=source_name, label=label, crop_box=list(CAMERA_CROP),
                              panel=panel_name, destination_box=[x,y+label_height,x+tile_w,y+label_height+tile_h]))
    draw.text((margin,canvas.height-78), 'Chỉ minh họa giao diện; không phải kết quả checkpoint mới.', font=font(24), fill='#526477')
    draw.text((margin,canvas.height-43), 'FPS trên ảnh là tức thời, không dùng tính Accuracy hoặc FPS benchmark.', font=font(24), fill='#526477')
    filename = stem+'.png';canvas.save(export.output/filename,dpi=(300,300))
    export.record(figure_id, title+'. Các ảnh lịch sử mang mốc 20/10/2026 trong tên file; '
                  'chưa xác định đầy đủ checkpoint/runtime, không đại diện chất lượng model mới.',
                  [filename], sources, kind='historical_ui', layouts=positions,
                  companion_panels=panel_files, checkpoint=None, runtime=None,
                  timestamp_basis='source filenames only', screenshot_pixels_modified=False,
                  crop_scope='window chrome removed; camera area including all overlays retained')


def number(value):
    return f'{int(value):,}'.replace(',', '.')


def write_inventory(export, prep):
    outputs = {}
    for path in sorted(export.output.rglob('*')):
        if path.is_file():
            entry = dict(sha256=digest(path), bytes=path.stat().st_size)
            if path.suffix == '.png':
                with Image.open(path) as image: entry['pixels'] = list(image.size)
            outputs[str(path.relative_to(export.output))] = entry
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        generator='scripts/build_report_figures.py', source_manifest_sha256=EXPECTED_SOURCE,
        derived_manifest_sha256=EXPECTED_DERIVED, preprocessing_fingerprint=prep['preprocessing_fingerprint'],
        source_images=32547, accepted_images=29778, camera_opened=False, model_training_run=False,
        inputs=export.inputs, outputs=outputs, figures=export.figures,
        excluded=[dict(id='F08',reason='No no_hand/uncertain collection requested; out-of-RPS illustration included in F07')],
        pending=[dict(id=key, status='pending_verified_full_artifacts', reason=reason) for key,reason in [
            ('F09','Full quality metrics and source predictions not verified'),
            ('F10','Full histories and selected CNN not verified'),
            ('F11','Full seed-42 final predictions not verified'),
            ('F12','New CPU benchmark with both timing scopes not verified')]],
        kaggle_observation=dict(kernel='thanhmay2406/gesture-grouped-three-seed-20261025',
            status='CANCEL_ACKNOWLEDGED', observed_date='2026-10-28',
            scope='Read-only observation during preceding plan; generator makes no network requests'),
        limitations=['Historical screenshots have no verified model/runtime identity',
                     'No training, benchmark, camera capture or DOCX rendering performed',
                     'Dataset sample images retain source license requirements; generated files do not grant redistribution rights'])
    (export.output/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines = ['# Hình chuẩn bị cho báo cáo', '',
        'F01–F07 đã xuất từ tài nguyên local; chưa chèn vào DOCX. Không mở camera, không huấn luyện hoặc benchmark.', '',
        'Nguồn: 32.547 ảnh; 29.778 hợp lệ; test hợp lệ 4.715 / test nguồn 5.367. '
        'F06/F07 là giao diện lịch sử, không phải kết quả checkpoint mới.', '',
        '## Danh mục', '', '| ID | Nội dung và phạm vi | File |', '|---|---|---|']
    for figure in export.figures:
        links = ', '.join(f'[{file}]({file})' for file in figure['files'])
        lines.append(f"| {figure['id']} | {figure['caption']} | {links} |")
    lines += ['', '## Trạng thái còn chờ', '',
        'F08: miễn thu thập no_hand/uncertain theo yêu cầu; ô ngoài bộ ba RPS đã ghép trong F07.', '',
        'F09–F12: chờ artifact full được xác minh và benchmark mới. Không có hình giả/placeholder kết quả. '
        'Trạng thái Kaggle quan sát chỉ đọc ở lượt lập kế hoạch ngày 28/10/2026 là CANCEL_ACKNOWLEDGED; '
        'script sinh hình không kiểm tra Kaggle và không gọi retrieval có thể tái nhập huấn luyện.', '',
        '## Sử dụng trong Word', '',
        '- F01 nên dành một trang; F03/F04/F05 đã tách ô/dải để bố trí dễ đọc, giữ cùng ID trong caption.',
        '- F06 là hai cột × ba hàng, F07 hai cột × hai hàng. Nếu overlay quá nhỏ ở khổ in, '
        'dùng các ảnh riêng trong [webcam_panels](webcam_panels/) ở kích thước lớn hơn. Không suy FPS benchmark từ screenshot.',
        '- SVG giữ vector cho sơ đồ/biểu đồ; SVG có ảnh dataset vẫn chứa bitmap nguồn. PNG xuất 300 dpi; '
        'metadata DPI của screenshot không tạo thêm chi tiết gốc.',
        '- Caption phải giữ giới hạn lịch sử và phạm vi coverage. Công thức đầy đủ vẫn là Equation Word, không thay bằng F02.',
        '- Chưa render DOCX; cần kiểm tra bố cục/caption sau khi thực sự chèn hình.', '',
        '## Tái tạo và kiểm chứng', '',
        'Từ gốc repository, dùng môi trường chung đã có. Thư mục output phải mới hoặc trống:', '',
        '```bash', '~/.venv/bin/python -B scripts/build_report_figures.py --output /tmp/handgesture-report-figures-new', '```', '',
        'Không có tùy chọn ghi đè. [figure_manifest.json](figure_manifest.json) giữ hash input/output, ID train, '
        'crop box và vị trí pixel screenshot trong collage. Tham số --verify-only kiểm tra input mà không xuất hình.', '',
        'Các liên kết dữ liệu trong manifest phụ thuộc workspace local. Giữ attribution/giấy phép nguồn khi sử dụng ảnh; '
        'không coi việc tạo hình là quyền tái phân phối dataset.', '']
    (export.output/'README.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--method-only-clean', action='store_true',
                        help='Export only F02 without added titles or wrist annotation')
    args = parser.parse_args(); output = args.output.resolve()
    if not args.verify_only:
        require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
                'Output exists and is not empty; use a new directory')
    export = Exporter(output)
    source, accepted, gestures, prep = load_inputs(export)
    if args.verify_only:
        print('Locked source/derived metadata, truth, split and mapping verified; no figures written.')
        return
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
        'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
        'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#bac9d3','svg.fonttype':'none'})
    if args.method_only_clean:
        method_figure(export, source, accepted, clean=True)
        (output / 'sources.json').write_text(json.dumps(dict(
            generator=relative(Path(__file__)),
            command='--method-only-clean --output ' + relative(output),
            inputs=export.inputs, figures=export.figures,
            outputs={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()},
            titles_and_wrist_annotation=False,
        ), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'Exported clean F02 PNG/SVG: {output}')
        return
    overview_diagram(export)
    method_figure(export,source,accepted)
    dataset_figures(export,source,accepted,gestures)
    gallery_figures(export,source,accepted,gestures)
    screenshot_collage(export,'F06',COUNT_SCREENSHOTS,'Giao diện số đếm · 0–5','F06_so_dem')
    screenshot_collage(export,'F07',RPS_SCREENSHOTS,'Giao diện kéo–búa–bao','F07_keo_bua_bao')
    write_inventory(export,prep)
    print(json.dumps(dict(output=str(output),ready=[f['id'] for f in export.figures],
                          pending=['F09','F10','F11','F12']),ensure_ascii=False))


if __name__ == '__main__':
    main()
