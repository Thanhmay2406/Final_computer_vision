#!/usr/bin/env python3
"""Draw the current F01 without figure titles or external footnotes.

Counts come from the locked classifier manifest, not from the source cohort.
Does not run a detector, train, query Kaggle or open a camera.
"""
from pathlib import Path
import argparse
import csv
from collections import Counter
from datetime import datetime
import hashlib
import json
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results_v2/revision_20261025'
DEFAULT_OUTPUT = ROOT / 'reports/final/figures_revision_20261025'
STEM = 'F01_quy_trinh_hien_tai'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classifier_counts():
    manifest = BASE / 'derived_data/metadata/manifest.csv'
    verification = json.loads((BASE / 'training_input_verification.json').read_text())
    expected = verification['member_sha256']['derived_data/metadata/manifest.csv']
    if sha(manifest) != expected:
        raise ValueError('Classifier manifest differs from submitted input')
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    counts = dict(Counter(row['split'] for row in rows))
    if counts != {'train': 20442, 'validation': 4621, 'test': 4715}:
        raise ValueError(f'Unexpected classifier split: {counts}')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate classifier sample IDs')
    prep = json.loads((BASE / 'derived_data/metadata/preparation_report.json').read_text())
    if prep['smoke_test'] or prep['split_protocol'] != 'subject_disjoint':
        raise ValueError('Need full subject-disjoint data')
    if prep['split_counts'] != counts or prep['counts']['accepted'] != len(rows):
        raise ValueError('Preparation counts disagree with manifest')
    return counts, len(rows), prep


def number(value):
    return f'{value:,}'.replace(',', '.')


def draw(output):
    counts, total, prep = classifier_counts()
    output = output.resolve()
    targets = [output / (STEM + suffix) for suffix in ['.png', '.svg', '_source.json']]
    if any(path.exists() for path in targets):
        raise ValueError('F01 output exists; use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(8.6, 10.4))
    ax.set(xlim=(0, 16), ylim=(1, 14.3))
    ax.axis('off')
    boxes = []

    def box(x, y, text, width, height=1.4, color='#edf4f8', size=10.4):
        patch = FancyBboxPatch((x-width/2, y-height/2), width, height,
                    boxstyle='round,pad=0.04', linewidth=.9,
                    facecolor=color, edgecolor='#809bad')
        ax.add_patch(patch)
        label = ax.text(x, y, text, fontsize=size, ha='center', va='center',
                        color='#203344', linespacing=1.4)
        boxes.append((patch, label))

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                    mutation_scale=11, linewidth=1.1, color='#496273'))

    def branch(top, bottom_y, xs, destination_y):
        ax.plot([top[0], top[0]], [top[1], bottom_y], color='#496273', linewidth=1.1)
        ax.plot([min(xs), max(xs)], [bottom_y, bottom_y], color='#496273', linewidth=1.1)
        for x in xs:
            arrow((x, bottom_y), (x, destination_y))

    left_x, right_x = 4.75, 12.95
    ys = [13.25, 11.05, 8.85, 6.65, 4.45, 2.25]
    box(left_x, ys[0], 'Ảnh RGB có nhãn\nChia theo người\nTrain / validation / test', 9.05)
    box(left_x, ys[1], 'MediaPipe IMAGE → landmark và ROI\n'
        f'{number(total)} mẫu hợp lệ\n'
        f'Train {number(counts["train"])} · Val {number(counts["validation"])} · Test {number(counts["test"])}',
        9.05, height=1.5)
    arrow((left_x, ys[0]-.78), (left_x, ys[1]+.83))
    xs = [1.55, 4.75, 7.95]
    branch((left_x, ys[1]-.8), 10.0, xs, ys[2]+.82)
    for x, text in zip(xs, ['Landmark 63 chiều\nRF',
                            'Landmark 63 chiều\nScaler fit trên train\nMLP',
                            'ROI RGB\nGAP / spatial\nMobileNetV3-Small']):
        box(x, ys[2], text, 2.85, height=1.5, size=9.4)
    for x in xs:
        ax.plot([x, x], [ys[2]-.8, 7.73], color='#496273', linewidth=1.1)
    ax.plot([min(xs), max(xs)], [7.73, 7.73], color='#496273', linewidth=1.1)
    arrow((left_x, 7.73), (left_x, ys[3]+.78))
    box(left_x, ys[3], f'Huấn luyện trên {number(counts["train"])} mẫu train\n'
        'Seed 42 / 43 / 44\nMạng: lưu checkpoint tốt nhất theo validation', 9.05)
    box(left_x, ys[4], 'Chọn CNN bằng macro-F1 val trung bình ba seed\n'
        'Khóa kiến trúc và checkpoint trước test\nGiữ model, scaler và cấu hình tương ứng', 9.05)
    box(left_x, ys[5], f'Đánh giá test sau khi khóa lựa chọn\n'
        f'{number(counts["test"])} mẫu hợp lệ / {number(prep["source_split_counts"]["test"])} ảnh nguồn\n'
        'Accuracy, macro-F1 và tỷ lệ đúng nguồn', 9.05, color='#edf6f1')
    for i in [3, 4]:
        arrow((left_x, ys[i]-.78), (left_x, ys[i+1]+.78))

    right = [
        'Nạp checkpoint được chỉ định\nModel, scaler và cấu hình',
        'Khung hình camera\nChuyển BGR → RGB',
        'MediaPipe VIDEO\nCấu hình theo checkpoint/profile',
        'Chuẩn bị đầu vào theo model\nLandmark / scaler MLP\nhoặc resize, chuẩn hóa ROI',
        'RF / MLP / CNN: dự đoán sáu lớp\nLọc confidence ≥ 0,7\nÍt nhất 5 phiếu trong 7 frame',
    ]
    for i, text in enumerate(right):
        box(right_x, ys[i], text, 5.45, size=10.0)
        if i:
            arrow((right_x, ys[i-1]-.78), (right_x, ys[i]+.78))
    branch((right_x, ys[4]-.77), 3.35, [11.45, 14.45], ys[5]+.78)
    box(11.45, ys[5], 'Số đếm\n0–5', 2.45, color='#edf6f1', size=10.3)
    box(14.45, ys[5], 'Kéo–búa–bao\nBúa / Kéo / Bao\n1/3/4: ngoài bộ', 2.45, color='#edf6f1', size=9.2)

    # The figure intentionally has no title, A/B headers or footer text.
    fig.subplots_adjust(left=.015, right=.985, top=.985, bottom=.015)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, label in boxes:
        text_box = label.get_window_extent(renderer)
        node_box = patch.get_window_extent(renderer)
        if not (text_box.x0 >= node_box.x0+1 and text_box.x1 <= node_box.x1-1
                and text_box.y0 >= node_box.y0+1 and text_box.y1 <= node_box.y1-1):
            raise ValueError(f'Text exceeds diagram node: {label.get_text()}')
    for suffix in ['.png', '.svg']:
        fig.savefig(output/(STEM+suffix), dpi=300, facecolor='white', bbox_inches='tight', pad_inches=.05)
    plt.close(fig)
    source_files = [Path(__file__), BASE/'derived_data/metadata/manifest.csv',
                    BASE/'derived_data/metadata/preparation_report.json',
                    BASE/'training_input_verification.json', ROOT/'handgesture/training.py',
                    ROOT/'scripts/run_repair_training.py', ROOT/'scripts/webcam_demo.py',
                    ROOT/'handgesture/live.py']
    record = dict(created_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        sources={str(p.relative_to(ROOT)):sha(p) for p in source_files},
        classifier_counts=counts, classifier_total=total,
        counts_scope='Accepted classifier inputs, not total source images',
        title_in_image=False, external_footnotes_in_image=False,
        diagram_scope='Implemented processing logic; not evidence of completed full training or new checkpoint deployment',
        outputs={STEM+suffix:sha(output/(STEM+suffix)) for suffix in ['.png','.svg']})
    (output/(STEM+'_source.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),files=[p.name for p in targets],counts=counts),ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    draw(parser.parse_args().output)
