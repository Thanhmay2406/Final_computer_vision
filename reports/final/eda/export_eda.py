"""Export source dataset EDA figures from data/; run from project root."""
from pathlib import Path
import base64
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/final/img'
TABLES = ROOT / 'reports/final/eda'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['fist', 'one', 'peace', 'three', 'four', 'palm']
SPLITS = ['train', 'validation', 'test']
COLORS = ['#3878ad', '#e39536', '#4b9b75']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
records = []

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(fig, name, title, source, scope):
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    records.append(dict(file=name, title=title, source=source, scope=scope,
                        sha256=digest(path)))

notebook_path = ROOT / 'notebooks/EDA.ipynb'
notebook = json.loads(notebook_path.read_text())
labels = {
    (7, 3): ('01_class_balance', 'Phân bố 6 lớp nguồn'),
    (9, 1): ('02_initial_no_hand', 'Log phát hiện tay ban đầu'),
    (13, 1): ('03_source_gallery', 'Gallery ảnh nguồn theo lớp'),
    (15, 2): ('04_image_sizes', 'Kích thước ảnh nguồn trong mẫu'),
    (15, 3): ('05_image_quality', 'Chất lượng ảnh nguồn trong mẫu'),
    (17, 3): ('06_source_coordinates', 'Phân bố tọa độ landmark nguồn'),
    (17, 5): ('07_fingertip_distances', 'Khoảng cách đầu ngón đến cổ tay'),
    (19, 1): ('08_representative_skeletons', 'Khung xương đại diện từng lớp'),
    (19, 2): ('09_landmark_variability', 'Biến thiên landmark theo khớp và lớp'),
    (21, 1): ('10_source_pca', 'PCA landmark nguồn'),
    (23, 2): ('11_class_distances', 'Khoảng cách hình học giữa các lớp'),
}
embedded = {(i, j) for i, c in enumerate(notebook['cells'], 1)
            for j, o in enumerate(c.get('outputs', []), 1)
            if 'image/png' in o.get('data', {})}
assert embedded == set(labels), 'Saved EDA output list changed; review labels.'
for (i, j), (slug, title) in labels.items():
    value = notebook['cells'][i-1]['outputs'][j-1]['data']['image/png']
    raw = base64.b64decode(''.join(value) if isinstance(value, list) else value, validate=True)
    path = OUT / f'eda_{slug}.png'
    path.write_bytes(raw)
    records.append(dict(file=path.name, title=title,
                        source=f'notebooks/EDA.ipynb, cell {i}, output {j}',
                        scope='Saved source EDA; image quality uses 200 images/class; landmarks supplied in data/metadata/manifest.csv.',
                        sha256=digest(path)))

src_path = ROOT / 'data/metadata/manifest.csv'
report_path = ROOT / 'data/metadata/preparation_report.json'
no_hand_path = ROOT / 'data/metadata/no_hand_log.csv'
source = pd.read_csv(src_path)
report = json.loads(report_path.read_text())
assert len(source) == report['counts']['accepted_samples'] == 38687
assert source.sample_id.is_unique
assert set(source.gesture) == set(CLASSES)
assert set(source.split) == set(SPLITS)
assert source.groupby('split').size().to_dict() == report['split_counts']
assert digest(src_path) == report['artifact_sha256']['manifest.csv']
assert digest(no_hand_path) == report['artifact_sha256']['no_hand_log.csv']
initial_no_hand = pd.read_csv(no_hand_path)
initial_no_hand = initial_no_hand[initial_no_hand.label.isin(['train_val_'+c for c in CLASSES])]
assert len(initial_no_hand) == report['counts']['selected_no_hand_rows']

counts = pd.crosstab(source.gesture, source.split).reindex(index=CLASSES, columns=SPLITS, fill_value=0)
counts.to_csv(TABLES / 'source_class_split_counts.csv')
fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
bottom = np.zeros(len(CLASSES))
for split, color in zip(SPLITS, COLORS):
    ax.bar(CLASSES, counts[split], bottom=bottom,
           label=f'{split} (n={counts[split].sum():,})', color=color)
    bottom += counts[split].to_numpy()
for x, value in enumerate(bottom):
    ax.text(x, value+80, f'{int(value):,}', ha='center', fontsize=10)
ax.set(title=f'Phân bố {len(source):,} ảnh nguồn theo 6 lớp và split',
       xlabel='Cử chỉ', ylabel='Số ảnh', ylim=(0, bottom.max()*1.2))
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncols=3)
fig.suptitle('Bộ dữ liệu data/ — train / validation / test')
save(fig, 'eda_12_split_distribution.png', 'Phân bố 6 lớp theo split của data/',
     'data/metadata/manifest.csv',
     'All 38,687 source records; fixed source split, no resplitting.')

metadata = dict(seed=42, dataset_root='data/', source_sha256=digest(src_path),
                source_preparation_report_sha256=digest(report_path),
                no_hand_log_sha256=digest(no_hand_path),
                eda_notebook_sha256=digest(notebook_path), source_count=len(source),
                initial_no_hand_count=len(initial_no_hand),
                source_split_counts=report['split_counts'], figures=records)
(TABLES / 'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
lines = ['# Ảnh EDA của bộ dữ liệu nguồn data/', '',
         'Bộ ảnh này mô tả dữ liệu trong `data/`: 11 ảnh trích nguyên bản từ `notebooks/EDA.ipynb` và một biểu đồ phân bố lớp theo split được tạo từ `data/metadata/manifest.csv`.', '',
         '## Phạm vi và cách đọc', '',
         '- Bộ dữ liệu nguồn gồm 38.687 ảnh thuộc 6 lớp: fist, one, peace, three, four, palm.',
         '- Split cố định: train 27.080 ảnh, validation 5.803 ảnh, test 5.804 ảnh. EDA không chia lại tập.',
         '- `data/dataset-metadata.json` ghi tên Kaggle `thanhmay2406/hand-gesture`. Cột `source_filepath` trong manifest truy về `innominate817/hagrid-sample-120k-384p` (HaGRID Sample 120k 384p).',
         '- Log no-hand ban đầu gồm 3.747 bản ghi thuộc 6 lớp, nằm ngoài 38.687 mẫu trong manifest. Tỷ lệ trong ảnh 02 dùng mẫu số là số bản ghi thành công cộng số bản ghi no-hand của từng lớp.',
         '- Thống kê lớp và landmark dùng toàn bộ mẫu nguồn hợp lệ. Kích thước và chất lượng ảnh dùng tối đa 200 ảnh/lớp; gallery lấy 5 ảnh/lớp từ mẫu đã đọc.',
         '- PCA nguồn fit trên toàn bộ vector hợp lệ, scatter tối đa 1.000 điểm/lớp, seed 42. Đây là phân tích mô tả, không dùng làm biến đổi huấn luyện hoặc bằng chứng chất lượng mô hình.',
         '- Landmark trong manifest nguồn chưa được xác minh công thức chuẩn hóa từ mã tạo dữ liệu ban đầu; diễn giải các biểu đồ theo đặc trưng được cung cấp.',
         '- Chưa có metadata người/phiên chụp để xác nhận độc lập theo danh tính giữa các split.',
         '- Script không chạy lại detector, không huấn luyện, không sửa notebook hoặc dữ liệu.', '',
         '## Danh mục', '', '| Ảnh | Nội dung | Nguồn |', '|---|---|---|']
for record in records:
    lines.append(f"| [{record['file']}](../img/{record['file']}) | {record['title']} | {record['source']} |")
lines += ['', '## Tái tạo', '', 'Chạy tại thư mục gốc bằng môi trường có pandas, NumPy, Matplotlib và Pillow:', '',
          '```bash', 'python reports/final/eda/export_eda.py', '```', '',
          'CSV và `provenance.json` trong thư mục này lưu số liệu nền và SHA-256 để đối chiếu.', '',
          '## Bản lưu', '',
          'Backup đã được dọn ngày 27/10/2026. Hình ghép nguồn–ROI còn dùng được giữ tại `../img/eda_16_paired_source_roi.png`; danh mục `../references/figure_sources.json` đã cập nhật đường dẫn, giữ nguyên byte hình. DOCX hiện tại nằm trong thư mục `reports/final/`. EDA của phiên chính nằm tại `reports/revision_20261025/eda/`; các hình ở đây là tài nguyên lịch sử của báo cáo hiện tại. Tái tạo từ snapshot notebook và metadata không cần ảnh baseline đã xóa.']
(TABLES / 'README.md').write_text('\n'.join(lines)+'\n')
for record in records:
    with Image.open(OUT / record['file']) as image:
        image.verify()
print(f'Exported and verified {len(records)} source EDA PNG files.')
print(f'Source: {len(source):,} records; initial no-hand log: {len(initial_no_hand):,} records.')
