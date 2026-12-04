#!/usr/bin/env python3
"""Sinh notebook nộp bài (Kaggle) và gói tài nguyên đi kèm.

Mã thuật toán được lấy nguyên từ repo; script chỉ chèn comment tiếng Việt và
kiểm tra AST để bảo đảm logic không thay đổi.

    python scripts/build_submission_notebook.py            # sinh notebook
    python scripts/build_submission_notebook.py --assets   # gom thêm gói tài nguyên
"""
from pathlib import Path
import argparse
import ast
import json
import shutil

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'final-deliverables/Source_code/notebook.ipynb'
ASSETS = ROOT / 'results_v2/submission_assets'
REVISION = ROOT / 'results_v2/revision_20261025'
FULL = REVISION / 'report_completion_20261028/retry_locked_bundle/binary_run/full_experiment'
ASSET_SLUG = 'gesture-nhom08-assets'

# Comment đặt ngay trên hàm/lớp. Khóa: tên hàm, hoặc Lớp.hàm.
COMMENTS = {
 'handgesture/preprocessing.py': ('Tiền xử lý: MediaPipe Hand Landmarker, chuẩn hóa 21 điểm mốc và cắt vùng bàn tay.', {
  'sha256': 'Mã băm SHA-256 của tệp, dùng để phát hiện dữ liệu/mô hình bị thay đổi.',
  'PreprocessingConfig': 'Cấu hình tiền xử lý, cố định giống nhau khi huấn luyện và khi nhận diện.',
  'PreprocessingConfig.__post_init__': 'Kiểm tra giá trị cấu hình hợp lệ.',
  'PreprocessingConfig.fingerprint': 'Dấu vân tay của cấu hình; mô hình chỉ chạy với đúng cấu hình đã huấn luyện.',
  'PreprocessingConfig.assert_matches': 'Dừng nếu cấu hình hiện tại khác cấu hình lúc huấn luyện.',
  'normalize_landmarks': 'Đặc trưng 63 chiều: đổi sang pixel, lấy cổ tay làm gốc, chia cho khoảng cách xa nhất.\nNhờ vậy đặc trưng không phụ thuộc vị trí và kích thước bàn tay trong ảnh.',
  'square_roi': 'Cắt vùng vuông quanh bàn tay (nới 1,4 lần); phần vượt ra ngoài ảnh được tô đen. Đầu vào của CNN.',
  'HandResult': 'Kết quả tiền xử lý một khung hình: ok, no_hand hoặc invalid.',
  'HandPreprocessor': 'Bọc MediaPipe Hand Landmarker (chế độ ảnh tĩnh hoặc video).',
  'HandPreprocessor.__init__': 'Kiểm tra mã băm của tệp mô hình và phiên bản MediaPipe rồi khởi tạo bộ phát hiện.',
  'HandPreprocessor._mediapipe_detect': 'Gọi MediaPipe, lấy 21 điểm mốc của bàn tay đầu tiên.',
  'HandPreprocessor.detect': 'Thêm viền đen quanh ảnh trước khi phát hiện, giúp bắt được bàn tay sát mép.',
  'HandPreprocessor.map_detector_landmarks': 'Đổi tọa độ trên ảnh đã thêm viền về tọa độ ảnh gốc.',
  'HandPreprocessor.transform': 'Từ điểm mốc tạo đặc trưng 63 chiều và ảnh vùng bàn tay.',
  'HandPreprocessor.process': 'Xử lý trọn một ảnh: phát hiện rồi biến đổi.',
  'HandPreprocessor.close': 'Giải phóng tài nguyên MediaPipe.',
 }),
 'handgesture/runtime.py': ('Tiện ích ghi tiến độ và kiểm tra môi trường chạy.', {
  'utc_now': 'Thời điểm hiện tại theo UTC.',
  'atomic_json': 'Ghi JSON an toàn (ghi tệp tạm rồi đổi tên).',
  'progress': 'In một dòng tiến độ khi hoàn thành mốc công việc.',
  'stage': 'Đánh dấu bắt đầu/kết thúc/lỗi của một giai đoạn.',
  'validate_workers': 'Trên Kaggle chỉ cho phép workers=0.',
  'require_cuda': 'Kiểm tra GPU thực sự tính toán được.',
  '_stop_group': 'Dừng cả nhóm tiến trình con.',
  'run_logged': 'Chạy lệnh con, ghi log và giới hạn thời gian.',
 }),
 'handgesture/data.py': ('Dựng bộ dữ liệu ảnh vùng tay + đặc trưng, có kiểm tra rò rỉ giữa các tập.\nSáu lớp: fist, one, peace, three, four, palm.', {
  'validate_subject_splits': 'Mỗi người (user_id) chỉ được nằm trong một tập: train, validation hoặc test.',
  'write_json': 'Ghi tệp JSON.',
  'safe_path': 'Chặn đường dẫn thoát ra ngoài thư mục dữ liệu.',
  '_extract_record': 'Xử lý một ảnh nguồn: chạy MediaPipe, lưu ảnh vùng tay và 63 đặc trưng.',
  '_initialize_worker': 'Khởi tạo bộ phát hiện cho tiến trình song song.',
  '_worker_record': 'Công việc của một tiến trình song song.',
  'prepare_dataset': 'Tiền xử lý toàn bộ tập nguồn; chạy lại được sau khi bị ngắt; loại ảnh trùng.',
  'load_dataset': 'Đọc bộ dữ liệu đã tiền xử lý và kiểm tra toàn vẹn (mã băm, nhãn, các tập).',
 }),
 'handgesture/subject_source.py': ('Chọn dữ liệu nguồn từ HaGRID và chia tập theo người.', {
  'read_annotations': 'Đọc nhãn HaGRID, chỉ giữ ảnh có đúng một bàn tay thuộc sáu lớp và có user_id.',
  'split_subjects': 'Chia 70/15/15 theo người, seed cố định 42, không thử nhiều seed để chọn kết quả đẹp.',
  'audit_cross_split_duplicates': 'Tìm ảnh gần giống nhau nằm ở hai tập khác nhau bằng dHash 64 bit.',
  'prepare_hagrid_source': 'Giải nén, kiểm tra mã băm, chia tập, loại ảnh nghi trùng và ghi báo cáo.',
 }),
 'handgesture/models.py': ('Bốn kiến trúc mạng (MLP, CNN GAP, CNN spatial, MobileNetV3-Small) và bộ dự đoán.', {
  'GestureMLP': 'MLP trên 63 đặc trưng điểm mốc: 63 -> 128 -> 64 -> 6.',
  'GestureCNN': 'CNN ba khối tích chập. spatial=False dùng gộp trung bình toàn cục; spatial=True giữ lưới 4x4.',
  'build_model': 'Tạo mô hình theo tên; MobileNet bắt buộc có trọng số ImageNet khi huấn luyện.',
  'image_tensor': 'Đổi ảnh thành tensor; chỉ tăng cường dữ liệu (xoay, sáng, tương phản) khi huấn luyện.\nKhông lật ảnh vì lật có thể đổi ý nghĩa cử chỉ.',
  'GesturePredictor': 'Nạp mô hình đã lưu (RF, MLP hoặc CNN) và trả về xác suất sáu lớp.',
  'GesturePredictor.__init__': 'Kiểm tra cấu hình và mã băm của checkpoint trước khi nạp.',
  'GesturePredictor.predict': 'Dự đoán từ đặc trưng điểm mốc hoặc ảnh vùng tay.',
  'GesturePredictor.prepare_input': 'Chuẩn bị đầu vào đúng loại mô hình.',
  'GesturePredictor.predict_input': 'Suy luận (MLP áp dụng bộ chuẩn hóa trước).',
  'GesturePredictor.prepare_model_input': 'Chuẩn bị đầu vào trước khi bấm giờ đo tốc độ.',
  'GesturePredictor.predict_model_input': 'Chỉ chạy mô hình, dùng khi đo tốc độ.',
 }),
 'handgesture/training.py': ('Huấn luyện chỉ trên train/validation; tập test chỉ dùng ở bước tổng kết.', {
  'ROIImages': 'Dataset đọc ảnh vùng tay.',
  'environment': 'Ghi lại phiên bản thư viện và phần cứng.',
  'prediction_frame': 'Bảng dự đoán gồm nhãn thật, nhãn đoán và xác suất.',
  'pass_epoch': 'Một lượt qua dữ liệu; có optimizer thì huấn luyện, không thì chỉ đánh giá.',
  'make_loader': 'DataLoader có seed cố định.',
  'train_run': 'Huấn luyện một mô hình với một seed; chọn epoch theo macro-F1 validation, dừng sớm.',
  'read_run': 'Đọc lại một lượt huấn luyện và kiểm tra mã băm, chỉ số.',
  'validate_predictions': 'Kiểm tra tính hợp lệ của bảng dự đoán.',
  'protocol_identity': 'Định danh giao thức để không so sánh các lượt khác dữ liệu.',
  'choose_cnn': 'Chọn CNN tốt nhất theo validation.',
  'require_cnn_candidates': 'Yêu cầu đủ ba kiến trúc CNN ứng viên.',
  'predict_dataset': 'Dự đoán cho cả một tập dữ liệu.',
  'finalize': 'Chốt mô hình rồi mới đánh giá trên tập test và xuất báo cáo.',
  'verify_outputs': 'Kiểm tra kết quả đã xuất khớp với dự đoán và dữ liệu.',
  'regenerate_outputs': 'Vẽ lại báo cáo từ kết quả đã đo, không huấn luyện lại.',
 }),
 'handgesture/revision.py': ('Các lựa chọn chỉ dựa trên validation (tỉ lệ viền, kiến trúc CNN).', {
  'select_padding': 'Chọn tỉ lệ viền cho MediaPipe theo độ phủ trên validation.',
  'choose_cnn_across_seeds': 'Chọn một kiến trúc CNN theo macro-F1 validation trung bình của ba seed.',
  'checkpoint_identity': 'Khóa mã băm của các checkpoint đã đăng ký.',
  'validate_final_matches_runs': 'Bảo đảm mô hình đánh giá cuối đúng là mô hình đã đăng ký.',
 }),
 'handgesture/source_evaluation.py': ('Đánh giá trên toàn bộ ảnh test nguồn: ảnh MediaPipe không bắt được tay tính là sai.', {
  'join_source_predictions': 'Ghép dự đoán với mọi ảnh test nguồn; ảnh bị loại nhận nhãn -1.',
  '_fraction': 'Phép chia an toàn khi mẫu số bằng 0.',
  '_metrics': 'Độ phủ, độ chính xác trên ảnh nhận được và tỉ lệ thành công trên toàn nguồn.',
  '_person_counts': 'Đếm kết quả theo từng người.',
  'summarize_source': 'Tổng hợp chỉ số cho từng mô hình.',
  'bootstrap_source': 'Khoảng tin cậy 95% bằng bootstrap, lấy mẫu lại theo người.',
 }),
 'handgesture/live.py': ('Vòng lặp webcam (chạy trên máy cá nhân): làm mượt quyết định, vẽ kết quả, đo thời gian.', {
  'format_display_label': 'Đổi nhãn theo chế độ hiển thị: số đếm hoặc kéo-búa-bao.',
  'overlay_font': 'Phông chữ Unicode để hiện tiếng Việt.',
  'DecisionFilter': 'Chỉ công nhận cử chỉ khi đủ tin cậy (0,7) và xuất hiện ít nhất 5/7 khung gần nhất.',
  'DecisionFilter.update': 'Cập nhật bằng xác suất của khung mới.',
  'render_frame': 'Vẽ điểm mốc, khung tay, nhãn, độ tin cậy và FPS.',
  'run_stream': 'Đọc camera, nhận diện từng khung và ghi lại thời gian từng bước.',
 }),
 'scripts/run_repair_training.py': ('Kịch bản huấn luyện đầy đủ: 3 seed x 5 mô hình, chọn CNN rồi mới đánh giá test.', {
  'main': 'Lượt nào đã có kết quả thì bỏ qua, nhờ vậy chạy tiếp được qua nhiều phiên.',
 }),
}


def annotate(source, header, comments):
    """Chèn comment phía trên hàm/lớp; AST phải giữ nguyên."""
    tree = ast.parse(source)
    inserts, found = [], set()

    def walk(body, prefix=''):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            name = prefix + node.name
            if name in comments:
                line = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
                inserts.append((line, node.col_offset, comments[name]))
                found.add(name)
            if isinstance(node, ast.ClassDef):
                walk(node.body, name + '.')

    walk(tree.body)
    if set(comments) - found:
        raise ValueError(f'Comment anchors not found: {set(comments) - found}')
    lines = source.splitlines()
    for line, indent, text in sorted(inserts, reverse=True):
        lines[line:line] = [' ' * indent + '# ' + part for part in text.split('\n')]
    result = ''.join(f'# {part}\n' for part in header.split('\n')) + '\n'.join(lines) + '\n'
    if ast.dump(ast.parse(result)) != ast.dump(tree):
        raise ValueError('Annotation changed program logic')
    return result


def module_cell(path):
    source = annotate((ROOT / path).read_text(), *COMMENTS[path])
    return new_code_cell(f'%%writefile {path}\n{source}')


def reporting_cell():
    """Chỉ giữ phần của kaggle_notebook_support mà mã huấn luyện thực sự dùng."""
    path = ROOT / 'scripts/kaggle_notebook_support.py'
    source = path.read_text()
    tree = ast.parse(source)
    defined, imports = {}, []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined[target.id] = node
    used = set()
    for module in ['handgesture/training.py', 'handgesture/models.py', 'scripts/run_repair_training.py']:
        for node in ast.walk(ast.parse((ROOT / module).read_text())):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == 'reporting' and node.attr in defined):
                used.add(node.attr)
    pending = list(used)
    while pending:
        for node in ast.walk(defined[pending.pop()]):
            if isinstance(node, ast.Name) and node.id in defined and node.id not in used:
                used.add(node.id)
                pending.append(node.id)
    keep = {id(defined[name]) for name in used}
    parts = ['# Các hàm báo cáo: chỉ số phân loại, ma trận nhầm lẫn, đồ thị và bảng so sánh.',
             'from IPython import get_ipython', 'import matplotlib',
             "if get_ipython() is None:\n    matplotlib.use('Agg')"]
    parts += [ast.get_source_segment(source, n) for n in imports
              if 'get_ipython' not in ast.get_source_segment(source, n)]
    parts += [ast.get_source_segment(source, n) for n in tree.body if id(n) in keep]
    return new_code_cell('%%writefile scripts/kaggle_notebook_support.py\n' + '\n\n'.join(parts) + '\n')


INSTALL = r'''# Cài thư viện (cần bật Internet trong Settings của Kaggle).
import os, sys, subprocess, importlib.metadata as md

# Mô hình được huấn luyện với MediaPipe 0.10.21, bản này không có cho Python 3.13 trở lên.
# Khi đó dùng MediaPipe 1.1.0 (giống bản chạy webcam của nhóm).
PINS = {'scikit-learn': '1.6.1',   # phải đúng bản để nạp được mô hình Random Forest
        'mediapipe': '0.10.21' if sys.version_info < (3, 13) else '1.1.0'}

def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

if os.path.isdir('/kaggle'):
    missing = [f'{k}=={v}' for k, v in PINS.items() if installed(k) != v]
    if missing:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
print(sys.version)
print({k: installed(k) for k in ['numpy', 'pandas', 'Pillow', 'scikit-learn', 'mediapipe', 'torch', 'torchvision']})'''

CONFIG = r'''# ===== CẤU HÌNH =====
RUN_FULL_TRAINING = False   # False: chỉ đánh giá mô hình đã huấn luyện (nhanh). True: huấn luyện lại (> 13 giờ).
DEMO_IMAGE = None           # Đường dẫn ảnh bàn tay muốn thử, ví dụ '/kaggle/input/anh-cua-toi/tay.jpg'

from pathlib import Path
import os, sys, json, shutil

INPUT_ROOT = Path(os.environ.get('HG_INPUT_ROOT', '/kaggle/input'))
WORK = Path(os.environ.get('HG_WORK_DIR', '/kaggle/working')).resolve()
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
(WORK / 'handgesture').mkdir(exist_ok=True)
(WORK / 'scripts').mkdir(exist_ok=True)
(WORK / 'handgesture/__init__.py').write_text('')
(WORK / 'scripts/__init__.py').write_text('')
sys.path.insert(0, str(WORK))

def find_input(marker, explicit_env):
    """Tìm thư mục dữ liệu chứa `marker` trong các Input đã gắn vào notebook."""
    if os.environ.get(explicit_env):
        return Path(os.environ[explicit_env]).resolve()
    for folder, dirs, files in os.walk(INPUT_ROOT):
        if marker in dirs or marker in files:
            return Path(folder)
        dirs[:] = [d for d in dirs if not d.startswith('train_val_')]
    raise FileNotFoundError(f'Chưa gắn dữ liệu chứa {marker}: bấm Add Input ở cột phải.')

ASSETS = find_input('full_experiment', 'HG_ASSETS_DIR')
HAGRID = find_input('train_val_fist', 'HG_HAGRID_DIR')
print('Tài nguyên:', ASSETS)
print('Ảnh HaGRID:', HAGRID)'''

RECONSTRUCT = r'''# Dựng lại đúng bộ ảnh vùng tay đã huấn luyện: cắt ảnh HaGRID theo roi_bbox trong manifest.
# Mỗi ảnh được kiểm tra SHA-256 cả trước và sau khi cắt.
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
from handgesture.data import load_dataset, GESTURES, LM_COLUMNS
from handgesture.preprocessing import sha256, PreprocessingConfig

# Đặt ngoài /kaggle/working để Output của notebook không phải chứa hàng nghìn ảnh.
DATA = Path(os.environ.get('HG_DATA_DIR', '/tmp/hg_derived_data'))
(DATA / 'metadata').mkdir(parents=True, exist_ok=True)
for name in ['manifest.csv', 'rejections.csv', 'preparation_report.json']:
    shutil.copy(ASSETS / 'metadata' / name, DATA / 'metadata' / name)
manifest = pd.read_csv(DATA / 'metadata/manifest.csv', float_precision='round_trip')

def read_rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))

def crop_one(row):
    target = DATA / row.image_path
    if target.is_file() and sha256(target) == row.image_sha256:
        return
    source = HAGRID / row.source_image_path
    if sha256(source) != row.source_image_sha256:
        raise ValueError(f'Ảnh nguồn khác phiên bản đã dùng: {row.source_image_path}')
    image = read_rgb(source)
    left, top, right, bottom = json.loads(row.roi_bbox)
    height, width = image.shape[:2]
    x0, y0, x1, y1 = max(0, left), max(0, top), min(width, right), min(height, bottom)
    roi = np.zeros((bottom - top, right - left, 3), dtype=np.uint8)
    roi[y0 - top:y1 - top, x0 - left:x1 - left] = image[y0:y1, x0:x1]
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(roi).save(target)

# Chế độ nhanh chỉ cần ảnh test; huấn luyện lại cần cả ba tập.
needed = manifest if RUN_FULL_TRAINING else manifest[manifest.split == 'test']
with ThreadPoolExecutor(8) as pool:
    list(pool.map(crop_one, needed.itertuples(index=False)))
bad = [r.image_path for r in needed.itertuples() if sha256(DATA / r.image_path) != r.image_sha256]
assert not bad, f'{len(bad)} ảnh cắt lại không khớp mã băm'
print(f'Đã dựng và kiểm tra {len(needed)} ảnh vùng tay.')'''

OVERVIEW = r'''# Thống kê dữ liệu và kiểm tra không có người nào nằm ở hai tập.
from IPython.display import display
import matplotlib.pyplot as plt

source = pd.read_csv(ASSETS / 'metadata/source_manifest.csv')
rejected = pd.read_csv(DATA / 'metadata/rejections.csv')
print('Ảnh nguồn:', len(source), '| ảnh MediaPipe dùng được:', len(manifest), '| bị loại:', len(rejected))
display(manifest.groupby(['gesture', 'split']).size().unstack()[['train', 'validation', 'test']].loc[GESTURES])
assert source.groupby('user_id').split.nunique().max() == 1
print('Số người theo tập:', source.groupby('split').user_id.nunique().to_dict())'''

MEDIAPIPE = r'''# Minh họa MediaPipe: 21 điểm mốc và vùng tay, đồng thời đối chiếu với đặc trưng đã lưu.
from dataclasses import replace
from handgesture.preprocessing import HandPreprocessor
from handgesture.live import CONNECTIONS

report = json.loads((DATA / 'metadata/preparation_report.json').read_text())
config = PreprocessingConfig(**report['preprocessing'])   # cấu hình lúc huấn luyện
# Chỉ thay số phiên bản bộ phát hiện theo bản đang cài; hình học, ngưỡng và tệp .task giữ nguyên.
runtime_config = replace(config, detector_runtime_version=md.version('mediapipe'))
print('MediaPipe khi huấn luyện:', config.detector_runtime_version, '| đang chạy:', runtime_config.detector_runtime_version)
detector_path = ASSETS / 'weights/hand_landmarker.task'

def show_hand(image, hand, title):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    axes[0].imshow(image)
    if hand.landmarks is not None:
        xy = hand.landmarks[:, :2] * [image.shape[1], image.shape[0]]
        for a, b in CONNECTIONS:
            axes[0].plot(*zip(xy[a], xy[b]), color='lime', linewidth=1)
        axes[0].scatter(*xy.T, s=8, color='orange')
    if hand.roi is not None:
        axes[1].imshow(hand.roi)
    axes[0].set_title(title); axes[1].set_title('Vùng tay (đầu vào CNN)')
    for ax in axes:
        ax.axis('off')
    plt.show()

test_rows = manifest[manifest.split == 'test'].sort_values('sample_id')
with HandPreprocessor(runtime_config, detector_path) as processor:
    for gesture in GESTURES:
        row = test_rows[test_rows.gesture == gesture].iloc[0]
        image = read_rgb(HAGRID / row.source_image_path)
        hand = processor.process(image)
        difference = np.abs(hand.features - row[LM_COLUMNS].to_numpy(dtype=np.float32)).max() if hand.status == 'ok' else None
        show_hand(image, hand, gesture)
        print(f'{gesture}: trạng thái={hand.status}, sai lệch lớn nhất so với đặc trưng đã lưu={difference}')'''

EVALUATE = r'''# Chạy lại 9 mô hình đã huấn luyện (3 seed x RF, MLP, CNN) trên tập test và đối chiếu số đã báo cáo.
from handgesture.models import GesturePredictor
from handgesture.training import predict_dataset, prediction_frame
from scripts import kaggle_notebook_support as reporting

test = manifest[manifest.split == 'test'].sort_values('sample_id').reset_index(drop=True)
rows, predictions = [], {}
for seed in [42, 43, 44]:
    for model in ['rf', 'mlp', 'cnn']:
        folder = ASSETS / f'full_experiment/seed_{seed}/final/{model}'
        saved = json.loads((folder / 'metrics.json').read_text())
        predictor = GesturePredictor(folder)
        ids = saved['protocol']['test_sample_ids']
        frame = test.set_index('sample_id').loc[ids].reset_index()
        probabilities = predict_dataset(predictor, frame, DATA)
        measured = reporting.classification_metrics(frame.class_id, probabilities)
        predictions[seed, model] = prediction_frame(frame, probabilities)
        rows.append({'seed': seed, 'model': model, 'architecture': predictor.architecture,
                     'accuracy': measured['accuracy'], 'macro_f1': measured['macro_f1'],
                     'macro_f1_bao_cao': saved['macro_f1'],
                     'chenh_lech': abs(measured['macro_f1'] - saved['macro_f1'])})
        print(rows[-1], flush=True)
results = pd.DataFrame(rows)
display(results)
print('Chênh lệch macro-F1 lớn nhất so với kết quả đã báo cáo:', results.chenh_lech.max())
print('Trung bình và độ lệch chuẩn qua 3 seed:')
display(results.groupby('model')[['accuracy', 'macro_f1']].agg(['mean', 'std']))'''

CONFUSION = r'''# Ma trận nhầm lẫn (chuẩn hóa theo hàng) và chỉ số theo lớp, seed 42.
from sklearn.metrics import confusion_matrix, classification_report

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, model in zip(axes, ['rf', 'mlp', 'cnn']):
    p = predictions[42, model]
    matrix = confusion_matrix(p.y_true, p.y_pred, labels=range(6), normalize='true')
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if matrix[i, j] > .5 else 'black')
    ax.set_xticks(range(6), GESTURES, rotation=45); ax.set_yticks(range(6), GESTURES)
    ax.set_title(model.upper()); ax.set_xlabel('Dự đoán'); ax.set_ylabel('Thực tế')
plt.tight_layout(); plt.show()
for model in ['rf', 'mlp', 'cnn']:
    p = predictions[42, model]
    print(model.upper())
    print(classification_report(p.y_true, p.y_pred, target_names=GESTURES, digits=4))'''

CANDIDATES = r'''# Chọn kiến trúc CNN chỉ bằng validation, và đường cong huấn luyện (seed 42).
selection = json.loads((ASSETS / 'full_experiment/cross_seed_selection.json').read_text())
display(pd.DataFrame(selection['candidates']))
print('Kiến trúc được chọn:', selection['selected_architecture'])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name in ['mlp', 'gap', 'spatial', 'mobilenet_v3_small']:
    group = 'runs' if name == 'mlp' else 'candidates'
    history = pd.read_csv(ASSETS / f'full_experiment/seed_42/{group}/{name}/history.csv')
    axes[0].plot(history.epoch, history.validation_loss, label=name)
    axes[1].plot(history.epoch, history.validation_macro_f1, label=name)
axes[0].set_title('Validation loss'); axes[1].set_title('Validation macro-F1')
for ax in axes:
    ax.set_xlabel('Epoch'); ax.legend()
plt.show()'''

SOURCE_LEVEL = r'''# Đánh giá trên toàn bộ ảnh test nguồn (ảnh không bắt được tay tính là sai), seed 42.
from handgesture.source_evaluation import join_source_predictions, summarize_source, bootstrap_source

source_test = source[source.split == 'test'].copy()
joined = join_source_predictions(source_test, test.sample_id,
                                 {m: predictions[42, m] for m in ['rf', 'mlp', 'cnn']})
display(pd.DataFrame(summarize_source(joined)).T[
    ['source_samples', 'accepted_samples', 'coverage', 'accuracy_conditional', 'success_source']])
intervals = bootstrap_source(joined)   # 2000 lần lấy mẫu lại theo người
for pair, values in intervals['differences'].items():
    print(pair, 'KTC 95% của chênh lệch success_source:', values['success_source'])'''

DEMO = r'''# Thử nhận diện một ảnh bất kỳ bằng ba mô hình (seed 42). Đặt DEMO_IMAGE ở ô cấu hình.
demo_path = Path(DEMO_IMAGE) if DEMO_IMAGE else HAGRID / test.source_image_path.iloc[len(test) // 2]
image = read_rgb(demo_path)
with HandPreprocessor(runtime_config, detector_path) as processor:
    hand = processor.process(image)
show_hand(image, hand, demo_path.name)
if hand.status != 'ok':
    print('MediaPipe không tìm thấy bàn tay hợp lệ:', hand.reason or hand.status)
else:
    for model in ['rf', 'mlp', 'cnn']:
        predictor = GesturePredictor(ASSETS / f'full_experiment/seed_42/final/{model}', config)
        p = predictor.predict(hand.features, hand.roi)
        print(f'{model.upper()}: {GESTURES[int(p.argmax())]} (độ tin cậy {p.max():.3f})')'''

TRAIN = r'''# Huấn luyện lại từ đầu. Cần bật GPU. Nếu hết phiên: lưu phiên bản notebook, gắn Output đó làm Input
# rồi chạy lại; các lượt đã xong được bỏ qua.
if RUN_FULL_TRAINING:
    TRAIN_ROOT = WORK / 'retrain'
    for previous in INPUT_ROOT.rglob('retrain'):
        if previous.is_dir():
            shutil.copytree(previous, TRAIN_ROOT, dirs_exist_ok=True)
            break
    # Xóa lượt dở dang (chưa có run.json) để được huấn luyện lại.
    for folder in [*TRAIN_ROOT.glob('seed_*/runs/*'), *TRAIN_ROOT.glob('seed_*/candidates/*')]:
        if not (folder / 'run.json').is_file():
            shutil.rmtree(folder)
    command = [sys.executable, '-u', 'scripts/run_repair_training.py',
               '--data-root', str(DATA),
               '--source-manifest', str(ASSETS / 'metadata/source_manifest.csv'),
               '--results-root', str(TRAIN_ROOT),
               '--weights', str(ASSETS / 'weights/mobilenet_v3_small-047dcff4.pth'),
               '--device', 'cuda', '--workers', '0', '--evaluate-test']
    import subprocess
    subprocess.check_call(command, env={**os.environ, 'PYTHONPATH': str(WORK)})
else:
    print('Bỏ qua huấn luyện (RUN_FULL_TRAINING = False).')'''


def build():
    md = new_markdown_cell
    code = new_code_cell
    cells = [
        md('''# Xây dựng hệ thống nhận diện cử chỉ tay đơn giản bằng MediaPipe và CNN

**Môn:** Thị giác máy tính và ứng dụng. **Lớp học phần:** 420301436401. **Nhóm 08.**

## Cách chạy
1. Gắn hai bộ dữ liệu ở **Add Input**: `innominate817/hagrid-sample-120k-384p` và `''' + ASSET_SLUG + '''`.
2. Trong **Settings**, bật **Internet** (GPU chỉ bắt buộc khi huấn luyện lại).
3. Chọn **Run All**.

Mặc định notebook **không huấn luyện lại**: nó nạp các mô hình đã huấn luyện, chạy lại trên tập kiểm tra và đối chiếu với số trong báo cáo.

## Cấu trúc
1. Cài đặt và cấu hình
2. Mã nguồn của hệ thống
3. Dữ liệu
4. MediaPipe
5. Đánh giá mô hình
6. Demo trên một ảnh
7. Huấn luyện lại (tùy chọn)
8. Phụ lục: webcam'''),
        md('## 1. Cài đặt và cấu hình'), code(INSTALL), code(CONFIG),
        md('''## 2. Mã nguồn của hệ thống
Mỗi ô dưới đây ghi một module ra đĩa (`%%writefile`) để các phần sau `import`. Mã giống mã đã dùng để tạo kết quả trong báo cáo.'''),
        md('### 2.1. Tiền xử lý (MediaPipe)'), module_cell('handgesture/preprocessing.py'),
        md('### 2.2. Tiện ích chạy và dữ liệu'), module_cell('handgesture/runtime.py'),
        module_cell('handgesture/data.py'),
        md('### 2.3. Chọn dữ liệu nguồn và chia tập theo người'), module_cell('handgesture/subject_source.py'),
        md('### 2.4. Mô hình'), module_cell('handgesture/models.py'),
        md('### 2.5. Hàm báo cáo kết quả'), reporting_cell(),
        md('### 2.6. Huấn luyện và đánh giá'), module_cell('handgesture/training.py'),
        module_cell('handgesture/revision.py'), module_cell('handgesture/source_evaluation.py'),
        module_cell('scripts/run_repair_training.py'),
        md('### 2.7. Làm mượt quyết định và hiển thị webcam'), module_cell('handgesture/live.py'),
        md('''## 3. Dữ liệu
Nguồn là bản mẫu HaGRID 120k (384p). Nhóm đã lọc sáu lớp, chia tập theo người và chạy MediaPipe để lấy đặc trưng và tọa độ vùng tay (hàm `prepare_hagrid_source` và `prepare_dataset` ở trên). Notebook dùng lại tọa độ đã lưu nên không phải chạy lại bước này trên toàn bộ ảnh.'''),
        code(RECONSTRUCT), code(OVERVIEW),
        md('''## 4. MediaPipe: điểm mốc và vùng tay
Mỗi ảnh được đối chiếu với đặc trưng đã lưu lúc huấn luyện (MediaPipe 0.10.21). Nếu Kaggle chạy phiên bản MediaPipe khác, có thể có sai lệch; cột sai lệch cho biết mức độ. Phần đánh giá ở mục 5 dùng đặc trưng đã lưu nên không phụ thuộc phiên bản này.'''),
        code(MEDIAPIPE),
        md('## 5. Đánh giá mô hình'),
        md('### 5.1. Chạy lại trên tập kiểm tra'), code(EVALUATE),
        md('### 5.2. Ma trận nhầm lẫn và chỉ số theo lớp'), code(CONFUSION),
        md('### 5.3. Chọn kiến trúc CNN'), code(CANDIDATES),
        md('### 5.4. Đánh giá trên toàn bộ ảnh nguồn'), code(SOURCE_LEVEL),
        md('## 6. Demo trên một ảnh'), code(DEMO),
        md('''## 7. Huấn luyện lại (tùy chọn)
Gồm 15 lượt (3 seed x RF, MLP, ba CNN), tổng thời gian đã ghi nhận hơn 13 giờ nên phải chạy qua nhiều phiên. Kết quả huấn luyện lại có thể lệch nhẹ so với báo cáo do phần cứng.'''),
        code(TRAIN),
        md('''## 8. Phụ lục: nhận diện thời gian thực bằng webcam
Máy chủ Kaggle không truy cập được webcam nên phần này chạy trên máy cá nhân, dùng `DecisionFilter` và `run_stream` ở mục 2.7:

```bash
python scripts/webcam_demo.py --model mlp
```

Phím `m` đổi giữa chế độ số đếm và kéo-búa-bao; `q` hoặc `Esc` để thoát.'''),
    ]
    notebook = new_notebook(cells=cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
        'language_info': {'name': 'python'}})
    for index, cell in enumerate(notebook.cells):
        cell['id'] = f'cell-{index:02d}'
        if cell.cell_type == 'code' and not cell.source.startswith('%%'):
            compile(cell.source, f'cell-{index}', 'exec')
    nbformat.validate(notebook)
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, NOTEBOOK)
    print('Wrote', NOTEBOOK.relative_to(ROOT), len(cells), 'cells')


def build_assets():
    """Gom mô hình, dự đoán và metadata; không chứa ảnh."""
    if ASSETS.exists():
        shutil.rmtree(ASSETS)
    (ASSETS / 'metadata').mkdir(parents=True)
    (ASSETS / 'weights').mkdir()
    for name in ['manifest.csv', 'rejections.csv', 'preparation_report.json']:
        shutil.copy(REVISION / 'derived_data/metadata' / name, ASSETS / 'metadata' / name)
    shutil.copy(REVISION / 'source_data/metadata/manifest.csv', ASSETS / 'metadata/source_manifest.csv')
    shutil.copytree(FULL, ASSETS / 'full_experiment',
                    ignore=shutil.ignore_patterns('*.png', 'comparison', 'report.md'))
    # Notebook chỉ nạp mô hình trong final/; ở runs/ và candidates/ chỉ cần lịch sử huấn luyện.
    for pattern in ['seed_*/runs/*/model.*', 'seed_*/candidates/*/model.*']:
        for path in (ASSETS / 'full_experiment').glob(pattern):
            path.unlink()
    shutil.copy(ROOT / 'assets/mediapipe/hand_landmarker.task', ASSETS / 'weights')
    shutil.copy(ROOT / 'assets/pretrained/mobilenet_v3_small-047dcff4.pth', ASSETS / 'weights')
    shutil.copy(REVISION / 'sources/hagrid_license_en_us.pdf', ASSETS / 'LICENSE_HaGRID.pdf')
    (ASSETS / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'Gesture Nhom08 Assets', 'id': f'thanhmay2406/{ASSET_SLUG}',
        'licenses': [{'name': 'other'}]}, indent=2) + '\n')
    size = sum(p.stat().st_size for p in ASSETS.rglob('*') if p.is_file())
    print(f'Assets: {ASSETS.relative_to(ROOT)} ({size / 1e6:.0f} MB)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', action='store_true')
    args = parser.parse_args()
    build()
    if args.assets:
        build_assets()
