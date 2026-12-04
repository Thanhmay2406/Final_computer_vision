#!/usr/bin/env python3
"""Remove explicitly listed heading text from existing report SVGs.

Keep original files, geometry, raster samples, labels and numbers unchanged.
Render edited vectors with librsvg; no training or numerical recalculation.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/final'
OUTPUT = REPORT / 'figures_without_titles_20261029'
TITLES = {
    'F03a_phan_bo_anh': ['A. Phân bố sáu lớp', 'B. Phân chia theo người',
                         '32.547 ảnh nguồn · 29.778 ảnh hợp lệ'],
    'F03b_coverage_nguoi': ['C. Coverage theo lớp và tập (%)', 'D. Người trong mỗi tập'],
    'F04a_anh_theo_nguoi': ['Số ảnh theo người trong dữ liệu nguồn'],
    'F04b_ty_le_khung': ['Tỷ lệ khung ảnh nguồn'],
    'F04c_coverage_dien_tich': ['Coverage theo tỷ lệ diện tích bàn tay'],
    'F05a_nguon_roi': ['fist → 0 · Búa', 'one → 1 · Ngoài bộ RPS',
                       'peace → 2 · Kéo', 'ROI cùng mẫu', 'Ảnh train và vùng bàn tay · 0–2'],
    'F05b_nguon_roi': ['three → 3 · Ngoài bộ RPS', 'four → 4 · Ngoài bộ RPS',
                       'palm → 5 · Bao', 'ROI cùng mẫu', 'Ảnh train và vùng bàn tay · 3–5'],
    'F09_chat_luong_mo_hinh': ['Accuracy — ảnh hợp lệ', 'Macro-F1 — ảnh hợp lệ',
                              'Tỷ lệ đúng — toàn nguồn', 'Seed 42 — CI 95% theo người'],
    'F10_dien_bien_huan_luyen': ['MLP — loss', 'MLP — macro-F1',
                                'MobileNetV3-Small — loss', 'MobileNetV3-Small — macro-F1'],
    'F11a_so_dem': ['RF', 'MLP', 'CNN'],
    'F11b_chuan_hoa': ['RF (%)', 'MLP (%)', 'CNN (%)'],
    'F12_chi_phi_xu_ly': ['Inference-only — thang log', 'RGB pipeline — toàn bộ mẫu',
                         'RGB pipeline — mẫu thành công'],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def texts(root):
    return [''.join(node.itertext()) for node in root.iter()
            if node.tag == '{http://www.w3.org/2000/svg}text']


def main():
    if OUTPUT.exists():
        raise ValueError('Use a new output directory; existing exports are preserved')
    OUTPUT.mkdir()
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    records = []
    for stem, titles in TITLES.items():
        folder = 'figures_results_20261028' if stem.startswith(('F09', 'F10', 'F11', 'F12')) else 'figures_revision_20261025'
        source = REPORT / folder / (stem + '.svg')
        before_hash = digest(source)
        tree = ET.parse(source)
        root = tree.getroot()
        original_texts = texts(root)
        if not set(titles).issubset(original_texts):
            raise ValueError(f'Titles differ from expected source: {source}')
        removed = []
        for parent in list(root.iter()):
            for node in list(parent):
                if node.tag == '{http://www.w3.org/2000/svg}text' and ''.join(node.itertext()) in titles:
                    removed.append(''.join(node.itertext()))
                    parent.remove(node)
        assert texts(root) == [value for value in original_texts if value not in titles]
        target = OUTPUT / source.name
        tree.write(target, encoding='utf-8', xml_declaration=True)
        # The parsed tree may lose XML formatting, but every non-title element
        # and its attributes must remain identical to the source tree.
        expected = ET.tostring(root)
        assert ET.tostring(ET.parse(target).getroot()) == expected
        png = target.with_suffix('.png')
        subprocess.run(['rsvg-convert', '--dpi-x', '300', '--dpi-y', '300',
                        '--background-color', 'white', '--output', str(png), str(target)], check=True)
        assert digest(source) == before_hash
        records.append(dict(source=str(source.relative_to(ROOT)), source_sha256=before_hash,
                            removed_titles=removed, retained_text=texts(root),
                            svg=target.name, svg_sha256=digest(target),
                            png=png.name, png_sha256=digest(png)))
    (OUTPUT / 'sources.json').write_text(json.dumps(dict(
        generator=str(Path(__file__).relative_to(ROOT)), dpi=300,
        method='Remove only exact heading text nodes; preserve all other SVG elements. Render with librsvg.',
        figures=records), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Exported {len(records)} title-free PNG/SVG pairs; all other SVG content preserved.')


if __name__ == '__main__':
    main()
