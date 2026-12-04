#!/usr/bin/env python3
"""Compose report camera panels without added titles, labels or footnotes.

Original screenshots and historical collages remain read-only. Camera overlays
are preserved pixel for pixel; captions belong in the report Markdown.
"""
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/final/figures_camera_clean_20261029'
CROP = (25, 101, 665, 581)
GROUPS = {
    'F06_so_dem': [('0', '09-26-56'), ('1', '09-23-39'),
                   ('2', '09-24-15'), ('3', '09-24-37'),
                   ('4', '09-25-05'), ('5', '09-26-16')],
    'F07_keo_bua_bao': [('Kéo', '09-28-19'), ('Búa', '09-27-18'),
                       ('Bao', '09-27-57'), ('Ngoài bộ cử chỉ', '09-28-34')],
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(exist_ok=True)
    records = []
    for stem, items in GROUPS.items():
        # Two columns; only a white gutter separates the unscaled source crops.
        canvas = Image.new('RGB', (1304, (len(items) // 2) * 504 - 24), 'white')
        panels = []
        for index, (label, timestamp) in enumerate(items):
            source = ROOT / 'reports/final/webcam' / f'Screenshot From 2026-10-20 {timestamp}.png'
            before = sha256(source)
            with Image.open(source) as image:
                if image.size != (690, 626):
                    raise ValueError(f'Unexpected source dimensions: {source}')
                panel = image.convert('RGB').crop(CROP)
            x, y = (index % 2) * 664, (index // 2) * 504
            canvas.paste(panel, (x, y))
            assert sha256(source) == before
            panels.append({'label': label, 'source': str(source.relative_to(ROOT)),
                           'sha256': before, 'crop_box': list(CROP),
                           'destination_box': [x, y, x + 640, y + 480]})
        target = OUTPUT / f'{stem}.png'
        canvas.save(target, dpi=(300, 300))
        # Verify the encoded PNG preserves each camera crop exactly.
        with Image.open(target) as exported:
            for panel in panels:
                with Image.open(ROOT / panel['source']) as source:
                    expected = source.convert('RGB').crop(CROP)
                assert exported.crop(panel['destination_box']).tobytes() == expected.tobytes()
        records.append({'file': target.name, 'sha256': sha256(target),
                        'pixels': list(canvas.size), 'panels': panels})
    (OUTPUT / 'sources.json').write_text(json.dumps({
        'generator': str(Path(__file__).relative_to(ROOT)),
        'scope': 'Historical UI illustration only; checkpoint/runtime not fully identified. '
                 'No accuracy or current webcam FPS claim.',
        'added_titles_labels_notes': False,
        'source_camera_pixels_preserved': True,
        'figures': records,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Exported and pixel-verified {len(records)} figures: {OUTPUT}')


if __name__ == '__main__':
    main()
