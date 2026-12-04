#!/usr/bin/env python3
"""Capture a consented local video and label intervals with keyboard shortcuts.

This utility never starts automatically. Capture requires both --consent and an
interactive exact-YES confirmation before a camera is opened.
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handgesture.video_annotation import (
    GESTURE_LABELS, build_annotation, segment_from_frames,
    normalize_subject_id, validate_explicit_consent,
)

KEY_LABELS = {ord(str(i)): str(i) for i in range(6)}
KEY_LABELS.update({ord('n'): 'no_hand', ord('t'): 'transition', ord('o'): 'other'})


def capture(args):
    confirmation = input('Confirm you have permission and informed consent for everyone recorded. Type YES: ')
    validate_explicit_consent(args.consent, confirmation)
    subject_id = normalize_subject_id(args.subject_id)
    session_id = args.session_id or f'session-{uuid.uuid4().hex[:12]}'
    if not session_id or '/' in session_id or '\\' in session_id:
        raise ValueError('session_id must be a nonempty opaque identifier')
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f'Output directory already exists; choose a new path: {output}')

    import cv2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Could not open camera {args.camera}')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = args.fallback_fps
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError('Camera reported an invalid frame size')

    output.mkdir(parents=True)
    video_path = output / 'capture.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('Could not initialize MP4 writer')

    print('Keys 0–5: gesture class; n: no hand; t: transition; o: other; q: stop.')
    print('Each key labels frames until the next label key. Capture remains local.')
    frame_count = 0
    active_label = None
    active_start = None
    segments = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frame_count += 1
            cv2.putText(frame, 'Unlabeled' if active_label is None else f'Label: {active_label}',
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 220, 30), 2)
            cv2.imshow('Consented annotation capture', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in KEY_LABELS:
                if active_label is not None and active_start is not None and frame_count - 1 > active_start:
                    segments.append(segment_from_frames(active_label, active_start, frame_count - 1, fps))
                active_label = KEY_LABELS[key]
                active_start = frame_count - 1
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if active_label is not None and active_start is not None and frame_count > active_start:
        segments.append(segment_from_frames(active_label, active_start, frame_count, fps))
    if frame_count == 0:
        video_path.unlink(missing_ok=True)
        output.rmdir()
        raise RuntimeError('No frames were captured')

    annotation = build_annotation(
        subject_id=subject_id, session_id=session_id,
        consent_confirmed=True, video_file=video_path.name, width=width, height=height,
        fps=fps, frame_count=frame_count, segments=segments)
    (output / 'annotations.json').write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved local video and interval annotations to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--subject-id', required=True, help='Anonymous identifier, e.g. sub-001; never enter a real name')
    parser.add_argument('--session-id', help='Opaque session identifier; generated if omitted')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--fallback-fps', type=float, default=30.0)
    parser.add_argument('--consent', action='store_true', required=True,
                        help='Acknowledge that all recorded people have given informed consent')
    args = parser.parse_args()
    if args.fallback_fps <= 0:
        parser.error('--fallback-fps must be positive')
    capture(args)


if __name__ == '__main__':
    main()
