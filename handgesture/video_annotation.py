"""Schema helpers for consented local video capture and interval annotation."""
from __future__ import annotations

import re

GESTURE_LABELS = {str(i): str(i) for i in range(6)} | {
    'no_hand': 'No hand visible',
    'transition': 'Transition between gestures',
    'other': 'Out of the six target classes',
}


def normalize_subject_id(subject_id: str) -> str:
    value = subject_id.strip()
    if not re.fullmatch(r'sub-[A-Za-z0-9_-]{1,32}', value):
        raise ValueError('subject_id must be an anonymous ID such as sub-001; do not use a name or contact detail')
    return value


def validate_explicit_consent(consent_flag: bool, confirmation: str) -> bool:
    if not consent_flag or confirmation != 'YES':
        raise PermissionError('Capture requires --consent and an exact YES confirmation from the operator')
    return True


def segment_from_frames(label: str, start_frame: int, end_frame: int, fps: float) -> dict:
    if label not in GESTURE_LABELS:
        raise ValueError(f'Unsupported label: {label}')
    if start_frame < 0 or end_frame <= start_frame or fps <= 0:
        raise ValueError('A segment requires start_frame >= 0, end_frame > start_frame, and fps > 0')
    return {
        'label': label,
        'start_frame': int(start_frame),
        'end_frame': int(end_frame),
        'start_s': start_frame / fps,
        'end_s': end_frame / fps,
    }


def build_annotation(*, subject_id: str, session_id: str, consent_confirmed: bool,
                     video_file: str, width: int, height: int, fps: float,
                     frame_count: int, segments: list[dict]) -> dict:
    sid = normalize_subject_id(subject_id)
    if not consent_confirmed:
        raise PermissionError('Consent must be confirmed before annotations are created')
    if not session_id or '/' in session_id or '\\' in session_id:
        raise ValueError('session_id must be a nonempty opaque identifier')
    if width <= 0 or height <= 0 or fps <= 0 or frame_count < 0:
        raise ValueError('Invalid video metadata')
    for segment in segments:
        if segment['label'] not in GESTURE_LABELS:
            raise ValueError(f"Unsupported label: {segment['label']}")
        if segment['end_frame'] > frame_count:
            raise ValueError('Segment extends past the recorded video')
    return {
        'schema_version': '1.0',
        'subject_id': sid,
        'session_id': session_id,
        'consent_confirmed': True,
        'video': {
            'file': video_file,
            'resolution': [int(width), int(height)],
            'fps': float(fps),
            'frame_count': int(frame_count),
        },
        'labels': GESTURE_LABELS,
        'segments': segments,
        'privacy': 'Local-only capture; subject_id is pseudonymous. Obtain and retain consent outside the video file.',
    }
