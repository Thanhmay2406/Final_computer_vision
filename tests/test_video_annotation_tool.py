import pytest

from handgesture.video_annotation import (
    GESTURE_LABELS,
    build_annotation,
    normalize_subject_id,
    segment_from_frames,
    validate_explicit_consent,
)


def test_subject_id_must_be_anonymous_and_machine_readable():
    assert normalize_subject_id('sub-001') == 'sub-001'
    with pytest.raises(ValueError):
        normalize_subject_id('Nguyen Van A')


def test_consent_requires_flag_and_interactive_confirmation():
    assert validate_explicit_consent(True, 'YES') is True
    with pytest.raises(PermissionError):
        validate_explicit_consent(False, 'YES')
    with pytest.raises(PermissionError):
        validate_explicit_consent(True, 'yes')


def test_segments_cover_six_gestures_no_hand_transitions_and_other():
    assert set(GESTURE_LABELS) == {'0', '1', '2', '3', '4', '5', 'no_hand', 'transition', 'other'}
    segment = segment_from_frames('transition', 10, 20, 30.0)
    assert segment == {'label': 'transition', 'start_frame': 10, 'end_frame': 20,
                       'start_s': pytest.approx(10 / 30), 'end_s': pytest.approx(20 / 30)}


def test_annotation_captures_schema_and_privacy_scope():
    annotation = build_annotation(
        subject_id='sub-001', session_id='session-abc', consent_confirmed=True,
        video_file='video.mp4', width=640, height=480, fps=30.0,
        frame_count=60, segments=[segment_from_frames('0', 0, 60, 30.0)])
    assert annotation['schema_version'] == '1.0'
    assert annotation['subject_id'] == 'sub-001'
    assert annotation['consent_confirmed'] is True
    assert annotation['video']['frame_count'] == 60
    assert annotation['video']['resolution'] == [640, 480]
    assert annotation['segments'][0]['label'] == '0'
    assert 'name' not in annotation and 'email' not in annotation


def test_invalid_interval_is_rejected():
    with pytest.raises(ValueError):
        segment_from_frames('0', 10, 10, 30.0)
