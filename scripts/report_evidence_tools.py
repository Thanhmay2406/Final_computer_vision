"""Read-only helpers for reproducing saved report evidence."""
from hashlib import sha256
from pathlib import Path

import pandas as pd


def recalculate_source_metrics(frame, model_names):
    """Recalculate source, coverage, conditional, and macro-recall metrics."""
    required = {'class_id', 'accepted'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required prediction columns: {sorted(missing)}')
    if frame.empty or frame['class_id'].isna().any():
        raise ValueError('Source predictions must contain labeled rows')
    accepted = frame['accepted'].astype(bool)
    rows = []
    classes = sorted(frame['class_id'].astype(int).unique().tolist())
    for model in model_names:
        pred_col = f'pred_{model}'
        if pred_col not in frame.columns:
            raise ValueError(f'Missing model prediction column: {pred_col}')
        pred = frame[pred_col]
        correct = pred.notna() & pred.eq(frame['class_id'])
        accepted_n = int(accepted.sum())
        if accepted_n == 0:
            raise ValueError('Conditional accuracy is undefined with no accepted rows')
        recalls = []
        for label in classes:
            truth = frame['class_id'].eq(label)
            denom = int(truth.sum())
            if not denom:
                raise ValueError(f'Class {label} has no source examples')
            recalls.append(float((correct & truth).sum() / denom))
        rows.append({
            'model': model,
            'source_n': int(len(frame)),
            'accepted_n': accepted_n,
            'coverage': float(accepted_n / len(frame)),
            'correct_source_n': int(correct.sum()),
            'source_success': float(correct.sum() / len(frame)),
            'conditional_accuracy': float((correct & accepted).sum() / accepted_n),
            'source_macro_recall': float(sum(recalls) / len(recalls)),
        })
    return rows


def manifest_contingency(
    source_test_ids,
    current_accepted_ids,
    current_rejected_ids,
    historical_success_ids,
    historical_nohand_ids,
):
    source=set(source_test_ids)
    accepted=set(current_accepted_ids)
    rejected=set(current_rejected_ids)
    old_success=set(historical_success_ids)
    old_nohand=set(historical_nohand_ids)
    if accepted & rejected:
        raise ValueError('Current accepted/rejected partition overlaps')
    if accepted | rejected != source:
        raise ValueError('Current accepted/rejected partition does not cover source test IDs')
    if old_success & old_nohand:
        raise ValueError('Historical success/no_hand partition overlaps')
    rows={
        'historical_success': {
            'current_accepted':len(source & old_success & accepted),
            'current_no_hand':len(source & old_success & rejected),
            'total':len(source & old_success),
        },
        'historical_no_hand': {
            'current_accepted':len(source & old_nohand & accepted),
            'current_no_hand':len(source & old_nohand & rejected),
            'total':len(source & old_nohand),
        },
    }
    unmatched=sorted(source - old_success - old_nohand)
    return {
        'current_test_total':len(source),
        'current_accepted_total':len(accepted),
        'current_no_hand_total':len(rejected),
        'rows':rows,
        'unmatched_ids':unmatched,
    }


def verify_recorded_hashes(root, expected_hashes):
    root=Path(root)
    failed=[]
    passed=0
    for relpath,expected in expected_hashes.items():
        path=root/relpath
        if not path.is_file():
            failed.append({'path':relpath,'expected':expected,'actual':None,'reason':'missing'})
            continue
        actual=sha256(path.read_bytes()).hexdigest()
        if actual==expected:
            passed+=1
        else:
            failed.append({'path':relpath,'expected':expected,'actual':actual,'reason':'hash_mismatch'})
    return {'checked_files':len(expected_hashes),'passed':passed,'failed':failed}
