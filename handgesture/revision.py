"""Validation-only choices for the subject-disjoint repair experiment."""
import json

import numpy as np


def select_padding(table):
    required={'padding','class_id','source','accepted'}
    if required-set(table) or table.empty:
        raise ValueError('Incomplete padding comparison')
    if (not np.isfinite(table[list(required)].to_numpy(dtype=float)).all()
            or (table.source<=0).any() or (table.accepted<0).any()
            or (table.accepted>table.source).any()):
        raise ValueError('Invalid coverage counts')
    scores=[]
    if set(table.padding)!={0,.25,.5}:
        raise ValueError('Need a complete 0/25/50% padding comparison')
    for padding,rows in table.groupby('padding'):
        if len(rows)!=6 or set(rows.class_id)!=set(range(6)):
            raise ValueError('Incomplete class coverage comparison')
        scores.append((float((rows.accepted/rows.source).mean()),float(padding)))
    return min(scores,key=lambda x:(-x[0],x[1]))[1]


def choose_cnn_across_seeds(records):
    architectures={'gap','spatial','mobilenet_v3_small'};seeds={42,43,44}
    expected={(s,a) for s in seeds for a in architectures}
    actual=[(r['protocol']['seed'],r['config']['architecture']) for r in records]
    if len(records)!=9 or set(actual)!=expected or any(r['model']!='cnn' for r in records):
        raise ValueError('Need the complete three-seed CNN matrix')
    keys=['manifest_sha256','preprocessing_fingerprint','smoke_test',
          'validation_sample_ids','class_mapping','sample_counts']
    identities={json.dumps({k:r['protocol'].get(k) for k in keys},sort_keys=True) for r in records}
    if len(identities)!=1:
        raise ValueError('Mixed candidate protocol across seeds')
    summary=[]
    for architecture in sorted(architectures):
        group=[r for r in records if r['config']['architecture']==architecture]
        f1=[r['validation_metrics']['macro_f1'] for r in group]
        loss=[r['validation_loss'] for r in group]
        if not all(x is not None and np.isfinite(x) for x in f1+loss):
            raise ValueError('Missing or nonfinite validation scores')
        summary.append(dict(architecture=architecture,mean_validation_macro_f1=float(np.mean(f1)),
                            mean_validation_loss=float(np.mean(loss))))
    selected=min(summary,key=lambda r:(-r['mean_validation_macro_f1'],r['mean_validation_loss'],r['architecture']))
    return dict(selected_architecture=selected['architecture'],seeds=sorted(seeds),candidates=summary,
                criterion='mean validation macro-F1 across seeds, then mean validation loss; test not used')


def checkpoint_identity(records):
    """Location-independent integrity lock for the registered candidate matrix."""
    result={}
    for record in records:
        key=f"seed_{record['protocol']['seed']}/{record['config']['architecture']}"
        if key in result:raise ValueError('Duplicate registered checkpoint identity')
        result[key]=record['artifact_sha256']['model.pt']
    return result


def validate_final_matches_runs(verified,registered):
    """Internal consistency alone cannot establish the seed/checkpoint provenance."""
    if set(verified)!=set(registered):raise ValueError('Final models differ from registered runs')
    keys=['seed','manifest_sha256','preprocessing_fingerprint','smoke_test',
          'class_mapping','validation_sample_ids']
    for model,expected in registered.items():
        metrics=verified[model]['metrics']
        if (metrics['config']!=expected['config']
                or any(metrics['protocol'].get(k)!=expected['protocol'].get(k) for k in keys)):
            raise ValueError('Final seed/protocol differs from registered run')
        if metrics['artifact_sha256']!=expected['artifact_sha256']:
            raise ValueError('Final checkpoint differs from registered run')
