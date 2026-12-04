#!/usr/bin/env python3
"""Recalculate source metrics into a new output directory; never overwrite evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_evidence_tools import recalculate_source_metrics
DEFAULT_BASE=ROOT/'results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; seed_ids={}
    for seed in (42,43,44):
        path=args.base/'full_experiment'/f'seed_{seed}'/'source_test_predictions.csv'
        frame=pd.read_csv(path)
        if len(frame)!=5367 or not frame.sample_id.is_unique or frame.user_id.nunique()!=1115:
            raise ValueError(f'Unexpected source denominator or identities in {path}')
        seed_ids[seed]=set(frame.sample_id)
        if int(frame.accepted.astype(bool).sum())!=4715:
            raise ValueError(f'Unexpected accepted count in {path}')
        seed_rows=recalculate_source_metrics(frame,['rf','mlp','cnn'])
        for row in seed_rows:
            row.update(seed=seed,prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            rows.append(row)
    if any(seed_ids[s]!=seed_ids[42] for s in (43,44)):
        raise ValueError('The three seeds do not use the same source test IDs')
    details=pd.DataFrame(rows).sort_values(['model','seed'])
    details.to_csv(args.output_dir/'source_metrics_by_seed.csv',index=False)
    summary=details.groupby('model').agg(
        source_success_mean=('source_success','mean'),source_success_sd=('source_success','std'),
        conditional_accuracy_mean=('conditional_accuracy','mean'),conditional_accuracy_sd=('conditional_accuracy','std'),
        source_macro_recall_mean=('source_macro_recall','mean'),source_macro_recall_sd=('source_macro_recall','std')).reset_index()
    summary.to_csv(args.output_dir/'source_metrics_summary.csv',index=False)
    report={'status':'PASS','source_rows_per_seed':5367,'accepted_rows_per_seed':4715,
            'same_sample_ids_across_seeds':True,'details_rows':len(details),
            'mean_sample_sd':True,'source_success_denominator':'all 5,367 source rows',
            'conditional_accuracy_denominator':'4,715 accepted rows',
            'missing_predictions_count_as_source_failures':True,
            'historical_predictions_modified':False}
    (args.output_dir/'source_metrics_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(summary.to_string(index=False))
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
