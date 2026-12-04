"""Recalculate source-level metrics from preserved per-seed prediction tables."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run'
OUT=Path(__file__).resolve().parents[1]
rows=[]
ids_by_seed={}
for seed in (42,43,44):
    path=BASE/'full_experiment'/f'seed_{seed}'/'source_test_predictions.csv'
    df=pd.read_csv(path)
    if len(df)!=5367 or not df.sample_id.is_unique or df.user_id.nunique()!=1115:
        raise ValueError(f'Unexpected source denominator/identity: {path}')
    ids_by_seed[seed]=set(df.sample_id)
    for model in ('rf','mlp','cnn'):
        pred=df[f'pred_{model}']
        accepted=df.accepted.astype(bool)
        correct=pred.notna() & pred.eq(df.class_id)
        class_recall=[]
        for label in range(6):
            truth=df.class_id.eq(label)
            class_recall.append(float((correct & truth).sum()/truth.sum()))
        accepted_n=int(accepted.sum())
        rows.append({
            'seed':seed,'model':model,'source_n':len(df),'accepted_n':accepted_n,
            'coverage':accepted_n/len(df),'correct_source_n':int(correct.sum()),
            'source_success':float(correct.sum()/len(df)),
            'conditional_accuracy':float((correct & accepted).sum()/accepted_n),
            'source_macro_recall':sum(class_recall)/6,
            'prediction_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
if any(ids_by_seed[s]!=ids_by_seed[42] for s in (43,44)):
    raise ValueError('Seed source prediction IDs differ')
metrics=pd.DataFrame(rows)
metrics.to_csv(OUT/'tables/recalculated_source_metrics_by_seed.csv',index=False)
summary=metrics.groupby('model').agg(
    source_success_mean=('source_success','mean'),source_success_sd=('source_success','std'),
    conditional_accuracy_mean=('conditional_accuracy','mean'),conditional_accuracy_sd=('conditional_accuracy','std'),
    source_macro_recall_mean=('source_macro_recall','mean'),source_macro_recall_sd=('source_macro_recall','std')).reset_index()
summary.to_csv(OUT/'tables/recalculated_source_metrics_summary.csv',index=False)
protocol={
 'experiment_id':'revision_20261025-full','source_artifact':'full_experiment/seed_{42,43,44}/source_test_predictions.csv',
 'source_samples_per_seed':5367,'accepted_samples_per_seed':4715,'seed_sample_ids_identical':True,
 'denominators':{'source_success':'all 5367 source rows','conditional_accuracy':'4715 accepted rows'},
 'rejected_input_handling':'missing prediction counts as source failure and contributes zero true-class recall',
 'macro_recall_labels':[0,1,2,3,4,5],
 'prediction_file_sha256':{str(seed):metrics.loc[metrics.seed.eq(seed),'prediction_sha256'].iloc[0] for seed in (42,43,44)},
 'recalculation':'pandas counts from original saved predictions; no model output or predictions edited'}
(OUT/'metrics/recalculation_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
print(summary.to_string(index=False))
