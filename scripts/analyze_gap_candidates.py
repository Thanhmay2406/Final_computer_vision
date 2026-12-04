#!/usr/bin/env python3
"""Summarize saved CNN-GAP validation curves and confusion matrices; no training."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_BASE=ROOT/'results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; curves=[]
    for seed in (42,43,44):
        d=args.base/'full_experiment'/f'seed_{seed}'/'candidates/gap'
        pred=pd.read_csv(d/'validation_predictions.csv')
        history=pd.read_csv(d/'history.csv')
        y=pred.y_true.astype(int); yhat=pred.y_pred.astype(int)
        cm=confusion_matrix(y,yhat,labels=list(range(6)))
        pd.DataFrame(cm,index=range(6),columns=range(6)).to_csv(args.output_dir/f'gap_validation_confusion_seed_{seed}.csv')
        best=history.loc[history.validation_macro_f1.idxmax()]
        summary={'seed':seed,'validation_n':int(len(pred)),
                 'accuracy':float(accuracy_score(y,yhat)),
                 'macro_f1':float(f1_score(y,yhat,labels=list(range(6)),average='macro',zero_division=0)),
                 'epochs_logged':int(history.epoch.nunique()),
                 'best_epoch_by_validation_macro_f1':int(best.epoch),
                 'best_logged_validation_macro_f1':float(best.validation_macro_f1),
                 'best_logged_validation_loss':float(best.validation_loss),
                 'prediction_csv':'validation_predictions.csv','split':'validation'}
        rows.append(summary)
        for _,r in history.iterrows(): curves.append({'seed':seed,**r.to_dict()})
    pd.DataFrame(rows).to_csv(args.output_dir/'gap_validation_summary.csv',index=False)
    pd.DataFrame(curves).to_csv(args.output_dir/'gap_learning_curves.csv',index=False)
    result={'status':'PASS','candidate':'CNN GAP','seeds':[42,43,44],
            'metrics_from_saved_validation_predictions':True,
            'selection_warning':'Validation data were part of model development; this is descriptive analysis and not independent test evidence.',
            'per_seed':rows}
    (args.output_dir/'gap_analysis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
