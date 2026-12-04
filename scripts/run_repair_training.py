#!/usr/bin/env python3
"""Run the registered three-seed experiment; test evaluation is explicitly gated."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch

from handgesture.data import load_dataset, validate_subject_splits, write_json
from handgesture.preprocessing import sha256
from handgesture.training import train_run, read_run, finalize, verify_outputs
from handgesture.revision import choose_cnn_across_seeds,checkpoint_identity,validate_final_matches_runs
from handgesture.source_evaluation import join_source_predictions, summarize_source, bootstrap_source
from handgesture.runtime import progress


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--source-manifest',type=Path,required=True)
    parser.add_argument('--results-root',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--evaluate-test',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1 if args.smoke else 2)
    source=pd.read_csv(args.source_manifest)
    if not validate_subject_splits(source):raise ValueError('Source must carry user_id')
    frame,preparation=load_dataset(args.data_root)
    if preparation.get('split_protocol')!='subject_disjoint':raise ValueError('Need subject-disjoint derived data')
    rejected=pd.read_csv(args.data_root/'metadata/rejections.csv')
    accounted=pd.concat([frame[['sample_id','split','class_id','user_id']],
                         rejected[['sample_id','split','class_id','user_id']]],ignore_index=True)
    if not accounted.sample_id.is_unique or set(accounted.sample_id)!=set(source.sample_id):
        raise ValueError('Derived accepted/rejected IDs do not account for all source samples')
    reference=source.set_index('sample_id').loc[accounted.sample_id]
    for column in ['split','class_id','user_id']:
        if not (accounted[column].to_numpy()==reference[column].to_numpy()).all():
            raise ValueError('Derived truth/split/subject differs from source')
    if preparation['identity']['source_manifest_sha256']!=sha256(args.source_manifest):
        raise ValueError('Source manifest differs from preprocessing')
    root=args.results_root;root.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed in [42,43,44]:
        seed_root=root/f'seed_{seed}'
        for kind,architecture in [('rf','rf'),('mlp','mlp'),('cnn','gap'),('cnn','spatial'),('cnn','mobilenet_v3_small')]:
            folder=seed_root/('candidates' if kind=='cnn' else 'runs')/architecture
            if folder.exists():
                record=read_run(folder)
                if (record['protocol']['manifest_sha256']!=sha256(args.data_root/'metadata/manifest.csv')
                        or record['protocol']['seed']!=seed or record['model']!=kind
                        or record['config']['architecture']!=architecture
                        or record['protocol']['smoke_test']!=bool(args.smoke or preparation['smoke_test'])):
                    raise ValueError('Existing run differs from registered experiment')
            else:
                train_run(args.data_root,folder,kind,architecture,
                          args.weights if kind=='cnn' else None,smoke=args.smoke,
                          device=args.device,workers=args.workers,seed=seed)
                record=read_run(folder)
            if kind=='cnn':records.append(record)
    selected=choose_cnn_across_seeds(records)
    selected.update(source_manifest_sha256=sha256(args.source_manifest),
                    derived_manifest_sha256=sha256(args.data_root/'metadata/manifest.csv'),
                    preprocessing_fingerprint=preparation['preprocessing_fingerprint'],
                    smoke_test=bool(args.smoke or preparation['smoke_test']),
                    checkpoint_sha256=checkpoint_identity(records))
    selection=root/'cross_seed_selection.json'
    if selection.exists() and json.loads(selection.read_text())!=selected:
        raise ValueError('Locked cross-seed selection differs; use another experiment')
    write_json(selection,selected)
    if not args.evaluate_test:
        progress(stage='repair_validation',status='complete',test_evaluated=False,selection=str(selection))
        return
    # Selection is persisted before reading test predictions or running test inference.
    for seed in [42,43,44]:
        seed_root=root/f'seed_{seed}';final=seed_root/'final'
        if not final.exists():
            finalize(args.data_root,seed_root/'runs/rf',seed_root/'runs/mlp',
                     [seed_root/'candidates'/a for a in ['gap','spatial','mobilenet_v3_small']],
                     final,cnn_selection_records=records)
        verified=verify_outputs(final,args.data_root)
        registered={m:read_run(seed_root/'runs'/m) for m in ['rf','mlp']}
        registered['cnn']=read_run(seed_root/'candidates'/selected['selected_architecture'])
        validate_final_matches_runs(verified,registered)
        if verified['cnn']['metrics']['config']['architecture']!=selected['selected_architecture']:
            raise ValueError('Final CNN differs from locked selection')
        if not selected['smoke_test']:
            source_test=source.loc[source.split.eq('test')].copy()
            accepted=frame.loc[frame.split.eq('test'),'sample_id']
            predictions={m:pd.read_csv(final/m/'test_predictions.csv') for m in ['rf','mlp','cnn']}
            joined=join_source_predictions(source_test,accepted,predictions)
            failures=rejected.set_index('sample_id')
            joined['preprocessing_status']=joined.sample_id.map(failures.status).fillna('ok')
            joined['preprocessing_reason']=joined.sample_id.map(failures.reason).fillna('')
            joined.to_csv(seed_root/'source_test_predictions.csv',index=False)
            write_json(seed_root/'source_test_metrics.json',summarize_source(joined))
            if seed==42:
                write_json(seed_root/'source_test_bootstrap.json',bootstrap_source(joined))
    progress(stage='repair_experiment',status='complete',smoke_test=selected['smoke_test'],test_evaluated=True)


if __name__=='__main__':main()
