#!/usr/bin/env python3
"""CPU-load every registered final RF, MLP, and CNN checkpoint and probe shape."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handgesture.models import GesturePredictor

DEFAULT_BASE=ROOT/'results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    checks=[]
    for seed in (42,43,44):
        for model in ('rf','mlp','cnn'):
            directory=args.base/'full_experiment'/f'seed_{seed}'/'final'/model
            predictor=GesturePredictor(directory)
            if model in ('rf','mlp'):
                probs=predictor.predict(features=np.zeros(63,dtype=np.float32))
            else:
                probs=predictor.predict(roi=np.zeros((128,128,3),dtype=np.uint8))
            probs=np.asarray(probs,dtype=float)
            if probs.shape!=(6,) or not np.isfinite(probs).all() or not np.isclose(probs.sum(),1.0,atol=1e-4):
                raise ValueError(f'Invalid six-class output for seed={seed}, model={model}: {probs}')
            record_path=directory/('metrics.json' if (directory/'metrics.json').exists() else 'run.json')
            record=json.loads(record_path.read_text())
            checkpoint_name='model.joblib' if model=='rf' else 'model.pt'
            checks.append({'seed':seed,'model':model,'architecture':predictor.architecture,
                           'checkpoint_sha256':record['artifact_sha256'][checkpoint_name],
                           'dummy_probe_shape':list(probs.shape),'probability_sum':float(probs.sum()),
                           'status':'PASS'})
    result={'status':'PASS','device':'CPU','checkpoint_count':len(checks),
            'models_loaded':checks,'scope':'Architecture loading and finite six-class inference probe; no accuracy claim.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
