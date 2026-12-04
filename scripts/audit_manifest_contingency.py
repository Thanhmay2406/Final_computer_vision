#!/usr/bin/env python3
"""Reconcile current test IDs with the historical success and no_hand manifests."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_evidence_tools import manifest_contingency
REV=ROOT/'results_v2/revision_20261025'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    source=pd.read_csv(REV/'source_data/metadata/manifest.csv')
    derived=pd.read_csv(REV/'derived_data/metadata/manifest.csv')
    rejected=pd.read_csv(REV/'derived_data/metadata/rejections.csv')
    legacy=pd.read_csv(ROOT/'data/metadata/manifest.csv')
    legacy_nohand=pd.read_csv(ROOT/'data/metadata/no_hand_log.csv')
    source_test=source.loc[source.split.eq('test')]
    accepted=derived.loc[derived.split.eq('test')]
    current_rejected=rejected.loc[rejected.split.eq('test')]
    if not source_test.sample_id.is_unique or not accepted.sample_id.is_unique or not current_rejected.sample_id.is_unique:
        raise ValueError('Duplicate sample IDs in a current manifest partition')
    old_success=set(legacy.sample_id)
    old_nohand=set()
    for value in legacy_nohand.filepath.astype(str):
        path=PurePosixPath(value)
        old_nohand.add(f'{path.parent.name}/{path.name}')
    result=manifest_contingency(
        set(source_test.sample_id),set(accepted.sample_id),set(current_rejected.sample_id),
        old_success,old_nohand)
    rows=[]
    for name,counts in result['rows'].items():
        rows.append({'historical_status':name,**counts})
    rows.append({'historical_status':'current_total',
                 'current_accepted':result['current_accepted_total'],
                 'current_no_hand':result['current_no_hand_total'],
                 'total':result['current_test_total']})
    pd.DataFrame(rows).to_csv(args.output_dir/'manifest_contingency.csv',index=False)
    hashes={}
    for label,path in {
        'source_manifest':REV/'source_data/metadata/manifest.csv',
        'derived_manifest':REV/'derived_data/metadata/manifest.csv',
        'current_rejections':REV/'derived_data/metadata/rejections.csv',
        'historical_manifest':ROOT/'data/metadata/manifest.csv',
        'historical_nohand_log':ROOT/'data/metadata/no_hand_log.csv'}.items():
        hashes[label]=hashlib.sha256(path.read_bytes()).hexdigest()
    result.update({'manifest_sha256':hashes,
                   'historical_input_padding':0.5,
                   'current_input_padding':0.0,
                   'causal_scope':'The configuration difference is consistent with changed no_hand status for 30 historical successes, but per-image causation is not established without replay under both settings.'})
    (args.output_dir/'manifest_contingency.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
