#!/usr/bin/env python3
"""Prepare the repair cohort and compare detector padding on validation only."""
from pathlib import Path
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from handgesture.data import validate_subject_splits, safe_path
from handgesture.preprocessing import HandPreprocessor, PreprocessingConfig, sha256
from handgesture.subject_source import prepare_hagrid_source
from handgesture.revision import select_padding

_processor=None
_source=None


def probe_init(source, detector, padding):
    global _processor,_source
    _source=Path(source)
    _processor=HandPreprocessor(PreprocessingConfig(sha256(detector),detector_input_padding=padding),detector)


def probe_row(row):
    path=safe_path(_source,row['image_path'])
    if sha256(path)!=row['image_sha256']:
        raise ValueError('Source image hash mismatch')
    with Image.open(path) as image:
        rgb=np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    result=_processor.process(rgb)
    return dict(sample_id=row['sample_id'],class_id=row['class_id'],user_id=row['user_id'],
                status=result.status,reason=result.reason)


def probe_padding(source, detector, output, workers=4):
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('Padding probe output exists')
    manifest=source/'metadata/manifest.csv'
    frame=pd.read_csv(manifest)
    validate_subject_splits(frame)
    validation=frame.loc[frame.split.eq('validation')].copy()
    if set(validation.class_id)!=set(range(6)):raise ValueError('Validation is missing classes')
    stage=output.with_name(output.name+'.staging')
    stage.mkdir(parents=True,exist_ok=False)
    summary=[]
    for padding in [0,.25,.5]:
        results=[]
        with ProcessPoolExecutor(max_workers=workers,initializer=probe_init,
                                 initargs=(str(source),str(detector),padding)) as pool:
            for index,item in enumerate(pool.map(probe_row,validation.to_dict('records'),chunksize=16),1):
                results.append(item)
                if index%500==0:print(f'padding={padding}: {index}/{len(validation)}',flush=True)
        table=pd.DataFrame(results)
        table.to_csv(stage/f'padding_{padding:g}_validation.csv',index=False)
        for c in range(6):
            rows=table.loc[table.class_id.eq(c)]
            summary.append(dict(padding=padding,class_id=c,source=len(rows),accepted=int(rows.status.eq('ok').sum())))
    table=pd.DataFrame(summary)
    chosen=select_padding(table)
    table.to_csv(stage/'coverage_by_class.csv',index=False)
    record=dict(selected_padding=chosen,criterion='macro valid-input coverage on validation; smaller padding breaks ties',
                source_manifest_sha256=sha256(manifest),detector_sha256=sha256(detector),
                validation_sample_ids=validation.sample_id.tolist(),test_used=False,
                preprocessing=vars(PreprocessingConfig(sha256(detector),detector_input_padding=chosen)),
                artifact_sha256={p.name:sha256(p) for p in stage.glob('*.csv')})
    (stage/'selection.json').write_text(json.dumps(record,indent=2)+'\n')
    stage.rename(output)
    print(json.dumps({k:v for k,v in record.items() if k not in {'validation_sample_ids','artifact_sha256'}},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    source=sub.add_parser('source')
    source.add_argument('--archive',type=Path,required=True)
    source.add_argument('--output',type=Path,required=True)
    source.add_argument('--source-version',required=True)
    source.add_argument('--sha256',required=True)
    source.add_argument('--legacy-manifest',type=Path)
    probe=sub.add_parser('padding')
    probe.add_argument('--source',type=Path,required=True)
    probe.add_argument('--detector',type=Path,required=True)
    probe.add_argument('--output',type=Path,required=True)
    probe.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.action=='source':
        _,report=prepare_hagrid_source(args.archive,args.output,args.source_version,args.sha256,args.legacy_manifest)
        print(json.dumps(report,indent=2))
    else:probe_padding(args.source,args.detector,args.output,args.workers)


if __name__=='__main__':main()
