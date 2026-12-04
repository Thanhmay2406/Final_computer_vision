#!/usr/bin/env python3
"""Build or submit a private, three-seed repair experiment with locked data."""
from pathlib import Path
import argparse
import base64
import io
import json
import sys
import zipfile
from datetime import datetime,timezone

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.submit_kaggle_v2 import build_submission as build_runtime_submission

ROOT=Path(__file__).resolve().parents[1]


def build_submission(folder,kernel,dataset,data_sha256,smoke=False,evaluate_test=False,data_file_hashes=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if len(data_sha256)!=64 or any(c not in '0123456789abcdef' for c in data_sha256):
        raise ValueError('Need the verified dataset archive SHA-256')
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        paths=[*sorted((ROOT/'handgesture').glob('*.py')),ROOT/'scripts/kaggle_notebook_support.py',
               ROOT/'scripts/run_repair_training.py']
        for path in paths:archive.write(path,str(path.relative_to(ROOT)))
    encoded=base64.b64encode(payload.getvalue()).decode()
    program=f'''from pathlib import Path
import base64,io,zipfile,hashlib,sys,runpy,os
SMOKE_TEST = {bool(smoke)!r}
EVALUATE_TEST = {bool(evaluate_test)!r}
EXPECTED_DATA_SHA256 = {data_sha256!r}
EXPECTED_DATA_FILES = {data_file_hashes or {}!r}
root=Path('/kaggle/working/repair_subjectwise_20261025')
root.mkdir(parents=True,exist_ok=True)
project=root/'project';project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(project)
sys.path.insert(0,str(project))
from handgesture.runtime import progress,stage
from handgesture.preprocessing import sha256
from handgesture.cloud_input import resolve_cloud_input,find_input_files
os.environ['HG_PROGRESS_PATH']=str(root/'progress.json')
def find_input(filename):
    matches=find_input_files('/kaggle/input',filename)
    if len(matches)!=1:raise ValueError(f'Need one input {{filename}}, found {{len(matches)}}')
    return matches[0]
with stage('verify_repair_input'):
    data_root,source_manifest,input_mode=resolve_cloud_input('/kaggle/input',root,EXPECTED_DATA_SHA256,EXPECTED_DATA_FILES)
    print('Repair input verification:',input_mode,flush=True)
    weights=find_input('mobilenet_v3_small-047dcff4.pth')
arguments=['run_repair_training.py','--data-root',str(data_root),
          '--source-manifest',str(source_manifest),
          '--results-root',str(root/'experiment'),'--weights',str(weights),'--device','cuda','--workers','0']
if not SMOKE_TEST:
    # Exercise the actual GPU/runtime before the full run, without evaluating test.
    sys.argv=list(arguments)
    sys.argv[sys.argv.index('--results-root')+1]=str(root/'gpu_smoke')
    sys.argv.append('--smoke')
    with stage('repair_gpu_preflight'):
        runpy.run_path(str(project/'scripts/run_repair_training.py'),run_name='__main__')
sys.argv=list(arguments)
if SMOKE_TEST:sys.argv.append('--smoke')
if EVALUATE_TEST:sys.argv.append('--evaluate-test')
with stage('repair_training'):
    runpy.run_path(str(project/'scripts/run_repair_training.py'),run_name='__main__')
with stage('archive_repair_outputs'):
    target=Path('/kaggle/working/repair_results.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for path in sorted((root/'experiment').rglob('*')):
            if path.is_file():archive.write(path,str(path.relative_to(root/'experiment')))
    Path('/kaggle/working/repair_export.json').write_text(__import__('json').dumps(
        {{'archive_sha256':sha256(target),'source_data_sha256':EXPECTED_DATA_SHA256,
          'smoke_test':SMOKE_TEST,'test_evaluated':EVALUATE_TEST,'input_verification_mode':input_mode}},indent=2)+'\\n')
progress(stage='repair_export',status='complete',smoke_test=SMOKE_TEST,test_evaluated=EVALUATE_TEST)
'''
    (folder/'repair_program.py').write_text(program)
    build_runtime_submission(folder,kernel,program_override=program,
        dataset_sources=[dataset,'thanhmay2406/hand-gesture-v2-runtime-assets-20261015'],
        deadline_seconds=43200)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel',required=True)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--data-sha256',required=True)
    parser.add_argument('--input-verification',type=Path,help='Local archive/member hash record for expanded Kaggle datasets')
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--evaluate-test',action='store_true')
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    file_hashes=None
    if args.input_verification:
        verification=json.loads(args.input_verification.read_text())
        if verification['sha256']!=args.data_sha256:raise ValueError('Input verification archive hash differs')
        file_hashes=verification['member_sha256']
    build_submission(args.folder,args.kernel,args.dataset,args.data_sha256,args.smoke,args.evaluate_test,file_hashes)
    if not args.submit:
        print(args.folder);return
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    result=api.kernels_push(str(args.folder),timeout='43200',acc='nvidiaTeslaT4')
    if getattr(result,'error',None):raise RuntimeError(result.error)
    record=dict(kernel=args.kernel,url=getattr(result,'url',None),
                version_number=getattr(result,'version_number',None),status='submitted',
                smoke_test=args.smoke,test_evaluation_enabled=args.evaluate_test,
                data_sha256=args.data_sha256,submitted_at_utc=datetime.now(timezone.utc).isoformat())
    (args.folder/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
