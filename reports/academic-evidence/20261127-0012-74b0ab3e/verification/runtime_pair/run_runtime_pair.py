"""Run identical validation inputs through the selected installed MediaPipe runtime."""
import argparse, csv, hashlib, json, os, sys, time
os.environ.setdefault('DISABLE_RTKIT','1')
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
from handgesture.preprocessing import HandPreprocessor,PreprocessingConfig,sha256

a=argparse.ArgumentParser();a.add_argument('--runtime',required=True);a.add_argument('--sample-csv',required=True);a.add_argument('--output',required=True);args=a.parse_args()
run=args.runtime
source_root=ROOT/'results_v2/revision_20261025/source_data'
report=json.loads((ROOT/'results_v2/revision_20261025/derived_data/metadata/preparation_report.json').read_text())
config_data=dict(report['preprocessing']);config_data['detector_runtime_version']=run
config=PreprocessingConfig(**config_data)
rows=list(csv.DictReader(open(args.sample_csv,newline='')))
out=Path(args.output);out.mkdir(parents=True,exist_ok=True);roi_dir=out/'roi';roi_dir.mkdir(exist_ok=True)
records=[];times=[];images=[]
with HandPreprocessor(config,ROOT/'assets/mediapipe/hand_landmarker.task','IMAGE') as processor:
 for row in rows:
  path=source_root/row['image_path']
  if sha256(path)!=row['image_sha256']:raise ValueError(f'Input SHA mismatch: {row["sample_id"]}')
  with Image.open(path) as im: image=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
  images.append((row,image))
 for _,image in images[:20]:processor.process(image)
 for row,image in images:
  start=time.perf_counter_ns();res=processor.process(image);times.append((time.perf_counter_ns()-start)/1e6)
  record={'sample_id':row['sample_id'],'gesture':row['gesture'],'class_id':int(row['class_id']),'status':res.status,'reason':res.reason,'latency_ms':times[-1]}
  if res.status=='ok':
   rid=hashlib.sha256(row['sample_id'].encode()).hexdigest()+'.png';Image.fromarray(res.roi).save(roi_dir/rid)
   record.update(features=res.features.tolist(),landmarks=res.landmarks.tolist(),bbox=list(res.bbox),roi_path=str((roi_dir/rid).relative_to(out)))
  records.append(record)
(out/'results.json').write_text(json.dumps({'runtime':run,'python':sys.version,'numpy':np.__version__,'detector_sha256':config.detector_sha256,'preprocessing_fingerprint':config.fingerprint,'warmup_count':20,'measured_count':len(records),'records':records,'latency_p50_ms':float(np.median(times)),'latency_p95_ms':float(np.percentile(times,95))},indent=2)+'\n')
print(json.dumps({'runtime':run,'measured':len(records),'p50_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'detected':sum(r['status']=='ok' for r in records)},indent=2))
