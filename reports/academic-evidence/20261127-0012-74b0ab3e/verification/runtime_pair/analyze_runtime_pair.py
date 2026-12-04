"""Compare pre-registered paired MediaPipe runtime outputs and locked-model predictions."""
from pathlib import Path
import json,warnings
import sys
import numpy as np,pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
from handgesture.webcam_runtime import load_webcam_predictor
from handgesture.preprocessing import PreprocessingConfig
OUT=Path(__file__).resolve().parent
p0=json.loads((OUT/'mediapipe_0_10_21/results.json').read_text())
p1=json.loads((OUT/'mediapipe_1_1_0/results.json').read_text())
a=pd.DataFrame(p0['records']).set_index('sample_id').sort_index();b=pd.DataFrame(p1['records']).set_index('sample_id').sort_index()
if list(a.index)!=list(b.index) or len(a)!=300:raise ValueError('Runtime outputs are not paired on all 300 IDs')
if set(a.status.unique())-{'ok','no_hand'} or set(b.status.unique())-{'ok','no_hand'}:raise ValueError('Unexpected preprocessing result state')
ok0=a.status.eq('ok');ok1=b.status.eq('ok');both=ok0&ok1
result={'experiment_id':'runtime_pair_mediapipe_20261127','n':len(a),'runtime_versions':['0.10.21','1.1.0'],'source_manifest_sha256':json.loads((ROOT/'results_v2/revision_20261025/source_data/metadata/source_report.json').read_text())['artifact_sha256']['manifest.csv'],'sample_manifest_sha256':__import__('hashlib').sha256((OUT.parent.parent/'protocols/runtime_pair/sample_manifest.csv').read_bytes()).hexdigest(),'detector_sha256':p0['detector_sha256'],'runtime_fingerprints':{'0.10.21':p0['preprocessing_fingerprint'],'1.1.0':p1['preprocessing_fingerprint']},'environments':{'0.10.21':{'python':p0['python'],'numpy':p0['numpy']},'1.1.0':{'python':p1['python'],'numpy':p1['numpy']}},'detection':{'agreement':float((ok0==ok1).mean()),'both_detected':int(both.sum()),'coverage_0_10_21':float(ok0.mean()),'coverage_1_1_0':float(ok1.mean()),'coverage_absolute_difference':float(abs(ok0.mean()-ok1.mean()))}}
land=[];norm=[];boxes=[]
source=ROOT/'results_v2/revision_20261025/source_data'
for sid in a.index[both]:
 x=np.asarray(a.loc[sid,'landmarks'],float);y=np.asarray(b.loc[sid,'landmarks'],float)
 img=source/sid
 with Image.open(img) as im:w,h=im.size
 delta=np.abs(x[:,:2]-y[:,:2])/np.array([w,h]);land.extend(delta.ravel().tolist())
 fx=np.asarray(a.loc[sid,'features'],float);fy=np.asarray(b.loc[sid,'features'],float);norm.extend(np.abs(fx-fy).tolist())
 boxes.append(np.abs(np.asarray(a.loc[sid,'bbox'],float)-np.asarray(b.loc[sid,'bbox'],float))/np.array([w,h,w,h]))
land=np.asarray(land);norm=np.asarray(norm);boxes=np.asarray(boxes)
result['geometry']={'landmark_xy_mean_abs_normalized':float(land.mean()),'landmark_xy_p95_abs_normalized':float(np.percentile(land,95)),'landmark_xy_max_abs_normalized':float(land.max()),'normalized_feature_mean_abs_difference':float(norm.mean()),'normalized_feature_p95_abs_difference':float(np.percentile(norm,95)),'roi_bbox_mean_abs_delta_normalized':boxes.mean(axis=0).tolist(),'roi_bbox_p95_abs_delta_normalized':np.percentile(boxes,95,axis=0).tolist()}
models={}
base=ROOT/'results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run/full_experiment/seed_42/final'
for model in ('rf','mlp','cnn'):
 folder=base/model;cfg=json.loads((folder/'model_config.json').read_text());pre=PreprocessingConfig(**cfg['preprocessing'])
 predictor,compatibility=load_webcam_predictor(folder,pre,'shared-python314')
 preds=[];confs=[];truth=[];runtime_ok0=[];runtime_ok1=[]
 for sid in a.index:
  rowa=a.loc[sid];rowb=b.loc[sid];truth.append(int(rowa.class_id)); pa=pb=None
  if rowa.status=='ok':
   if model=='cnn':
    with Image.open(OUT/'mediapipe_0_10_21'/rowa.roi_path) as im: xa=np.asarray(im.convert('RGB'))
    probs0=predictor.predict(roi=xa)
   else: probs0=predictor.predict(features=np.asarray(rowa.features,float))
   pa=int(np.argmax(probs0));ca=float(np.max(probs0))
  else: probs0=None;ca=None
  if rowb.status=='ok':
   if model=='cnn':
    with Image.open(OUT/'mediapipe_1_1_0'/rowb.roi_path) as im: xb=np.asarray(im.convert('RGB'))
    probs1=predictor.predict(roi=xb)
   else: probs1=predictor.predict(features=np.asarray(rowb.features,float))
   pb=int(np.argmax(probs1));cb=float(np.max(probs1))
  else: probs1=None;cb=None
  preds.append((pa,pb));confs.append((ca,cb));runtime_ok0.append(pa is not None);runtime_ok1.append(pb is not None)
 paired=[i for i,(x,y) in enumerate(preds) if x is not None and y is not None]
 agree=float(np.mean([preds[i][0]==preds[i][1] for i in paired])) if paired else None
 acc0=float(np.mean([preds[i][0]==truth[i] for i in range(len(truth)) if preds[i][0] is not None]))
 acc1=float(np.mean([preds[i][1]==truth[i] for i in range(len(truth)) if preds[i][1] is not None]))
 idx0=[i for i in range(len(truth)) if preds[i][0] is not None];idx1=[i for i in range(len(truth)) if preds[i][1] is not None]
 f10=float(f1_score([truth[i] for i in idx0],[preds[i][0] for i in idx0],labels=range(6),average='macro',zero_division=0))
 f11=float(f1_score([truth[i] for i in idx1],[preds[i][1] for i in idx1],labels=range(6),average='macro',zero_division=0))
 mr0=float(np.mean([sum(preds[i][0]==truth[i] for i in range(len(truth)) if truth[i]==c)/sum(y==c for y in truth) for c in range(6)]))
 mr1=float(np.mean([sum(preds[i][1]==truth[i] for i in range(len(truth)) if truth[i]==c)/sum(y==c for y in truth) for c in range(6)]))
 success0=float(sum(preds[i][0]==truth[i] for i in range(len(truth)) if preds[i][0] is not None)/len(truth))
 success1=float(sum(preds[i][1]==truth[i] for i in range(len(truth)) if preds[i][1] is not None)/len(truth))
 cd=[abs(confs[i][0]-confs[i][1]) for i in paired]
 models[model]={'prediction_agreement_intersection':agree,'prediction_agreement_overall_decision':float(np.mean([(x==y) for x,y in preds])),'accepted_n_0_10_21':sum(runtime_ok0),'accepted_n_1_1_0':sum(runtime_ok1),'conditional_accuracy_0_10_21':acc0,'conditional_accuracy_1_1_0':acc1,'conditional_accuracy_absolute_difference':abs(acc0-acc1),'conditional_macro_f1_0_10_21':f10,'conditional_macro_f1_1_1_0':f11,'conditional_macro_f1_absolute_difference':abs(f10-f11),'source_success_0_10_21':success0,'source_success_1_1_0':success1,'source_macro_recall_0_10_21':mr0,'source_macro_recall_1_1_0':mr1,'confidence_max_abs_difference_mean':float(np.mean(cd)) if cd else None,'confidence_max_abs_difference_p95':float(np.percentile(cd,95)) if cd else None,'sklearn_compatibility_audit':compatibility}
result['models']=models
criteria={'detection_agreement':result['detection']['agreement']>=.98,'coverage_absolute_difference':result['detection']['coverage_absolute_difference']<=.05,'landmark_mean':result['geometry']['landmark_xy_mean_abs_normalized']<=.01,'landmark_p95':result['geometry']['landmark_xy_p95_abs_normalized']<=.03}
for model,v in models.items():criteria[f'{model}_prediction_agreement']=v['prediction_agreement_intersection']>=.98;criteria[f'{model}_accuracy_delta']=v['conditional_accuracy_absolute_difference']<=.02
result['pre_registered_acceptance']=criteria;result['all_acceptance_criteria_pass']=all(criteria.values())
result['latency_ms']={'0.10.21':{'p50':p0['latency_p50_ms'],'p95':p0['latency_p95_ms']},'1.1.0':{'p50':p1['latency_p50_ms'],'p95':p1['latency_p95_ms']}}
result['limitations']='300 stratified validation images; validation contributed to model development, so this is not independent final evidence or webcam equivalence.'
(OUT/'paired_runtime_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
