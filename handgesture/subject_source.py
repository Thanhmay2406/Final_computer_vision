"""Build an auditable source cohort before detector inference or model selection."""
from pathlib import Path
import json
import hashlib
from collections import defaultdict
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from PIL import Image, ImageOps

from handgesture.data import GESTURES, validate_subject_splits
from handgesture.preprocessing import sha256


def read_annotations(annotation_dir, source_version, gestures=None):
    """Read HaGRID v1 single-hand records; retain all exclusions with reasons."""
    if not isinstance(source_version,str) or not source_version.strip():
        raise ValueError('source_version is required')
    gestures=GESTURES if gestures is None else gestures
    rows=[];excluded=[]
    for gesture in gestures:
        if gesture not in GESTURES:
            raise ValueError(f'Unknown gesture: {gesture}')
        annotations=json.loads((Path(annotation_dir)/(gesture+'.json')).read_text())
        for annotation_id,item in sorted(annotations.items()):
            if (not annotation_id or '/' in annotation_id or '\\' in annotation_id
                    or annotation_id in {'.','..'}):
                raise ValueError('Unsafe annotation ID')
            labels=item.get('labels',[]);boxes=item.get('bboxes',[])
            user=item.get('user_id')
            reason=None
            if labels!=[gesture] or not isinstance(boxes,list) or len(boxes)!=1:
                reason='not_single_target_hand'
            elif not isinstance(user,str) or not user.strip():
                reason='missing_user_id'
            else:
                try:
                    box=np.asarray(boxes[0],dtype=float)
                    valid=(box.shape==(4,) and np.isfinite(box).all()
                           and (box[:2]>=0).all() and (box[2:]>0).all()
                           and (box[:2]+box[2:]<=1+1e-6).all())
                except (TypeError,ValueError):
                    valid=False
                if not valid:reason='invalid_bbox'
            if reason:
                excluded.append(dict(annotation_id=annotation_id,gesture=gesture,reason=reason))
                continue
            relative=f'train_val_{gesture}/{annotation_id}.jpg'
            rows.append(dict(sample_id=relative,annotation_id=annotation_id,
                             user_id=user,gesture=gesture,class_id=GESTURES.index(gesture),
                             image_path=relative,source_version=source_version,
                             annotation_bbox=json.dumps(boxes[0])))
    return (pd.DataFrame(rows,columns=['sample_id','annotation_id','user_id','gesture',
                                     'class_id','image_path','source_version','annotation_bbox']),
            pd.DataFrame(excluded,columns=['annotation_id','gesture','reason']))


def split_subjects(frame, seed=42):
    """One fixed group split; never search seeds to improve validation/test scores."""
    required={'sample_id','user_id','class_id','gesture'}
    if required-set(frame):
        raise ValueError('Incomplete source manifest')
    if frame.sample_id.isna().any() or not frame.sample_id.is_unique:
        raise ValueError('Duplicate or missing sample_id')
    if frame.user_id.isna().any() or frame.user_id.astype(str).str.strip().eq('').any():
        raise ValueError('Missing user_id')
    expected=set(range(len(GESTURES)))
    if set(frame.class_id)!=expected:
        raise ValueError('Source is missing a class')
    for c,g in enumerate(GESTURES):
        if not frame.loc[frame.class_id.eq(c),'gesture'].eq(g).all():
            raise ValueError('Invalid class mapping')
    result=frame.sort_values('sample_id').reset_index(drop=True).copy()
    subjects=np.array(sorted(result.user_id.unique()))
    train,held=next(GroupShuffleSplit(n_splits=1,train_size=.7,random_state=seed)
                    .split(subjects,groups=subjects))
    val,test=next(GroupShuffleSplit(n_splits=1,train_size=.5,random_state=seed)
                  .split(subjects[held],groups=subjects[held]))
    assignments={**dict.fromkeys(subjects[train],'train'),
                 **dict.fromkeys(subjects[held][val],'validation'),
                 **dict.fromkeys(subjects[held][test],'test')}
    result['split']=result.user_id.map(assignments)
    validate_subject_splits(result)
    for split in ['train','validation','test']:
        if set(result.loc[result.split.eq(split),'class_id'])!=expected:
            raise ValueError(f'Split {split} is missing a class; do not publish this cohort')
    return result


def audit_cross_split_duplicates(frame, image_root, max_distance=3):
    """Conservative 64-bit dHash candidates; matching hashes do not prove identity.

    Four 16-bit blocks guarantee a candidate with <=3 changed bits shares a
    block. This is a narrow image-similarity audit, not identity recognition.
    """
    if not 0<=max_distance<=3:
        raise ValueError('dHash audit supports distances from zero to three')
    root=Path(image_root).resolve();buckets=defaultdict(list);seen=[];pairs=[]
    for row in frame.sort_values('sample_id').itertuples(index=False):
        path=(root/row.image_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Image path escapes source directory')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            pixels=np.asarray(ImageOps.exif_transpose(image).convert('L')
                              .resize((9,8),Image.Resampling.LANCZOS))
        bits=pixels[:,1:]>pixels[:,:-1]
        dhash=int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(),'big')
        keys=[(block,(dhash>>(16*block))&65535) for block in range(4)]
        candidates=set(i for key in keys for i in buckets[key])
        for i in sorted(candidates):
            other,other_hash,other_digest=seen[i]
            distance=(dhash^other_hash).bit_count()
            if row.split!=other.split and distance<=max_distance:
                pairs.append(dict(sample_id_a=other.sample_id,sample_id_b=row.sample_id,
                                  split_a=other.split,split_b=row.split,dhash_distance=distance,
                                  match='exact_bytes' if digest==other_digest else 'dhash_candidate'))
        index=len(seen);seen.append((row,dhash,digest))
        for key in keys:buckets[key].append(index)
    return pd.DataFrame(pairs,columns=['sample_id_a','sample_id_b','split_a','split_b',
                                       'dhash_distance','match'])


def prepare_hagrid_source(archive_path, output_root, source_version, expected_sha256,
                          legacy_manifest=None, seed=42):
    """Verify and extract a six-class full-frame source cohort without detector use.

    Cross-split dHash candidates are conservatively excluded on both sides,
    without asserting that every candidate is a true duplicate. All exclusions
    and the sampling/split rule are recorded before model training.
    """
    archive_path=Path(archive_path);output_root=Path(output_root)
    if output_root.exists():
        raise ValueError('Source output exists; refusing to overwrite')
    digest=sha256(archive_path)
    if digest!=expected_sha256:
        raise ValueError('Source archive hash mismatch')
    stage=output_root.with_name(output_root.name+'.staging')
    if stage.exists():
        raise ValueError('Source staging exists; inspect before retrying')
    stage.mkdir(parents=True)
    metadata=stage/'metadata';metadata.mkdir()
    annotation_dir=metadata/'annotations';annotation_dir.mkdir()
    legacy_ids=set()
    if legacy_manifest is not None:
        legacy_ids=set(pd.read_csv(legacy_manifest,usecols=['sample_id']).sample_id)
    legacy_users=set();matched_legacy=set()
    with zipfile.ZipFile(archive_path) as archive:
        members={info.filename:info for info in archive.infolist()}
        prefixes=set(name[:-len('ann_train_val/fist.json')] for name in members
                     if name.endswith('ann_train_val/fist.json'))
        if len(prefixes)!=1:
            raise ValueError('Expected exactly one HaGRID annotation directory')
        prefix=prefixes.pop()
        image_members={}
        for name in members:
            parts=name.split('/')
            if (name.startswith(prefix) and len(parts)>=2 and name.endswith('.jpg')
                    and parts[-2] in {'train_val_'+g for g in GESTURES}):
                relative='/'.join(parts[-2:])
                if relative in image_members:
                    raise ValueError('Ambiguous source image in archive')
                image_members[relative]=name
        for gesture in GESTURES:
            data=archive.read(prefix+f'ann_train_val/{gesture}.json')
            (annotation_dir/(gesture+'.json')).write_bytes(data)
            if legacy_ids:
                for annotation_id,item in json.loads(data).items():
                    legacy_id=f'train_val_{gesture}/{annotation_id}.jpg'
                    if legacy_id in legacy_ids and item.get('user_id'):
                        matched_legacy.add(legacy_id);legacy_users.add(item['user_id'])
        frame,excluded=read_annotations(annotation_dir,source_version)
        available=frame.image_path.isin(image_members)
        unavailable=int((~available).sum())
        frame=frame.loc[available].copy()
        frame=split_subjects(frame,seed)
        if legacy_ids:
            frame['subject_seen_in_legacy']=frame.user_id.isin(legacy_users)
        widths=[];heights=[];hashes=[]
        for index,row in enumerate(frame.itertuples(index=False),1):
            path=stage/row.image_path;path.parent.mkdir(parents=True,exist_ok=True)
            data=archive.read(image_members[row.image_path])
            path.write_bytes(data);hashes.append(hashlib.sha256(data).hexdigest())
            with Image.open(path) as image:
                image.load()
                image=ImageOps.exif_transpose(image)
                widths.append(image.width);heights.append(image.height)
            if index%5000==0:
                print(f'Source images verified: {index}/{len(frame)}',flush=True)
        frame['width']=widths;frame['height']=heights;frame['image_sha256']=hashes
    print(f'Auditing cross-split image similarity on {len(frame)} source images',flush=True)
    pairs=audit_cross_split_duplicates(frame,stage)
    removed=set(pairs.sample_id_a)|set(pairs.sample_id_b)
    duplicate_exclusions=frame.loc[frame.sample_id.isin(removed)].copy()
    duplicate_exclusions['reason']='cross_split_similarity_candidate_conservative_exclusion'
    frame=frame.loc[~frame.sample_id.isin(removed)].copy()
    validate_subject_splits(frame)
    for split in ['train','validation','test']:
        if set(frame.loc[frame.split.eq(split),'class_id'])!=set(range(6)):
            raise ValueError(f'Split {split} lost a class during duplicate audit')
    # Keep excluded bytes out of the published source cohort; audit IDs remain.
    for path in duplicate_exclusions.image_path:
        (stage/path).unlink()
    frame.sort_values('sample_id').to_csv(metadata/'manifest.csv',index=False)
    excluded.to_csv(metadata/'annotation_exclusions.csv',index=False)
    pairs.to_csv(metadata/'cross_split_similarity.csv',index=False)
    duplicate_exclusions.to_csv(metadata/'similarity_exclusions.csv',index=False)
    report=dict(source_version=source_version,source_archive_sha256=digest,
                image_scope='uncropped_source_images',split_protocol='subject_disjoint',
                seed=seed,target_subject_ratios=[.7,.15,.15],
                counts=dict(accepted=len(frame),annotation_excluded=len(excluded),
                            annotation_without_available_image=unavailable,
                            similarity_excluded=len(removed)),
                split_counts=frame.split.value_counts().to_dict(),
                split_subject_counts=frame.groupby('split').user_id.nunique().to_dict(),
                class_split_counts=frame.groupby(['split','gesture']).size().unstack(fill_value=0).to_dict(),
                similarity_policy='64-bit dHash distance <= 3 across splits; exclude both sides; candidates may include false positives',
                similarity_limit='Does not rule out all near duplicates, shared scenes or unannotated people',
                legacy=dict(samples=len(legacy_ids),matched=len(matched_legacy),
                            matched_users=len(legacy_users),
                            test_subjects_seen_in_legacy=int(frame.loc[frame.split.eq('test') & frame.user_id.isin(legacy_users),'user_id'].nunique())
                            if legacy_ids else None),
                artifact_sha256={path.name:sha256(path) for path in metadata.glob('*.csv')})
    (metadata/'source_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    os.rename(stage,output_root)
    return frame,report
