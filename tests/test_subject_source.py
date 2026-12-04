"""Source annotations must determine eligibility and person-disjoint splits."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.subject_source import read_annotations, split_subjects, audit_cross_split_duplicates, prepare_hagrid_source


def test_annotations_keep_only_single_annotated_hand_and_known_person(tmp_path):
    annotations={
        'valid':{'bboxes':[[.1,.2,.3,.4]],'labels':['fist'],'user_id':'p1'},
        'two-hands':{'bboxes':[[.1,.2,.3,.4],[.5,.2,.2,.3]],'labels':['fist','no_gesture'],'user_id':'p2'},
        'missing-person':{'bboxes':[[.1,.2,.3,.4]],'labels':['fist']},
        'wrong-label':{'bboxes':[[.1,.2,.3,.4]],'labels':['one'],'user_id':'p3'},
        'bad-box':{'bboxes':[[.9,.2,.4,.4]],'labels':['fist'],'user_id':'p4'},
    }
    (tmp_path/'fist.json').write_text(json.dumps(annotations))
    frame,excluded=read_annotations(tmp_path,'sample-v1',gestures=['fist'])
    assert frame[['sample_id','user_id','image_path','source_version']].to_dict('records')==[
        {'sample_id':'train_val_fist/valid.jpg','user_id':'p1',
         'image_path':'train_val_fist/valid.jpg','source_version':'sample-v1'}]
    assert dict(zip(excluded.annotation_id,excluded.reason))=={
        'two-hands':'not_single_target_hand','missing-person':'missing_user_id',
        'wrong-label':'not_single_target_hand','bad-box':'invalid_bbox'}


def test_source_annotation_id_cannot_escape_image_directory(tmp_path):
    (tmp_path/'fist.json').write_text(json.dumps({
        '../escape':{'bboxes':[[.1,.2,.3,.4]],'labels':['fist'],'user_id':'p1'}}))
    with pytest.raises(ValueError,match='annotation ID'):
        read_annotations(tmp_path,'sample-v1',gestures=['fist'])


def grouped_rows():
    return pd.DataFrame([
        dict(sample_id=f'p{p}-{g}',user_id=f'p{p:03d}',gesture=g,class_id=c)
        for p in range(60) for c,g in enumerate(['fist','one','peace','three','four','palm'])])


def test_group_split_is_disjoint_reproducible_and_keeps_all_classes():
    rows=grouped_rows()
    split=split_subjects(rows)
    reordered=split_subjects(rows.sample(frac=1,random_state=77))
    assert split.set_index('sample_id').split.to_dict()==reordered.set_index('sample_id').split.to_dict()
    assert split.groupby('user_id').split.nunique().max()==1
    assert split.groupby('split').class_id.nunique().to_dict()=={'test':6,'train':6,'validation':6}
    assert split.groupby('split').user_id.nunique().to_dict()=={'test':9,'train':42,'validation':9}


def test_group_split_fails_instead_of_publishing_a_missing_class():
    rows=grouped_rows()
    rows=rows[~rows.class_id.eq(5)]
    with pytest.raises(ValueError,match='class'):
        split_subjects(rows)


def test_missing_subject_and_duplicate_sample_ids_are_rejected():
    rows=grouped_rows();rows.loc[0,'user_id']=None
    with pytest.raises(ValueError,match='user_id'):
        split_subjects(rows)
    rows=grouped_rows();rows.loc[0,'sample_id']=rows.loc[1,'sample_id']
    with pytest.raises(ValueError,match='sample_id'):
        split_subjects(rows)


def test_duplicate_audit_reports_cross_split_exact_and_near_matches(tmp_path):
    import numpy as np
    from PIL import Image
    random=np.random.default_rng(7)
    pixels=random.integers(0,256,(40,60,3),dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path/'a.png')
    Image.fromarray(pixels).save(tmp_path/'b.png')
    Image.fromarray(pixels).save(tmp_path/'same-split.png')
    Image.fromarray(np.minimum(pixels.astype(int)+1,255).astype('uint8')).save(tmp_path/'near.png')
    Image.fromarray(random.integers(0,256,(40,60,3),dtype=np.uint8)).save(tmp_path/'different.png')
    rows=pd.DataFrame([dict(sample_id=n,image_path=n+'.png',split=s) for n,s in [
        ('a','train'),('b','test'),('same-split','train'),('near','validation'),('different','test')]])
    pairs=audit_cross_split_duplicates(rows,tmp_path)
    actual={frozenset([r.sample_id_a,r.sample_id_b]):r.match for r in pairs.itertuples()}
    assert actual[frozenset(['a','b'])]=='exact_bytes'
    assert actual[frozenset(['a','near'])]=='dhash_candidate'
    assert frozenset(['a','same-split']) not in actual
    assert not any('different' in pair for pair in actual)


@pytest.mark.parametrize('image_subdir',['','hagrid_120k/'])
def test_source_archive_uses_available_images_and_never_crops_to_annotation(tmp_path,image_subdir):
    import hashlib
    import io
    import zipfile
    import numpy as np
    from PIL import Image
    random=np.random.default_rng(123)
    archive=tmp_path/'source.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for c,g in enumerate(['fist','one','peace','three','four','palm']):
            annotations={}
            for p in range(60):
                name=f'p{p:03d}-{g}'
                annotations[name]=dict(bboxes=[[.2,.2,.3,.3]],labels=[g],user_id=f'p{p:03d}')
                image=Image.fromarray(random.integers(0,256,(30,50,3),dtype=np.uint8))
                buf=io.BytesIO();image.save(buf,format='JPEG')
                z.writestr(f'sample/{image_subdir}train_val_{g}/{name}.jpg',buf.getvalue())
            annotations['not-in-archive']=dict(bboxes=[[.2,.2,.3,.3]],labels=[g],user_id='p999')
            z.writestr(f'sample/ann_train_val/{g}.json',json.dumps(annotations))
    expected=hashlib.sha256(archive.read_bytes()).hexdigest()
    out=tmp_path/'output'
    frame,report=prepare_hagrid_source(archive,out,'test-source',expected)
    assert len(frame)==360
    assert frame.width.eq(50).all() and frame.height.eq(30).all()
    assert report['image_scope']=='uncropped_source_images'
    assert report['counts']['annotation_without_available_image']==6
    assert report['source_archive_sha256']==expected
    assert (out/'metadata/source_report.json').is_file()
    assert frame.groupby('user_id').split.nunique().max()==1
    with pytest.raises(ValueError,match='overwrite|exists'):
        prepare_hagrid_source(archive,out,'test-source',expected)
    with pytest.raises(ValueError,match='hash'):
        prepare_hagrid_source(archive,tmp_path/'bad','test-source','0'*64)
