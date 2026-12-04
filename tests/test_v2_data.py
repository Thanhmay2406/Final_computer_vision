"""Derived datasets must retain splits and account for every rejected source row."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
from handgesture.preprocessing import HandPreprocessor,PreprocessingConfig
from handgesture.data import prepare_dataset,load_dataset


def subject_source(tmp_path):
    source=tmp_path/'source';(source/'metadata').mkdir(parents=True)
    rows=[]
    for si,split in enumerate(['train','validation','test']):
        for c,g in enumerate(['fist','one','peace','three','four','palm']):
            name=f'{split}-{g}.png'
            Image.new('RGB',(40,25),(c+1,si+1,0)).save(source/name)
            rows.append(dict(sample_id=name,class_id=c,gesture=g,split=split,
                             image_path=name,user_id=f'person-{si}',
                             source_version='fixture-full-frame-v1'))
    Image.new('RGB',(40,25)).save(source/'rejected.png')
    rows.append(dict(sample_id='rejected',class_id=0,gesture='fist',split='test',
                     image_path='rejected.png',user_id='person-2',source_version='fixture-full-frame-v1'))
    pd.DataFrame(rows).to_csv(source/'metadata/manifest.csv',index=False)
    return source,rows


def test_subject_metadata_survives_accepted_and_rejected_records(tmp_path):
    source,_=subject_source(tmp_path)
    points=np.zeros((21,3));points[:,0]=np.linspace(.2,.8,21);points[:,1]=np.linspace(.2,.8,21)
    processor=HandPreprocessor(PreprocessingConfig('test'),detector=lambda im,t: points if im.max() else None)
    frame,report=prepare_dataset(source,tmp_path/'out',processor=processor)
    assert frame.user_id.nunique()==3
    assert set(frame.source_version)=={'fixture-full-frame-v1'}
    rejected=pd.read_csv(tmp_path/'out/metadata/rejections.csv')
    assert rejected[['sample_id','user_id','source_version']].to_dict('records')==[
        {'sample_id':'rejected','user_id':'person-2','source_version':'fixture-full-frame-v1'}]
    assert report['split_protocol']=='subject_disjoint'
    assert not any('not subject-wise' in x for x in report['limits'])


def test_source_subject_overlap_is_rejected_before_detector_runs(tmp_path):
    import pytest
    source,rows=subject_source(tmp_path)
    rows[-1]['user_id']='person-0'
    pd.DataFrame(rows).to_csv(source/'metadata/manifest.csv',index=False)
    def unexpected_detector(im,t):
        raise AssertionError('Invalid split must fail before detector inference')
    processor=HandPreprocessor(PreprocessingConfig('test'),detector=unexpected_detector)
    with pytest.raises(ValueError,match='subject|user_id'):
        prepare_dataset(source,tmp_path/'out',processor=processor)


def test_missing_subject_id_is_rejected_in_subject_manifest(tmp_path):
    import pytest
    source,rows=subject_source(tmp_path)
    rows[-1]['user_id']=''
    pd.DataFrame(rows).to_csv(source/'metadata/manifest.csv',index=False)
    processor=HandPreprocessor(PreprocessingConfig('test'),detector=lambda im,t: None)
    with pytest.raises(ValueError,match='subject|user_id'):
        prepare_dataset(source,tmp_path/'out',processor=processor)


def test_explicit_preprocessing_config_must_match_the_processor(tmp_path):
    import pytest
    source,_=subject_source(tmp_path)
    processor=HandPreprocessor(PreprocessingConfig('test',detector_input_padding=0),detector=lambda im,t: None)
    with pytest.raises(ValueError,match='config|fingerprint'):
        prepare_dataset(source,tmp_path/'out',processor=processor,
                        preprocessing_config=PreprocessingConfig('test',detector_input_padding=.5))


def test_derived_data_preserves_ids_splits_and_rejection_log(tmp_path):
    source=tmp_path/'source';source.mkdir();rows=[]
    for split_index,split in enumerate(['train','validation','test']):
        for c,g in enumerate(['fist','one','peace','three','four','palm']):
            name=f'{split}-{g}.png';Image.new('RGB',(30,30),(c+1,split_index,0)).save(source/name)
            rows.append(dict(sample_id=name,class_id=c,gesture=g,split=split,image_path=name))
    Image.new('RGB',(30,30)).save(source/'bad.png')
    rows.append(dict(sample_id='bad',class_id=0,gesture='fist',split='train',image_path='bad.png'))
    (source/'metadata').mkdir();pd.DataFrame(rows).to_csv(source/'metadata/manifest.csv',index=False)
    points=np.zeros((21,3));points[:,0]=np.linspace(.2,.8,21);points[:,1]=np.linspace(.2,.8,21)
    processor=HandPreprocessor(PreprocessingConfig('test'),detector=lambda im,t: points if im.max() else None)
    out=tmp_path/'out';prepare_dataset(source,out,processor=processor)
    frame,report=load_dataset(out)
    assert len(frame)==18 and report['counts']['rejected']==1
    parallel=tmp_path/'parallel'
    prepare_dataset(source,parallel,processor=processor,workers=2)
    again,_=load_dataset(parallel)
    pd.testing.assert_frame_equal(frame,again)
    import shutil
    stage=tmp_path/'resume.staging';shutil.copytree(out,stage)
    with (stage/'progress.jsonl').open('ab') as log:log.write(b'{\"sample_id\":')
    resumed,_=prepare_dataset(source,tmp_path/'resume',processor=processor)
    pd.testing.assert_frame_equal(frame,resumed)
    original=pd.DataFrame(rows).set_index('sample_id')
    assert frame.set_index('sample_id')['split'].equals(original.loc[frame.sample_id,'split'])
    assert pd.read_csv(out/'metadata/rejections.csv').reason.tolist()==['no_hand']
    # Corruption must be detected before training.
    (out/frame.iloc[0].image_path).write_bytes(b'changed')
    import pytest
    with pytest.raises(ValueError,match='hash'):load_dataset(out)


def test_source_image_hash_mismatch_aborts_dataset_build(tmp_path):
    import pytest
    source,rows=subject_source(tmp_path)
    rows[0]['image_sha256']='0'*64
    pd.DataFrame(rows).to_csv(source/'metadata/manifest.csv',index=False)
    processor=HandPreprocessor(PreprocessingConfig('test'),detector=lambda im,t: None)
    with pytest.raises(ValueError,match='Source image hash mismatch'):
        prepare_dataset(source,tmp_path/'out',processor=processor)
