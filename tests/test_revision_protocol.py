"""Protocol decisions must use validation and require complete comparisons."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.revision import select_padding, choose_cnn_across_seeds, checkpoint_identity, validate_final_matches_runs


def test_padding_selection_uses_macro_coverage_and_smaller_padding_on_ties():
    rows=[]
    for padding,counts in [(0,[5,5,5,5,5,5]),(.25,[9,9,9,9,9,9]),(.5,[9,9,9,9,9,9])]:
        for c,count in enumerate(counts):
            rows.append(dict(padding=padding,class_id=c,source=10,accepted=count))
    assert select_padding(pd.DataFrame(rows))==.25
    with pytest.raises(ValueError,match='class|complete'):
        select_padding(pd.DataFrame(rows[:-1]))


def cnn_records():
    records=[]
    for seed in [42,43,44]:
        for architecture,score,loss in [('gap',.8,.4),('spatial',.9,.3),('mobilenet_v3_small',.9,.2)]:
            records.append(dict(model='cnn',config={'architecture':architecture},
                protocol={'seed':seed,'manifest_sha256':'same','preprocessing_fingerprint':'same',
                          'smoke_test':False,'validation_sample_ids':['v1','v2']},
                validation_metrics={'macro_f1':score},validation_loss=loss,directory=f'{seed}/{architecture}'))
    return records


def test_cnn_selection_uses_mean_validation_and_requires_complete_seed_matrix():
    records=cnn_records()
    result=choose_cnn_across_seeds(records)
    assert result['selected_architecture']=='mobilenet_v3_small'
    assert result['seeds']==[42,43,44]
    with pytest.raises(ValueError,match='complete|matrix'):
        choose_cnn_across_seeds(records[:-1])
    records=cnn_records();records[0]['protocol']['manifest_sha256']='another'
    with pytest.raises(ValueError,match='protocol'):
        choose_cnn_across_seeds(records)


def test_checkpoint_lock_survives_relocation_of_identical_checkpoints():
    records=cnn_records()
    for r in records:r['artifact_sha256']={'model.pt':str(r['protocol']['seed'])+r['config']['architecture']}
    before=checkpoint_identity(records)
    for r in records:r['directory']='/some/new/path/'+r['directory']
    assert checkpoint_identity(records)==before
    records[0]['artifact_sha256']['model.pt']='different-weights'
    assert checkpoint_identity(records)!=before


def test_final_reuse_rejects_another_seed_and_another_checkpoint():
    from copy import deepcopy
    registered={m:dict(config={'model':m,'seed':43},protocol={'seed':43,'manifest_sha256':'same'},
                       artifact_sha256={'model.bin':m+'-registered'}) for m in ['rf','mlp','cnn']}
    verified={m:{'metrics':deepcopy(r)} for m,r in registered.items()}
    validate_final_matches_runs(verified,registered)
    wrong=deepcopy(verified);wrong['rf']['metrics']['protocol']['seed']=42
    with pytest.raises(ValueError,match='seed|protocol|registered'):
        validate_final_matches_runs(wrong,registered)
    wrong=deepcopy(verified);wrong['cnn']['metrics']['artifact_sha256']['model.bin']='other'
    with pytest.raises(ValueError,match='checkpoint|registered'):
        validate_final_matches_runs(wrong,registered)
