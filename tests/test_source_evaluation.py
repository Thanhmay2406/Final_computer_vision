"""Failed detection stays in source denominators and people are paired in CIs."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.source_evaluation import join_source_predictions, summarize_source, bootstrap_source


def source():
    return pd.DataFrame([
        dict(sample_id='a',user_id='person-A',class_id=0),
        dict(sample_id='b',user_id='person-A',class_id=1),
        dict(sample_id='c',user_id='person-B',class_id=2)])


def test_source_counts_include_detector_failure_and_pair_by_id():
    predictions=pd.DataFrame([dict(sample_id='b',y_true=1,y_pred=0),
                              dict(sample_id='a',y_true=0,y_pred=0)])
    joined=join_source_predictions(source(),['a','b'],{'rf':predictions})
    result=summarize_source(joined)
    assert result['rf']['source_samples']==3
    assert result['rf']['accepted_samples']==2
    assert result['rf']['correct']==1
    assert result['rf']['accuracy_conditional']==.5
    assert result['rf']['success_source']==pytest.approx(1/3)
    assert result['rf']['coverage']==pytest.approx(2/3)
    assert result['rf']['source_recall_by_class']['2']==0
    assert joined.set_index('sample_id').loc['c','pred_rf']==-1


def test_missing_accepted_prediction_or_wrong_truth_is_not_silently_dropped():
    predictions=pd.DataFrame([dict(sample_id='a',y_true=0,y_pred=0)])
    with pytest.raises(ValueError,match='IDs|accepted'):
        join_source_predictions(source(),['a','b'],{'rf':predictions})
    predictions.loc[0,'y_true']=4
    with pytest.raises(ValueError,match='truth'):
        join_source_predictions(source(),['a'],{'rf':predictions})


def test_paired_bootstrap_gives_zero_difference_for_identical_models():
    predictions=pd.DataFrame([dict(sample_id='a',y_true=0,y_pred=0),
                              dict(sample_id='b',y_true=1,y_pred=1)])
    joined=join_source_predictions(source(),['a','b'],{'rf':predictions,'cnn':predictions})
    result=bootstrap_source(joined,n_bootstrap=200,seed=42)
    assert result['resampling_unit']=='user_id'
    assert result['people']==2
    assert result['differences']['cnn_minus_rf']['success_source']=={'lower':0.,'upper':0.}
    assert result['models']['rf']['success_source']=={'lower':0.,'upper':1.}
