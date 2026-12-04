"""Timing source images must include detection failures without stale predictions."""
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.models import GesturePredictor
from handgesture.preprocessing import HandPreprocessor,PreprocessingConfig
from handgesture.benchmark import time_source_frames


def test_source_timing_keeps_failures_without_reusing_previous_prediction():
    points=np.zeros((21,3));points[:,0]=np.linspace(.2,.8,21);points[:,1]=np.linspace(.2,.8,21)
    processor=HandPreprocessor(PreprocessingConfig('test',detector_input_padding=0),
                              detector=lambda image,t:points if image.max() else None)
    predictor=GesturePredictor.__new__(GesturePredictor);predictor.kind='rf'
    predictor.model=RandomForestClassifier(n_estimators=2,random_state=42).fit(np.zeros((6,63)),np.arange(6))
    rows=time_source_frames(predictor,processor,[
        {'sample_id':'hand','image':np.full((30,50,3),128,dtype=np.uint8)},
        {'sample_id':'absent','image':np.zeros((30,50,3),dtype=np.uint8)}],warmup=1)
    assert [r['status'] for r in rows]==['ok','no_hand']
    assert rows[0]['y_pred'] in range(6) and rows[1]['y_pred'] is None
    assert all(r['latency_ms']>=0 for r in rows)
