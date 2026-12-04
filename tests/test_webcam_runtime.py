"""Deployment runtime changes must preserve checkpoint identity and inference semantics."""
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.preprocessing import PreprocessingConfig


def runtime():
    return importlib.import_module('handgesture.webcam_runtime')


def versions():
    return {'mediapipe':'1.1.0','scikit-learn':'1.9.1'}


def test_shared_profile_changes_only_detector_runtime_and_preserves_training_identity():
    original=PreprocessingConfig('detector')
    before=asdict(original)
    actual=runtime().select_runtime_config(original,'shared-python314',versions(),(3,14))
    assert original.detector_runtime_version=='0.10.21' and asdict(original)==before
    assert actual.detector_runtime_version=='1.1.0' and actual.fingerprint!=original.fingerprint
    assert {k:v for k,v in asdict(actual).items() if k!='detector_runtime_version'}=={
        k:v for k,v in before.items() if k!='detector_runtime_version'}
    with pytest.raises(ValueError,match='fingerprint'):
        actual.assert_matches(original.fingerprint)


def test_checkpoint_profile_still_rejects_unmatched_runtime():
    with pytest.raises(ValueError,match='runtime'):
        runtime().select_runtime_config(PreprocessingConfig('test'),'checkpoint',versions(),(3,14))


@pytest.mark.parametrize('changes,python',[
    ({'mediapipe':'1.1.1'},(3,14)),
    ({'scikit-learn':'2.0'},(3,14)),
    ({},(3,13)),
])
def test_shared_profile_rejects_unchecked_environment(changes,python):
    with pytest.raises(ValueError,match='supported'):
        runtime().select_runtime_config(PreprocessingConfig('test'),'shared-python314',
                                         {**versions(),**changes},python)


@pytest.mark.skipif(sys.platform!='linux',reason='PipeWire regression is Linux-only')
def test_vision_import_does_not_lower_process_realtime_limit():
    # Real import in a child: PortAudio/PipeWire can irreversibly lower the hard
    # limit on Arch. A mock import would miss the native initialization regression.
    program='''
import resource
from handgesture.webcam_runtime import configure_vision_process
before=resource.getrlimit(resource.RLIMIT_RTTIME)
configure_vision_process()
import mediapipe
assert resource.getrlimit(resource.RLIMIT_RTTIME)==before
'''
    completed=subprocess.run([sys.executable,'-c',program],capture_output=True,text=True,timeout=20)
    assert completed.returncode==0,completed.stderr


def test_native_probe_reports_sigkill_and_invalid_output_instead_of_starting_camera():
    mod=runtime()
    with pytest.raises(RuntimeError,match='SIGKILL'):
        mod.check_native_result(subprocess.CompletedProcess([], -9,'','native initialization failed'))
    with pytest.raises(RuntimeError,match='probe'):
        mod.check_native_result(subprocess.CompletedProcess([],0,'not-json',''))


def test_rf_compatibility_checks_probabilities_against_tree_arrays():
    from sklearn.ensemble import RandomForestClassifier
    x=np.random.default_rng(1).uniform(-1,1,(60,63));y=np.arange(60)%6
    forest=RandomForestClassifier(n_estimators=3,max_depth=4,random_state=42).fit(x,y)
    predictor=SimpleNamespace(kind='rf',model=forest)
    assert runtime().validate_sklearn_inference(predictor)['status']=='passed'
    forest.predict_proba=lambda values:np.full((len(values),6),1/6)
    with pytest.raises(ValueError,match='RF'):
        runtime().validate_sklearn_inference(predictor)


def test_mlp_compatibility_checks_scaler_against_stored_statistics():
    from sklearn.preprocessing import StandardScaler
    scaler=StandardScaler().fit(np.vstack([np.full(63,10.),np.full(63,14.)]))
    predictor=SimpleNamespace(kind='mlp',scaler=scaler)
    assert runtime().validate_sklearn_inference(predictor)['status']=='passed'
    scaler.transform=lambda values:np.zeros_like(values)
    with pytest.raises(ValueError,match='scaler'):
        runtime().validate_sklearn_inference(predictor)


def rf_checkpoint(folder):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from handgesture.data import MAPPING
    from handgesture.preprocessing import sha256
    folder.mkdir()
    training=PreprocessingConfig('test')
    config={'model':'rf','architecture':'rf','preprocessing':asdict(training),
            'preprocessing_fingerprint':training.fingerprint,'class_mapping':MAPPING}
    model=RandomForestClassifier(n_estimators=2,random_state=1).fit(
        np.random.default_rng(4).uniform(-1,1,(24,63)),np.arange(24)%6)
    joblib.dump(model,folder/'model.joblib')
    (folder/'model_config.json').write_text(json.dumps(config))
    record={'config':config,'artifact_sha256':{name:sha256(folder/name)
            for name in ['model.joblib','model_config.json']}}
    (folder/'metrics.json').write_text(json.dumps(record))
    return training


def test_webcam_loader_keeps_checkpoint_fingerprint_and_rejects_tampering(tmp_path):
    folder=tmp_path/'rf';training=rf_checkpoint(folder)
    predictor,audit=runtime().load_webcam_predictor(folder,training,'shared-python314')
    assert predictor.config['preprocessing_fingerprint']==training.fingerprint
    assert audit['checks']['status']=='passed'
    (folder/'model.joblib').write_bytes(b'changed model')
    with pytest.raises(ValueError,match='hash'):
        runtime().load_webcam_predictor(folder,training,'shared-python314')


def test_cli_native_failure_records_runtime_and_keeps_training_fingerprint(tmp_path):
    root=Path(__file__).resolve().parents[1]
    checkpoint=root/'results_v2/kaggle_full_manual_002/experiment/final/mlp'
    if not checkpoint.exists():pytest.skip('Optional local checkpoint is not distributed in Git')
    out=tmp_path/'session'
    completed=subprocess.run([sys.executable,str(root/'scripts/webcam_demo.py'),
        '--model','mlp','--runtime-profile','shared-python314','--checkpoint-dir',str(checkpoint),
        '--detector',str(tmp_path/'missing.task'),'--output-dir',str(out),'--headless','--frames','1'],
        capture_output=True,text=True,timeout=30)
    assert completed.returncode==2,completed.stderr
    record=json.loads((out/'protocol.json').read_text())
    original=json.loads((checkpoint/'model_config.json').read_text())
    assert record['model_config']==original
    assert record['training_preprocessing_fingerprint']==original['preprocessing_fingerprint']
    assert record['runtime_preprocessing_fingerprint']!=original['preprocessing_fingerprint']
    assert record['status']=='error' and 'probe' in record['error']
    assert not (out/'frames.csv').exists()


def test_webcam_loader_does_not_silence_unapproved_serialization_versions(tmp_path,monkeypatch):
    import joblib
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    folder=tmp_path/'rf';training=rf_checkpoint(folder)
    load=joblib.load
    def unapproved_load(*args,**kwargs):
        warnings.warn(InconsistentVersionWarning(estimator_name='RandomForestClassifier',
            current_sklearn_version='1.9.1',original_sklearn_version='0.1'))
        return load(*args,**kwargs)
    monkeypatch.setattr(joblib,'load',unapproved_load)
    with pytest.raises(ValueError,match='Unsupported sklearn'):
        runtime().load_webcam_predictor(folder,training,'shared-python314')


def test_deployment_benchmark_from_training_runtime_is_not_reused_for_new_runtime(tmp_path):
    root=Path(__file__).resolve().parents[1]
    folder=tmp_path/'rf';training=rf_checkpoint(folder)
    metrics=json.loads((folder/'metrics.json').read_text())
    deployment={'target_met':True,'model':'rf','preprocessing_fingerprint':training.fingerprint,
                'artifact_sha256':metrics['artifact_sha256']}
    path=tmp_path/'deployment.json';path.write_text(json.dumps(deployment))
    out=tmp_path/'session'
    completed=subprocess.run([sys.executable,str(root/'scripts/webcam_demo.py'),
        '--runtime-profile','shared-python314','--checkpoint-dir',str(folder),
        '--deployment',str(path),'--output-dir',str(out),'--frames','1','--headless'],
        capture_output=True,text=True,timeout=30)
    assert completed.returncode==2
    assert 'runtime' in completed.stderr.lower() and 'benchmark' in completed.stderr.lower()
    assert not out.exists()


@pytest.mark.skipif(sys.platform!='linux',reason='Linux Qt font layout')
def test_vision_process_uses_system_fonts_when_opencv_font_directory_is_missing(tmp_path,monkeypatch):
    import os
    if not any(Path(p).is_dir() for p in ['/usr/share/fonts/TTF','/usr/share/fonts/noto','/usr/share/fonts/truetype/dejavu']):
        pytest.skip('No standard system font directory')
    monkeypatch.setenv('QT_QPA_FONTDIR',str(tmp_path/'missing-fonts'))
    monkeypatch.delenv('DISABLE_RTKIT',raising=False)
    runtime().configure_vision_process()
    assert Path(os.environ['QT_QPA_FONTDIR']).is_dir()


def test_cli_releases_non_idempotent_detector_once_after_stream(tmp_path,monkeypatch):
    import importlib.util
    from handgesture.preprocessing import HandPreprocessor
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('webcam_cli',root/'scripts/webcam_demo.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    folder=tmp_path/'rf';rf_checkpoint(folder)
    class StrictProcessor(HandPreprocessor):
        closes=0
        def close(self):
            self.closes+=1
            if self.closes>1:raise RuntimeError('Task runner is currently not running')
    processor=StrictProcessor(PreprocessingConfig('test'),detector=lambda im,t:None)
    class Camera:
        closed=False
        def isOpened(self):return True
        def set(self,*args):return True
        def read(self):return True,np.zeros((32,32,3),dtype=np.uint8)
        def release(self):self.closed=True
    camera=Camera()
    monkeypatch.setattr(cli,'installed_versions',lambda:{'mediapipe':'0.10.21'})
    monkeypatch.setattr(cli,'probe_detector',lambda *args:{'status':'ok'})
    monkeypatch.setattr(cli,'HandPreprocessor',lambda *args:processor)
    monkeypatch.setattr(cli.cv2,'VideoCapture',lambda *args:camera)
    monkeypatch.setattr(sys,'argv',['webcam_demo.py','--model','rf','--checkpoint-dir',str(folder),
        '--headless','--warmup','0','--frames','1','--output-dir',str(tmp_path/'session')])
    cli.main()
    assert processor.closes==1 and camera.closed
    assert json.loads((tmp_path/'session/protocol.json').read_text())['status']=='complete'


def test_webcam_default_checkpoint_is_primary_subjectwise_revision():
    import importlib.util
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('webcam_cli',root/'scripts/webcam_demo.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    assert cli.DEFAULT_CHECKPOINT_DIR==Path('results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run/full_experiment/seed_42/final')
