"""Explicit deployment runtime, separate from immutable training preprocessing."""
from dataclasses import replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import warnings

from handgesture.preprocessing import PreprocessingConfig

PROFILES=('checkpoint','shared-python314')


def installed_versions():
    return {name:version(name) for name in
            ['mediapipe','scikit-learn','numpy','joblib','torch','torchvision',
             'opencv-contrib-python','Pillow','pandas','threadpoolctl']}


def select_runtime_config(training,profile,versions,python_version):
    if profile=='checkpoint':
        if versions['mediapipe']!=training.detector_runtime_version:
            raise ValueError('Checkpoint runtime differs; select --runtime-profile shared-python314 '
                             'for the separately checked Python 3.14 deployment')
        return training
    if (profile!='shared-python314' or tuple(python_version)!=(3,14)
            or versions['mediapipe']!='1.1.0' or versions['scikit-learn']!='1.9.1'):
        raise ValueError('This runtime is not supported by the shared-python314 profile; '
                         'expected Python 3.14, MediaPipe 1.1.0 and scikit-learn 1.9.1')
    # Only runtime identity changes. Geometry, detector bytes and thresholds remain locked.
    return replace(training,detector_runtime_version=versions['mediapipe'])


def configure_vision_process():
    if sys.platform.startswith('linux'):
        import resource
        if resource.getrlimit(resource.RLIMIT_RTTIME)[1]==0:
            raise RuntimeError('Realtime hard limit is already zero; start a fresh Python process '
                               'and configure vision before importing MediaPipe/sounddevice')
        # MediaPipe imports sounddevice, which initializes PortAudio/PipeWire even
        # for vision. On Arch its RT portal may clamp RLIMIT_RTTIME to zero and
        # kill the native detector. This setting affects this process only.
        os.environ['DISABLE_RTKIT']='1'
        fontdir=os.environ.get('QT_QPA_FONTDIR')
        if not fontdir or not Path(fontdir).is_dir():
            for candidate in ['/usr/share/fonts/TTF','/usr/share/fonts/noto',
                              '/usr/share/fonts/truetype/dejavu']:
                if Path(candidate).is_dir():
                    os.environ['QT_QPA_FONTDIR']=candidate
                    break


def check_native_result(completed):
    if completed.returncode:
        code=completed.returncode
        reason=signal.Signals(-code).name if code<0 else f'exit {code}'
        raise RuntimeError(f'MediaPipe native probe failed ({reason}): '
                           f'{completed.stderr.strip()[-2000:]}')
    try:
        result=json.loads(completed.stdout)
        if result['status']!='ok' or result['blank_status']!='no_hand':
            raise ValueError('Unexpected blank-frame result')
    except (ValueError,KeyError,TypeError) as exc:
        raise RuntimeError('MediaPipe native probe returned invalid output') from exc
    return result


def probe_detector(config,model_path,timeout=30):
    from dataclasses import asdict
    env=os.environ.copy();env['DISABLE_RTKIT']='1'
    try:
        completed=subprocess.run([sys.executable,'-m','handgesture.webcam_runtime',
            '--probe',json.dumps(asdict(config)),'--detector',str(Path(model_path).resolve())],
            cwd=Path(__file__).resolve().parents[1],env=env,capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'MediaPipe native probe timed out after {timeout}s') from exc
    result=check_native_result(completed)
    if result.get('preprocessing_fingerprint')!=config.fingerprint:
        raise RuntimeError('MediaPipe native probe used a different preprocessing fingerprint')
    result['stderr']=completed.stderr.strip()
    return result


def validate_sklearn_inference(predictor):
    """Check inference math against persisted statistics, without fitting anything.

    This validates finite 63-feature deployment inputs, not training compatibility
    or equivalence of new detector landmarks to those from the original runtime.
    """
    import numpy as np
    values=np.vstack([np.zeros((1,63)),np.ones((1,63)),-np.ones((1,63)),
                      np.random.default_rng(42).uniform(-1,1,(64,63))])
    if predictor.kind=='rf':
        forest=predictor.model
        if not np.array_equal(forest.classes_,np.arange(6)) or forest.n_features_in_!=63:
            raise ValueError('RF deployment class order or feature count differs')
        reference=np.zeros((len(values),6));x=values.astype(np.float32)
        for estimator in forest.estimators_:
            tree=estimator.tree_;nodes=np.zeros(len(x),dtype=int)
            for _ in range(tree.max_depth+1):
                active=np.flatnonzero(tree.children_left[nodes]!=-1)
                if not len(active):break
                current=nodes[active]
                left=x[active,tree.feature[current]]<=tree.threshold[current]
                nodes[active]=np.where(left,tree.children_left[current],tree.children_right[current])
            leaf=tree.value[nodes,0,:]
            if leaf.shape!=(len(x),6) or not np.isfinite(leaf).all() or (leaf.sum(axis=1)<=0).any():
                raise ValueError('RF deployment has invalid persisted leaf values')
            reference+=leaf/leaf.sum(axis=1,keepdims=True)
        reference/=len(forest.estimators_)
        actual=forest.predict_proba(values)
        if not np.allclose(reference,actual,rtol=1e-12,atol=1e-12):
            raise ValueError('RF inference differs from persisted tree traversal')
        check='probabilities vs persisted tree traversal'
    elif predictor.kind=='mlp':
        scaler=predictor.scaler
        if (scaler.n_features_in_!=63 or not scaler.with_mean or not scaler.with_std
                or not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all()
                or (scaler.scale_<=0).any()):
            raise ValueError('MLP scaler has unsupported persisted statistics')
        reference=(values-scaler.mean_)/scaler.scale_
        if not np.allclose(reference,scaler.transform(values),rtol=1e-12,atol=1e-12):
            raise ValueError('MLP scaler inference differs from persisted mean/scale')
        check='standardization vs persisted mean/scale'
    else:
        return {'status':'not_applicable','reason':'CNN has no sklearn estimator'}
    return {'status':'passed','check':check,'probe_count':len(values),
            'scope':'finite feature inference only; not a cross-runtime accuracy claim'}


def load_webcam_predictor(folder,training,profile):
    from sklearn.exceptions import InconsistentVersionWarning
    from handgesture.models import GesturePredictor
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',InconsistentVersionWarning)
        predictor=GesturePredictor(folder,training)
    versions=[]
    for entry in caught:
        message=entry.message
        if not isinstance(message,InconsistentVersionWarning):
            warnings.warn_explicit(message,entry.category,entry.filename,entry.lineno)
            continue
        if (profile!='shared-python314' or message.original_sklearn_version!='1.6.1'
                or message.current_sklearn_version!='1.9.1'
                or message.estimator_name not in {'RandomForestClassifier','DecisionTreeClassifier','StandardScaler'}):
            raise ValueError(f'Unsupported sklearn checkpoint version: {message}')
        record={'estimator':message.estimator_name,'training_version':message.original_sklearn_version,
                'runtime_version':message.current_sklearn_version}
        if record not in versions:versions.append(record)
    audit={'version_migrations':versions,'checks':validate_sklearn_inference(predictor)}
    return predictor,audit


def _probe(config,detector):
    configure_vision_process()
    import numpy as np
    from handgesture.preprocessing import HandPreprocessor
    before=None
    if sys.platform.startswith('linux'):
        import resource
        before=resource.getrlimit(resource.RLIMIT_RTTIME)
    with HandPreprocessor(config,detector,'VIDEO') as processor:
        blank=processor.process(np.zeros((256,256,3),dtype=np.uint8),0)
    after=resource.getrlimit(resource.RLIMIT_RTTIME) if before is not None else None
    if before!=after:raise RuntimeError('Native import changed realtime process limits')
    return {'status':'ok','blank_status':blank.status,'preprocessing_fingerprint':config.fingerprint,
            'realtime_limit_before':before,'realtime_limit_after':after}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',required=True)
    parser.add_argument('--detector',required=True)
    args=parser.parse_args()
    print(json.dumps(_probe(PreprocessingConfig(**json.loads(args.probe)),args.detector)))
