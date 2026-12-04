#!/usr/bin/env python3
"""Recognize six gestures on CPU; use only v2 models with matching preprocessing."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import torch
from threadpoolctl import threadpool_limits
from handgesture.preprocessing import PreprocessingConfig,HandPreprocessor
from handgesture.live import run_stream,DISPLAY_MODES,DecisionFilter
from handgesture.data import write_json
from handgesture.training import environment
from handgesture.benchmark import validate_deployment
from handgesture.webcam_runtime import (PROFILES,installed_versions,select_runtime_config,
    configure_vision_process,probe_detector,load_webcam_predictor)
from dataclasses import asdict

DEFAULT_CHECKPOINT_DIR=Path('results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run/full_experiment/seed_42/final')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['rf','mlp','cnn'])
    parser.add_argument('--mode',choices=DISPLAY_MODES,default='count',
                        help='Display counting or rock-paper-scissors; press m to switch')
    parser.add_argument('--checkpoint-dir',type=Path,default=DEFAULT_CHECKPOINT_DIR,
                        help='Verified subject-wise revision checkpoint bundle (seed 42; first predeclared seed)')
    parser.add_argument('--runtime-profile',choices=PROFILES,default='checkpoint',
                        help='Use shared-python314 for the separately checked local CPU runtime')
    parser.add_argument('--deployment',type=Path)
    parser.add_argument('--detector',type=Path,default=Path('assets/mediapipe/hand_landmarker.task'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--width',type=int,default=640);parser.add_argument('--height',type=int,default=480)
    parser.add_argument('--threshold',type=float,default=.7);parser.add_argument('--window',type=int,default=7)
    parser.add_argument('--votes',type=int,default=5);parser.add_argument('--frames',type=int)
    parser.add_argument('--warmup',type=int,default=30);parser.add_argument('--headless',action='store_true')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    # Validate run_stream's preconditions before transferring resource ownership.
    try:
        if args.warmup<0 or (args.frames is not None and args.frames<1):
            raise ValueError('Invalid frame count')
        DecisionFilter(args.threshold,args.window,args.votes)
    except ValueError as exc:
        parser.error(str(exc))
    model=args.model
    if model is None:
        if args.deployment is None:parser.error('Use --model until a completed benchmark selects --deployment')
        deployment=json.loads(args.deployment.read_text());model=deployment.get('model')
        if not deployment.get('target_met') or model not in ['rf','mlp','cnn']:
            parser.error('Deployment report has no eligible model')
    folder=args.checkpoint_dir
    if not (folder/'model_config.json').exists():folder=folder/model
    if args.deployment is not None:
        validate_deployment(json.loads(args.deployment.read_text()),folder)
    config=json.loads((folder/'model_config.json').read_text())
    if config['model']!=model:parser.error('Checkpoint model does not match --model')
    if config.get('smoke_test'):parser.error('Smoke checkpoint cannot be used as a final webcam model')
    if 'preprocessing_fingerprint' not in config:parser.error('Legacy checkpoint has unverified preprocessing; train v2 first')
    training=PreprocessingConfig(**config['preprocessing'])
    training.assert_matches(config['preprocessing_fingerprint'])
    versions=installed_versions()
    try:
        processing=select_runtime_config(training,args.runtime_profile,versions,sys.version_info[:2])
    except ValueError as exc:
        parser.error(str(exc))
    if args.deployment is not None and processing.fingerprint!=training.fingerprint:
        parser.error('Deployment benchmark uses a different runtime; use --model for this deployment profile')
    output=args.output_dir or Path('results_v2/webcam')/time.strftime('%Y%m%d-%H%M%S')
    if output.exists() and any(output.iterdir()):parser.error('Output directory is not empty')
    output.mkdir(parents=True,exist_ok=True)
    protocol={'environment':environment('cpu'),'camera':args.camera,
             'requested_resolution':[args.width,args.height],'model_config':config,
             'display_mode_initial':args.mode,'mode_switch_key':'m',
             'runtime_profile':args.runtime_profile,'runtime_preprocessing':asdict(processing),
             'training_preprocessing_fingerprint':training.fingerprint,
             'runtime_preprocessing_fingerprint':processing.fingerprint,
             'scope':'live camera timing, no labeled accuracy evaluation; no video saved',
             'compatibility_scope':'deployment runtime only; does not reproduce training accuracy',
             'status':'starting'}
    write_json(output/'protocol.json',protocol)
    processor=None;camera=None;stream_owns_resources=False
    try:
        configure_vision_process()
        protocol['vision_process']={'DISABLE_RTKIT':os.environ.get('DISABLE_RTKIT')}
        protocol['native_probe']=probe_detector(processing,args.detector)
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            predictor,audit=load_webcam_predictor(folder,training,args.runtime_profile)
            protocol['estimator_compatibility']=audit
            write_json(output/'protocol.json',protocol)
            # Native preflight and model checks finish before camera access.
            processor=HandPreprocessor(processing,args.detector,'VIDEO')
            camera=cv2.VideoCapture(args.camera)
            if not camera.isOpened():
                raise RuntimeError(f'Cannot open camera {args.camera}; close Camera/Snapshot or other camera apps and check device access')
            camera.set(cv2.CAP_PROP_FRAME_WIDTH,args.width);camera.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
            stream_owns_resources=True
            result=run_stream(camera,processor,predictor,output,args.warmup,args.frames,not args.headless,
                              args.threshold,args.window,args.votes,display_mode=args.mode)
        protocol['status']='complete' if result['complete'] else 'incomplete'
        write_json(output/'protocol.json',protocol)
        print(json.dumps(result,indent=2))
        if not result['complete']:parser.exit(2,'Camera session did not complete; inspect summary.json\n')
    except Exception as exc:
        protocol['status']='error';protocol['error']=f'{type(exc).__name__}: {exc}'
        write_json(output/'protocol.json',protocol)
        parser.exit(2,protocol['error']+'\n')
    finally:
        if not stream_owns_resources:
            if camera is not None:camera.release()
            if processor is not None:processor.close()

if __name__=='__main__':main()
