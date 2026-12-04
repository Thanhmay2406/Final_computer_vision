#!/usr/bin/env python3
"""Monitor the private repair run, verify downloads and benchmark on local CPU."""
from pathlib import Path
import argparse
import json
import signal
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fetch_kaggle_v2 import kernel_state,extract_archive


def validate_export(manifest,archive_sha256,source_sha256):
    if manifest.get('archive_sha256')!=archive_sha256:
        raise ValueError('Cloud export archive hash mismatch')
    if manifest.get('source_data_sha256')!=source_sha256:
        raise ValueError('Cloud source data differs from locked input')
    if manifest.get('smoke_test') is not False:
        raise ValueError('Need a full export, not smoke results')
    if manifest.get('test_evaluated') is not True:
        raise ValueError('Cloud export has not evaluated test')


def retrieve(base,kernel):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from handgesture.preprocessing import sha256
    from handgesture.training import verify_outputs
    from handgesture.revision import validate_final_matches_runs
    from handgesture.training import read_run
    from handgesture.benchmark import benchmark_repair
    from handgesture.runtime import atomic_json
    api=KaggleApi();api.authenticate()
    if kernel_state(api.kernels_status(kernel))!='COMPLETE':raise ValueError('Kernel is not complete')
    downloads=base/'cloud_downloads';downloads.mkdir(exist_ok=True)
    token=None
    while True:
        _,token=api.kernels_output(kernel,str(downloads),file_pattern=r'^(repair_results\.zip|repair_export\.json)$',
                                   force=False,page_token=token,page_size=1000)
        if not token:break
    exported=json.loads((downloads/'repair_export.json').read_text())
    expected=json.loads((base/'training_input_verification.json').read_text())['sha256']
    validate_export(exported,sha256(downloads/'repair_results.zip'),expected)
    experiment=base/'cloud_experiment'
    if not experiment.exists():extract_archive(downloads/'repair_results.zip',experiment)
    # This re-entry verifies source/seed/checkpoint identity and derives source metrics;
    # existing immutable training runs and classifier predictions are not retrained.
    from handgesture.runtime import run_logged
    run_logged([sys.executable,str(Path(__file__).with_name('run_repair_training.py')),
        '--data-root',str(base/'derived_data'),'--source-manifest',str(base/'source_data/metadata/manifest.csv'),
        '--results-root',str(experiment),'--weights',str(Path(__file__).resolve().parents[1]/'assets/pretrained/mobilenet_v3_small-047dcff4.pth'),
        '--device','cpu','--evaluate-test'],base/'local_reverification.log',time.monotonic()+7200)
    selection=json.loads((experiment/'cross_seed_selection.json').read_text())
    verified={}
    for seed in [42,43,44]:
        root=experiment/f'seed_{seed}'
        rows=verify_outputs(root/'final',base/'derived_data')
        registered={m:read_run(root/'runs'/m) for m in ['rf','mlp']}
        registered['cnn']=read_run(root/'candidates'/selection['selected_architecture'])
        validate_final_matches_runs(rows,registered)
        verified[seed]=rows
    benchmark=base/'cpu_benchmark'
    if benchmark.exists():raise ValueError('CPU benchmark already exists; inspect instead of overwriting')
    benchmark_repair(experiment/'seed_42/final',base/'derived_data',base/'source_data',
                     Path(__file__).resolve().parents[1]/'assets/mediapipe/hand_landmarker.task',benchmark)
    lines=['# Kết quả thực nghiệm sửa chữa đã kiểm chứng','',
           'Ba seed dùng cùng split theo người; CNN được chọn bằng validation trung bình. ',
           'Không so trực tiếp với manual_002 khác dữ liệu và tiền xử lý.','',
           '| Seed | Mô hình | Accuracy có điều kiện | Macro F1 có điều kiện | Tỷ lệ đúng trên nguồn |',
           '|---|---|---:|---:|---:|']
    for seed,rows in verified.items():
        source=json.loads((experiment/f'seed_{seed}/source_test_metrics.json').read_text())
        for model in ['rf','mlp','cnn']:
            metrics=rows[model]['metrics']
            lines.append(f"| {seed} | {model} | {metrics['accuracy']:.6f} | {metrics['macro_f1']:.6f} | {source[model]['success_source']:.6f} |")
    lines+=['',f"CNN đã chọn: {selection['selected_architecture']}.",'',
            'Khoảng tin cậy theo người nằm trong cloud_experiment/seed_42/source_test_bootstrap.json.',
            'Timing CPU nằm trong cpu_benchmark/. Chưa xác nhận Accuracy webcam hoặc độ trễ nhãn ổn định.',
            'Báo cáo DOCX còn cần biên tập và kiểm tra render sau khi đọc kết quả này.','']
    (base/'verified_results.md').write_text('\n'.join(lines))
    atomic_json(base/'retrieval_verification.json',dict(kernel=kernel,verified=True,
                archive_sha256=exported['archive_sha256'],source_data_sha256=expected,
                benchmark_complete=True,docx_revision_complete=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('results_v2/revision_20261025'))
    parser.add_argument('--kernel',default='thanhmay2406/gesture-grouped-three-seed-20261025')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    args.base=args.base.resolve()
    if not args.watch:
        retrieve(args.base,args.kernel);return
    from scripts.watch_kaggle_v2 import monitor,BoundedKaggleAPI,LogStreamer,WatcherInterrupted
    from handgesture.runtime import run_logged
    deadline=time.monotonic()+46800
    def interrupted(signum,frame):raise WatcherInterrupted(signal.Signals(signum).name)
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def complete():
        run_logged([sys.executable,str(Path(__file__).resolve()),'--base',str(args.base),'--kernel',args.kernel],
                   args.base/'retrieval.log',deadline)
    streamer=LogStreamer([sys.executable,'-u',str(Path(__file__).with_name('watch_kaggle_v2.py')),
                          '--kernel',args.kernel,'--stream-log'],args.base/'cloud_stream.log',timeout_seconds=60)
    result=monitor(BoundedKaggleAPI(),args.kernel,args.base/'watcher_state.json',complete,
                   timeout_seconds=max(0,deadline-time.monotonic()),streamer=streamer)
    print('Repair watcher:',result,flush=True)
    if result!='ready':raise SystemExit(1)


if __name__=='__main__':main()
