#!/usr/bin/env python3
"""Watch the resumed kernel and run verification/reporting without training locally."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_python_path(path):
    # Resolving a venv's bin/python symlink selects the base interpreter and
    # silently drops its site-packages (including the locked MediaPipe runtime).
    entrypoint = Path(path).absolute()
    if not entrypoint.is_file():
        raise ValueError('CPU runtime interpreter does not exist')
    return entrypoint


def find_export_files(list_page):
    required = {'repair_results.zip', 'repair_export.json'}
    wanted = required | {'environment.freeze.txt', 'execution.log', 'progress.json'}
    found = {}; token = None
    while True:
        response = list_page(token)
        for item in response.files or []:
            if item.file_name in wanted:
                found[item.file_name] = item
        # The copied ROI directory can contain 30,000 outputs. The root export
        # files are sufficient; never enumerate all those unrelated images.
        if required.issubset(found):
            return found
        token = response.next_page_token
        if not token:
            raise ValueError('Missing full export: ' + ', '.join(sorted(required-set(found))))


def download_export(api, kernel, downloads):
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    downloads = Path(downloads); downloads.mkdir(parents=True, exist_ok=True)
    owner, slug = kernel.split('/')
    request_type = KaggleApi.kernels_output.__globals__['ApiListKernelSessionOutputRequest']
    with api.build_kaggle_client() as client:
        def list_page(token):
            request = request_type(); request.user_name = owner; request.kernel_slug = slug
            api._set_paging(request, 20, token)
            for attempt in range(6):
                try:
                    return client.kernels.kernels_api_client.list_kernel_session_output(request)
                except requests.HTTPError as exc:
                    if exc.response is None or exc.response.status_code != 429 or attempt == 5:
                        raise
                    time.sleep(min(30, 2**attempt))
        files = find_export_files(list_page)
    for name, item in files.items():
        target = downloads/name
        if target.exists():
            continue  # The manifest/archive verifier checks existing bytes below.
        with requests.get(item.url, stream=True, timeout=(30, 300)) as response:
            if response.status_code != 200:
                raise ValueError(f'Cannot download {name}: HTTP {response.status_code}')
            temporary = target.with_suffix(target.suffix+'.part')
            with temporary.open('wb') as stream:
                for chunk in response.iter_content(1024*1024):
                    if chunk: stream.write(chunk)
            temporary.replace(target)


def process(args):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from scripts.fetch_kaggle_v2 import kernel_state, extract_archive
    from scripts.fetch_repair_experiment import validate_export
    from handgesture.runtime import run_logged, atomic_json
    api = KaggleApi(); api.authenticate()
    if kernel_state(api.kernels_status(args.kernel)) != 'COMPLETE':
        raise ValueError('The full resumed kernel is not complete')
    downloads = args.work / 'full_downloads'
    download_export(api, args.kernel, downloads)
    exported = json.loads((downloads / 'repair_export.json').read_text())
    expected = json.loads((ROOT/'results_v2/revision_20261025/training_input_verification.json').read_text())
    validate_export(exported, digest(downloads/'repair_results.zip'), expected['sha256'])
    experiment = args.work / 'full_experiment'
    extract_archive(downloads/'repair_results.zip', experiment)
    report = ROOT/'reports/final/bao_cao_chinh_sua.md'
    original = json.loads((args.work/'watch_start.json').read_text())
    command = [str(args.cpu_python), '-B', str(ROOT/'scripts/complete_report_results.py'),
               '--experiment', str(experiment), '--work', str(args.work/'verified_full'),
               '--figures', str(ROOT/'reports/final/figures_results_20261028')]
    # Generate a preview first. Applying the Markdown requires visual review of
    # the measured figures, not merely a successful background process exit.
    if digest(report) != original['report_sha256']:
        atomic_json(args.work/'report_changed.json', dict(note='Report changed while Kaggle ran; generate a preview without overwriting it.'))
    run_logged(command, args.work/'verification_reporting.log', time.monotonic()+7200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', default='thanhmay2406/gesture-grouped-resume-20261028')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--cpu-python', type=Path, required=True)
    parser.add_argument('--process', action='store_true')
    args = parser.parse_args()
    args.work = args.work.resolve(); args.cpu_python = runtime_python_path(args.cpu_python)
    if args.process:
        process(args); return
    from scripts.watch_kaggle_v2 import monitor, BoundedKaggleAPI, LogStreamer
    from handgesture.runtime import atomic_json, run_logged, utc_now
    args.work.mkdir(parents=True, exist_ok=True)
    start_record = args.work/'watch_start.json'
    if start_record.exists():
        raise ValueError('Existing watcher record; inspect before restarting')
    atomic_json(start_record, dict(started_at_utc=utc_now(), kernel=args.kernel,
                report_sha256=digest(ROOT/'reports/final/bao_cao_chinh_sua.md')))
    def complete():
        run_logged([sys.executable, '-B', str(Path(__file__).resolve()), '--process',
                    '--kernel', args.kernel, '--work', str(args.work),
                    '--cpu-python', str(args.cpu_python)], args.work/'retrieval_reporting.log',
                   time.monotonic()+10800)
    streamer = LogStreamer([sys.executable, '-B', '-u', str(ROOT/'scripts/watch_kaggle_v2.py'),
                            '--kernel', args.kernel, '--stream-log'], args.work/'live_training.log', timeout_seconds=50)
    result = monitor(BoundedKaggleAPI(), args.kernel, args.work/'watcher_state.json', complete,
                     poll_seconds=60, timeout_seconds=43200, streamer=streamer)
    print('Report completion watcher:', result, flush=True)
    if result != 'ready':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
