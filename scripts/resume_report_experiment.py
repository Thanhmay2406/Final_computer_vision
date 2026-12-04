#!/usr/bin/env python3
"""Resume only verified completed runs from a previous Kaggle output.

Builds a separate private notebook; never changes the registered training protocol.
Partial runs are ignored and retrained from their registered seed, not warm-started.
"""
from pathlib import Path
import argparse
import inspect
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def recover_runs(source, destination, manifest_sha256, preprocessing_fingerprint, read_run=None):
    import shutil
    from pathlib import Path
    if read_run is None:
        from handgesture.training import read_run
    source, destination = Path(source), Path(destination)
    recovered = []
    for seed in (42, 43, 44):
        for kind, architecture in [('rf', 'rf'), ('mlp', 'mlp'), ('cnn', 'gap'),
                                   ('cnn', 'spatial'), ('cnn', 'mobilenet_v3_small')]:
            relative = Path(f'seed_{seed}') / ('candidates' if kind == 'cnn' else 'runs') / architecture
            folder = source / relative
            if not (folder / 'run.json').is_file():
                continue
            record = read_run(folder)
            protocol = record['protocol']
            if (protocol['seed'] != seed or protocol['manifest_sha256'] != manifest_sha256
                    or protocol['smoke_test'] is not False
                    or protocol['preprocessing_fingerprint'] != preprocessing_fingerprint
                    or record['model'] != kind or record['config']['architecture'] != architecture):
                raise ValueError(f'Recovered run protocol mismatch: {relative}')
            target = destination / relative
            if target.exists():
                raise ValueError(f'Refusing to overwrite recovered run: {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folder, target)
            read_run(target)
            recovered.append(relative.as_posix())
    return recovered


def extract_locked_recovery(archive_path, lock, destination):
    import hashlib
    import zipfile
    from pathlib import Path
    archive_path, destination = Path(archive_path), Path(destination)
    def digest_file(path):
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                value.update(block)
        return value.hexdigest()
    if digest_file(archive_path) != lock['archive_sha256']:
        raise ValueError('Recovery archive hash mismatch')
    if destination.exists():
        raise ValueError('Refusing to overwrite recovery destination')
    with zipfile.ZipFile(archive_path) as archive:
        members = [info.filename for info in archive.infolist()]
        if len(members) != len(set(members)) or set(members) != set(lock['member_sha256']):
            raise ValueError('Recovery archive members differ from lock')
        for name, expected in lock['member_sha256'].items():
            if not (destination/name).resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe recovery archive member')
            value = hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    value.update(block)
            if value.hexdigest() != expected:
                raise ValueError(f'Recovery member hash mismatch: {name}')
        archive.extractall(destination)
    return destination


def package_recovery(source, output, data_root):
    import hashlib
    import zipfile
    import tempfile
    import pandas as pd
    from handgesture.training import read_run
    from handgesture.data import load_dataset
    from handgesture.preprocessing import sha256
    source, output, data_root = Path(source), Path(output), Path(data_root)
    if output.exists():
        raise ValueError('Use a new recovery bundle folder')
    frame, preparation = load_dataset(data_root, verify_images=False)
    manifest_hash = sha256(data_root/'metadata/manifest.csv')
    truth = frame.loc[frame.split.eq('validation')].set_index('sample_id').class_id
    output.mkdir(parents=True)
    archive_path = output/'registered_runs_12.bin'
    # A binary extension preserves the archive as one Kaggle dataset resource;
    # .zip inputs are automatically expanded by Kaggle and lose their archive hash.
    with tempfile.TemporaryDirectory(prefix='gesture-recovery-package-') as temporary:
        staged = Path(temporary)/'runs'
        recovered = recover_runs(source, staged, manifest_hash, preparation['preprocessing_fingerprint'])
        if len(recovered) != 12:
            raise ValueError(f'Need the 12 registered completed runs, found {len(recovered)}')
        members = {}
        with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for relative in recovered:
                folder = staged/relative
                record = read_run(folder)
                predictions = pd.read_csv(folder/'validation_predictions.csv')
                if (set(predictions.sample_id) != set(truth.index)
                        or predictions.y_true.tolist() != truth.loc[predictions.sample_id].tolist()):
                    raise ValueError('Recovery validation truth differs from locked manifest')
                for path in sorted(folder.iterdir()):
                    if not path.is_file():
                        raise ValueError('Unexpected subdirectory in a registered run')
                    name = path.relative_to(staged).as_posix()
                    members[name] = sha256(path)
                    archive.write(path, name)
    lock = dict(archive_name=archive_path.name, archive_sha256=sha256(archive_path),
                member_sha256=members, run_directories=recovered,
                manifest_sha256=manifest_hash, preprocessing_fingerprint=preparation['preprocessing_fingerprint'])
    (output/'recovery_lock.json').write_text(json.dumps(lock, indent=2)+'\n')
    return lock


def build_resume(folder, kernel, previous_kernel, verification_path, recovery_dataset=None, recovery_lock=None):
    from scripts.submit_repair_experiment import build_submission
    from scripts.submit_kaggle_v2 import build_submission as build_runtime
    if not recovery_dataset or not recovery_lock:
        raise ValueError('An explicit locked recovery dataset is required; kernel output discovery is disabled')
    lock = json.loads(Path(recovery_lock).read_text())
    verification = json.loads(Path(verification_path).read_text())
    dataset = 'thanhmay2406/hand-gesture-subject-repair-20261025'
    assets = 'thanhmay2406/hand-gesture-v2-runtime-assets-20261015'
    folder = Path(folder)
    if folder.exists():
        raise ValueError('Use a new submission folder')
    build_submission(folder, kernel, dataset, verification['sha256'],
                     evaluate_test=True, data_file_hashes=verification['member_sha256'])
    program = (folder/'repair_program.py').read_text()
    injection = 'RECOVERY_LOCK = ' + repr(lock) + '\n' + inspect.getsource(extract_locked_recovery) + '\n' + inspect.getsource(recover_runs) + """
import shutil,json,os
from handgesture.training import read_run
from handgesture.data import load_dataset
from handgesture.runtime import require_cuda
with stage('resume_cuda_preflight'):
    require_cuda()
with stage('recover_registered_runs'):
    # find_input_files follows Kaggle input symlinks; there is no rglob inference.
    archive=find_input(RECOVERY_LOCK['archive_name'])
    previous=extract_locked_recovery(archive,RECOVERY_LOCK,root/'recovery_input')
    preparation=json.loads((data_root/'metadata/preparation_report.json').read_text())
    if (sha256(data_root/'metadata/manifest.csv')!=RECOVERY_LOCK['manifest_sha256']
            or preparation['preprocessing_fingerprint']!=RECOVERY_LOCK['preprocessing_fingerprint']):
        raise ValueError('Recovery dataset differs from registered training input')
    recovered=recover_runs(previous,root/'experiment',RECOVERY_LOCK['manifest_sha256'],
                           RECOVERY_LOCK['preprocessing_fingerprint'])
    expected=[f'seed_{s}/{group}/{a}' for s in [42,43,44]
              for group,a in [('runs','rf'),('runs','mlp'),('candidates','gap'),
                              ('candidates','spatial'),('candidates','mobilenet_v3_small')]
              if s!=44 or group=='runs']
    if set(recovered)!=set(expected) or sorted(recovered)!=sorted(RECOVERY_LOCK['run_directories']):
        raise ValueError('Need exactly the 12 registered full runs; no implicit restart')
    (root/'recovery.json').write_text(json.dumps({'recovered':recovered,'archive_sha256':RECOVERY_LOCK['archive_sha256']},indent=2))
    print('Recovered verified runs:',recovered,flush=True)
with stage('stage_locked_data_locally'):
    local_data=root/'local_derived_data'
    # Emit genuine file-count milestones so slow Kaggle input I/O is observable.
    count=[0]
    def copy_verified_file(src,dst):
        result=shutil.copyfile(src,dst)
        count[0]+=1
        if count[0]%2000==0:progress(stage='stage_locked_data_locally',completed=count[0],status='running')
        return result
    shutil.copytree(data_root,local_data,copy_function=copy_verified_file)
    data_root=local_data
    frame,preparation=load_dataset(data_root)
"""
    injection = 'from handgesture.preprocessing import sha256\n' + injection
    program = program.replace("arguments=['run_repair_training.py'", injection+"\narguments=['run_repair_training.py'",1)
    start = program.index('if not SMOKE_TEST:\n')
    end = program.index('sys.argv=list(arguments)\nif SMOKE_TEST:',start)
    program = program[:start]+program[end:]
    if lock.get('training_archive_name'):
        # Read one immutable archive instead of fetching 29,778 separate FUSE files.
        metadata_resolver = """training_archive=find_input(TRAINING_ARCHIVE_NAME)
    if sha256(training_archive)!=EXPECTED_DATA_SHA256:
        raise ValueError('Binary training archive hash mismatch')
    binary_root=root/'locked_training_input'
    with zipfile.ZipFile(training_archive) as archive:
        for name,digest in EXPECTED_DATA_FILES.items():
            if not (binary_root/name).resolve().is_relative_to(binary_root.resolve()):
                raise ValueError('Unsafe training archive member')
            archive.extract(name,binary_root)
            if sha256(binary_root/name)!=digest:raise ValueError('Training metadata hash mismatch')
    data_root=binary_root/'derived_data'
    source_manifest=binary_root/'source_manifest.csv'
    input_mode='locked_binary_archive_sha256'"""
        program = program.replace("with stage('verify_repair_input'):",
            'TRAINING_ARCHIVE_NAME = '+repr(lock['training_archive_name'])+"\nwith stage('verify_repair_input'):",1)
        program = program.replace("data_root,source_manifest,input_mode=resolve_cloud_input('/kaggle/input',root,EXPECTED_DATA_SHA256,EXPECTED_DATA_FILES)",metadata_resolver,1)
        stage_start=program.index("with stage('stage_locked_data_locally'):")
        stage_end=program.index("\narguments=['run_repair_training.py'",stage_start)
        binary_staging="""with stage('stage_locked_data_locally'):
    local_archive=root/'locked_training_input.bin'
    shutil.copyfile(training_archive,local_archive)
    if sha256(local_archive)!=EXPECTED_DATA_SHA256:
        raise ValueError('Local binary training archive hash mismatch')
    with zipfile.ZipFile(local_archive) as archive:
        members=archive.infolist()
        for index,info in enumerate(members,1):
            if not (binary_root/info.filename).resolve().is_relative_to(binary_root.resolve()):
                raise ValueError('Unsafe training archive member')
            archive.extract(info,binary_root)
            if index%2000==0:progress(stage='stage_locked_data_locally',completed=index,total=len(members),status='running')
    frame,preparation=load_dataset(data_root)
"""
        program=program[:stage_start]+binary_staging+program[stage_end:]
    (folder/'repair_program.py').write_text(program)
    build_runtime(folder,kernel,program_override=program,
                  dataset_sources=[dataset,assets,recovery_dataset],deadline_seconds=42600)
    # The locked binary dataset replaces the inaccessible prior kernel mount.
    metadata_path=folder/'kernel-metadata.json'
    metadata=json.loads(metadata_path.read_text());metadata['kernel_sources']=[]
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--kernel', required=True)
    parser.add_argument('--previous-kernel', default='thanhmay2406/gesture-grouped-three-seed-20261025')
    parser.add_argument('--verification', type=Path,
                        default=Path('results_v2/revision_20261025/training_input_verification.json'))
    parser.add_argument('--recovery-dataset', required=True)
    parser.add_argument('--recovery-lock', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    folder = build_resume(args.folder, args.kernel, args.previous_kernel, args.verification,
                          args.recovery_dataset, args.recovery_lock)
    if args.submit:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from datetime import datetime, timezone
        api = KaggleApi(); api.authenticate()
        result = api.kernels_push(str(folder), timeout='43200', acc='nvidiaTeslaT4')
        if getattr(result, 'error', None):
            raise RuntimeError(result.error)
        record = dict(kernel=args.kernel, previous_kernel=args.previous_kernel,
                      version_number=getattr(result, 'version_number', None),
                      url=getattr(result, 'url', None),
                      submitted_at_utc=datetime.now(timezone.utc).isoformat())
        (folder / 'submission.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record, indent=2))
    else:
        print(folder)


if __name__ == '__main__':
    main()
