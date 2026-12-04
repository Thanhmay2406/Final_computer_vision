import importlib.util
from pathlib import Path

SCRIPT=Path.cwd()/'scripts/resume_report_experiment.py'

def module():
    spec=importlib.util.spec_from_file_location('resume_report',SCRIPT)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def test_resume_copies_only_completed_matching_runs(tmp_path):
    mod=module(); old=tmp_path/'old'; new=tmp_path/'new'
    good=old/'seed_42/runs/rf';good.mkdir(parents=True);(good/'run.json').write_text('{}')
    partial=old/'seed_44/candidates/gap';partial.mkdir(parents=True);(partial/'model.pt').write_bytes(b'incomplete')
    record={'model':'rf','config':{'architecture':'rf'},'protocol':{'seed':42,'manifest_sha256':'locked','smoke_test':False,'preprocessing_fingerprint':'prep'}}
    copied=mod.recover_runs(old,new,'locked','prep',read_run=lambda folder:record)
    assert copied==['seed_42/runs/rf']
    assert (new/'seed_42/runs/rf/run.json').exists()
    assert not (new/'seed_44/candidates/gap').exists()

def test_resume_rejects_mismatched_protocol(tmp_path):
    import pytest
    mod=module();old=tmp_path/'old';folder=old/'seed_42/runs/rf';folder.mkdir(parents=True);(folder/'run.json').write_text('{}')
    bad={'model':'rf','config':{'architecture':'rf'},'protocol':{'seed':42,'manifest_sha256':'other','smoke_test':False,'preprocessing_fingerprint':'prep'}}
    with pytest.raises(ValueError,match='protocol'):
        mod.recover_runs(old,tmp_path/'new','locked','prep',read_run=lambda folder:bad)

def test_export_manifest_ends_with_a_json_newline(tmp_path):
    import ast,json
    mod=module()
    verification=tmp_path/'verification.json'
    verification.write_text(json.dumps({'sha256':'a'*64,'member_sha256':{}}))
    lock=tmp_path/'lock.json';lock.write_text(json.dumps({'archive_name':'registered_runs.bin','archive_sha256':'b'*64,'member_sha256':{},'run_directories':[]}))
    out=mod.build_resume(tmp_path/'submission','owner/new','owner/old',verification,recovery_dataset='owner/recovery',recovery_lock=lock)
    tree=ast.parse((out/'repair_program.py').read_text())
    exports=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
             and isinstance(n.func,ast.Attribute) and n.func.attr=='write_text'
             and isinstance(n.func.value,ast.Call)
             and any(isinstance(a,ast.Constant) and a.value=='/kaggle/working/repair_export.json' for a in n.func.value.args)]
    assert len(exports)==1
    assert exports[0].args[0].right.value=='\n'

def test_locked_recovery_rejects_corruption_before_extract(tmp_path):
    import hashlib,zipfile,pytest
    mod=module();archive=tmp_path/'registered_runs.bin'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('seed_42/runs/rf/run.json','{}')
    lock={'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
          'member_sha256':{'seed_42/runs/rf/run.json':hashlib.sha256(b'{}').hexdigest()}}
    mod.extract_locked_recovery(archive,lock,tmp_path/'good')
    assert (tmp_path/'good/seed_42/runs/rf/run.json').read_text()=='{}'
    archive.write_bytes(archive.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='archive hash'):
        mod.extract_locked_recovery(archive,lock,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()

def test_locked_recovery_rejects_incomplete_members(tmp_path):
    import hashlib,zipfile,pytest
    mod=module();archive=tmp_path/'registered_runs.bin'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('run.json','{}')
    lock={'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'member_sha256':{'missing.json':'0'*64}}
    with pytest.raises(ValueError,match='members'):
        mod.extract_locked_recovery(archive,lock,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()

def test_bundle_resume_checks_recovery_before_staging_data(tmp_path):
    import json
    mod=module();verification=tmp_path/'v.json';verification.write_text(json.dumps({'sha256':'a'*64,'member_sha256':{}}))
    lock=tmp_path/'lock.json';lock.write_text(json.dumps({'archive_sha256':'b'*64,'archive_name':'registered_runs.bin','member_sha256':{},'run_directories':[]}))
    out=mod.build_resume(tmp_path/'new','owner/new','owner/old',verification,
                         recovery_dataset='owner/recovery',recovery_lock=lock)
    code=(out/'repair_program.py').read_text()
    metadata=json.loads((out/'kernel-metadata.json').read_text())
    assert metadata['kernel_sources']==[]
    assert 'owner/recovery' in metadata['dataset_sources']
    assert code.index("with stage('recover_registered_runs')") < code.index("with stage('stage_locked_data_locally')")
    assert "Path('/kaggle/input').rglob" not in code

def test_binary_training_input_avoids_per_image_cloud_copy(tmp_path):
    import json,ast
    mod=module();verification=tmp_path/'v.json';verification.write_text(json.dumps({'sha256':'a'*64,'member_sha256':{}}))
    lock=tmp_path/'lock.json';lock.write_text(json.dumps({'archive_sha256':'b'*64,'archive_name':'runs.bin','member_sha256':{},'run_directories':[],'training_archive_name':'training.bin'}))
    out=mod.build_resume(tmp_path/'new','owner/new','owner/old',verification,recovery_dataset='owner/recovery',recovery_lock=lock)
    code=(out/'repair_program.py').read_text();ast.parse(code)
    assert 'shutil.copytree(data_root' not in code
    assert "training_archive=find_input(TRAINING_ARCHIVE_NAME)" in code
    assert "if sha256(training_archive)!=EXPECTED_DATA_SHA256" in code
    assert code.index("with stage('recover_registered_runs')")<code.index('shutil.copyfile(training_archive,local_archive)')

def test_missing_recovery_input_stops_before_data_staging(tmp_path):
    import ast,json,pytest
    from contextlib import nullcontext
    from handgesture.cloud_input import find_input_files
    mod=module();verification=tmp_path/'v.json';verification.write_text(json.dumps({'sha256':'a'*64,'member_sha256':{}}))
    lock=tmp_path/'lock.json';lock.write_text(json.dumps({'archive_sha256':'b'*64,'archive_name':'missing.bin','member_sha256':{},'run_directories':[]}))
    out=mod.build_resume(tmp_path/'new','owner/new','owner/old',verification,recovery_dataset='owner/recovery',recovery_lock=lock)
    tree=ast.parse((out/'repair_program.py').read_text())
    namespace={'find_input_files':lambda root,name:find_input_files(tmp_path/'empty_input',name),
               'stage':lambda name:nullcontext(),'RECOVERY_LOCK':{'archive_name':'missing.bin'}}
    resolver=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='find_input')
    exec(compile(ast.Module(body=[resolver],type_ignores=[]),'generated-resolver','exec'),namespace)
    stage=next(n for n in tree.body if isinstance(n,ast.With) and isinstance(n.items[0].context_expr,ast.Call)
               and isinstance(n.items[0].context_expr.func,ast.Name) and n.items[0].context_expr.func.id=='stage'
               and n.items[0].context_expr.args[0].value=='recover_registered_runs')
    with pytest.raises(ValueError,match='Need one input missing.bin, found 0'):
        exec(compile(ast.Module(body=[stage],type_ignores=[]),'generated-recovery','exec'),namespace)
