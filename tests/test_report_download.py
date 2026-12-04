"""Do not traverse thousands of copied ROI outputs to retrieve the full export."""
from types import SimpleNamespace
from scripts.watch_report_results import find_export_files

def test_export_listing_stops_when_required_root_files_are_found():
    calls=[]
    def list_page(token):
        calls.append(token)
        assert len(calls)==1,'must not enumerate the copied training images'
        return SimpleNamespace(files=[SimpleNamespace(file_name=n) for n in ['environment.freeze.txt','repair_export.json','repair_results.zip']],next_page_token='thousands-of-images')
    files=find_export_files(list_page)
    assert set(files)=={'environment.freeze.txt','repair_export.json','repair_results.zip'}

def test_export_listing_rejects_missing_archive():
    import pytest
    def list_page(token):return SimpleNamespace(files=[],next_page_token=None)
    with pytest.raises(ValueError,match='Missing full export'):find_export_files(list_page)

def test_cpu_interpreter_preserves_virtual_environment(tmp_path):
    import subprocess,venv
    from pathlib import Path
    from scripts.watch_report_results import runtime_python_path
    runtime=tmp_path/'runtime'
    venv.EnvBuilder(with_pip=False,symlinks=True).create(runtime)
    entrypoint=runtime_python_path(runtime/'bin/python')
    prefix=subprocess.check_output([str(entrypoint),'-c','import sys; print(sys.prefix)'],text=True).strip()
    assert Path(prefix)==runtime
    assert entrypoint==runtime/'bin/python'
