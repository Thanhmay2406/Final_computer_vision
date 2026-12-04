"""Local comparison must consume saved outputs without dataset/model loading."""
from pathlib import Path

import pytest

from test_result_outputs import fixture_result, support

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('working_dir', ['', 'notebooks/kaggle_v2'])
def test_resolve_local_results_from_kernel_directory(tmp_path, working_dir):
    mod = support()
    local = tmp_path/'project'
    (local/'results').mkdir(parents=True)
    cwd = local/working_dir
    cwd.mkdir(parents=True, exist_ok=True)
    dirs, output_root, results_root = mod.resolve_comparison_paths(
        start=cwd, kaggle_input=tmp_path/'missing-kaggle-input')
    assert dirs == {name: local/'results'/name for name in mod.MODEL_ORDER}
    assert results_root == local/'results'
    assert output_root == local/'results'


def test_explicit_comparison_paths_take_precedence(tmp_path):
    mod = support()
    (tmp_path/'results').mkdir()
    custom = tmp_path/'custom-results'
    explicit = {name: tmp_path/'attached'/name for name in mod.MODEL_ORDER}
    dirs, output_root, _ = mod.resolve_comparison_paths(results_root=custom, start=tmp_path)
    assert dirs == {name: custom/name for name in mod.MODEL_ORDER}
    assert output_root == custom
    dirs, output_root, _ = mod.resolve_comparison_paths(
        result_dirs=explicit, results_root=custom, output_root=tmp_path/'output', start=tmp_path)
    assert dirs == explicit and output_root == tmp_path/'output'


def test_explicit_dirs_without_project_use_cwd_results(tmp_path):
    mod = support()
    explicit = {name: tmp_path/'attached'/name for name in mod.MODEL_ORDER}
    dirs, output_root, results_root = mod.resolve_comparison_paths(
        result_dirs=explicit, start=tmp_path, kaggle_input=tmp_path/'absent')
    assert dirs == explicit and output_root == tmp_path/'results'
    assert results_root is None


def test_manual_external_dirs_do_not_select_kaggle_output_merely_because_it_exists(tmp_path):
    mod = support()
    attached = {name: tmp_path/'external'/name for name in mod.MODEL_ORDER}
    kaggle_input = tmp_path/'kaggle/input'
    kaggle_input.mkdir(parents=True)
    dirs, output_root, _ = mod.resolve_comparison_paths(
        result_dirs=attached, start=tmp_path, kaggle_input=kaggle_input,
        kaggle_output=tmp_path/'kaggle/working/hand_gesture')
    assert dirs == attached
    assert output_root == tmp_path/'results'


def test_kaggle_fallback_excludes_archive(tmp_path):
    mod = support()
    source = tmp_path/'kaggle/input'
    for name in mod.MODEL_ORDER:
        fixture_result(source/'dataset'/name, name, tmp_path/'data')
    fixture_result(source/'dataset/archive/old_cnn', 'cnn', tmp_path/'data')
    dirs, output_root, local_root = mod.resolve_comparison_paths(
        start=tmp_path, kaggle_input=source, kaggle_output=tmp_path/'kaggle/working/hand_gesture')
    assert dirs == {name: source/'dataset'/name for name in mod.MODEL_ORDER}
    assert output_root == tmp_path/'kaggle/working/hand_gesture'
    assert local_root is None


def test_benchmark_missing_dataset_fails_without_writing_reports(tmp_path):
    mod = support()
    dirs = {name: tmp_path/'inputs'/name for name in mod.MODEL_ORDER}
    for name, folder in dirs.items():
        fixture_result(folder, name, tmp_path/'images')
    with pytest.raises(ValueError, match='DATA_ROOT'):
        mod.run_comparison(dirs, tmp_path/'output', run_benchmark=True, data_root=tmp_path/'missing')
    assert not (tmp_path/'output').exists()


def test_missing_local_model_does_not_select_archived_run(tmp_path):
    mod = support()
    for name in ['rf', 'mlp']:
        fixture_result(tmp_path/'results'/name, name, tmp_path/'images')
    fixture_result(tmp_path/'results/archive/old_cnn', 'cnn', tmp_path/'images')
    dirs, output_root, _ = mod.resolve_comparison_paths(start=tmp_path)
    assert dirs['cnn'] == tmp_path/'results/cnn'
    with pytest.raises(FileNotFoundError):
        mod.run_comparison(dirs, output_root/'comparison')
    assert not (output_root/'comparison').exists()
