"""A repair submission must be private, gated and use the registered source."""
from pathlib import Path
import ast
import json
import sys

import nbformat

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.submit_repair_experiment import build_submission


def test_repair_submission_is_private_and_runs_validation_only_by_default(tmp_path):
    build_submission(tmp_path,'thanhmay2406/repair-test','thanhmay2406/repair-data','a'*64,smoke=True)
    metadata=json.loads((tmp_path/'kernel-metadata.json').read_text())
    assert metadata['is_private'] is True and metadata['enable_gpu'] is True
    assert metadata['dataset_sources']==['thanhmay2406/repair-data','thanhmay2406/hand-gesture-v2-runtime-assets-20261015']
    notebook=nbformat.read(tmp_path/'experiment.ipynb',4)
    nbformat.validate(notebook)
    code='\n'.join(c.source for c in notebook.cells if c.cell_type=='code')
    ast.parse(code)
    # Execute only generated parameter literals to check the flags actually used.
    tree=ast.parse((tmp_path/'repair_program.py').read_text())
    assignments={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            try:assignments[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    assert assignments['SMOKE_TEST'] is True
    assert assignments['EVALUATE_TEST'] is False
    assert assignments['EXPECTED_DATA_SHA256']=='a'*64
    assert not any(c.outputs for c in notebook.cells if c.cell_type=='code')
