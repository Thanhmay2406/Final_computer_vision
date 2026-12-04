"""Cloud exports must match the locked full-data archive and verified bytes."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fetch_repair_experiment import validate_export


def test_retrieval_rejects_wrong_data_corruption_and_smoke_exports():
    manifest={'archive_sha256':'a'*64,'source_data_sha256':'b'*64,
              'smoke_test':False,'test_evaluated':True}
    validate_export(manifest,'a'*64,'b'*64)
    with pytest.raises(ValueError,match='hash'):
        validate_export(manifest,'c'*64,'b'*64)
    with pytest.raises(ValueError,match='source|data'):
        validate_export(manifest,'a'*64,'c'*64)
    with pytest.raises(ValueError,match='smoke|full'):
        validate_export({**manifest,'smoke_test':True},'a'*64,'b'*64)
    with pytest.raises(ValueError,match='test'):
        validate_export({**manifest,'test_evaluated':False},'a'*64,'b'*64)
