"""Kaggle may expand uploaded ZIPs; both layouts must retain integrity checks."""
from pathlib import Path
import hashlib
import sys
import zipfile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handgesture.cloud_input import resolve_cloud_input


def test_unpacked_dataset_uses_locked_members_and_rejects_changed_metadata(tmp_path):
    mount=tmp_path/'input/dataset';mount.mkdir(parents=True)
    (mount/'source_manifest.csv').write_text('locked source')
    (mount/'derived_data/metadata').mkdir(parents=True)
    manifest=mount/'derived_data/metadata/manifest.csv';manifest.write_text('locked ROI hashes')
    locks={str(p.relative_to(mount)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in [mount/'source_manifest.csv',manifest]}
    data,source,mode=resolve_cloud_input(tmp_path/'input',tmp_path/'work','a'*64,locks)
    assert data==mount/'derived_data' and source==mount/'source_manifest.csv'
    assert mode=='locked_members_and_image_manifest'
    manifest.write_text('changed')
    with pytest.raises(ValueError,match='hash'):
        resolve_cloud_input(tmp_path/'input',tmp_path/'work','a'*64,locks)


def test_original_archive_layout_checks_archive_hash_before_extracting(tmp_path):
    mount=tmp_path/'input/dataset';mount.mkdir(parents=True)
    p=mount/'derived_data.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('source_manifest.csv','source')
        z.writestr('derived_data/metadata/manifest.csv','manifest')
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    data,source,mode=resolve_cloud_input(tmp_path/'input',tmp_path/'work',digest,{})
    assert source.read_text()=='source' and (data/'metadata/manifest.csv').read_text()=='manifest'
    assert mode=='archive_sha256'
    with pytest.raises(ValueError,match='hash'):
        resolve_cloud_input(tmp_path/'input',tmp_path/'wrong','a'*64,{})
