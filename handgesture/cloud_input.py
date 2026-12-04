"""Resolve original or Kaggle-expanded inputs without weakening data locks."""
from pathlib import Path
import os
import zipfile

from handgesture.preprocessing import sha256


def find_input_files(input_root,filename):
    matches=set();visited=set()
    for parent,dirs,files in os.walk(input_root,followlinks=True):
        actual=Path(parent).resolve()
        if actual in visited:
            dirs[:]=[];continue
        visited.add(actual)
        dirs[:]=[name for name in dirs if name not in {'images','hagrid_120k'}]
        if filename in files:matches.add((Path(parent)/filename).resolve())
    return sorted(matches)


def resolve_cloud_input(input_root,work_root,archive_sha256,expected_files):
    work_root=Path(work_root).resolve()
    archives=find_input_files(input_root,'derived_data.zip')
    if archives:
        if len(archives)!=1:raise ValueError('Ambiguous input archives')
        if sha256(archives[0])!=archive_sha256:raise ValueError('Input archive hash mismatch')
        with zipfile.ZipFile(archives[0]) as archive:
            for name in archive.namelist():
                if not (work_root/name).resolve().is_relative_to(work_root):
                    raise ValueError('Unsafe input archive member')
            archive.extractall(work_root)
        return work_root/'derived_data',work_root/'source_manifest.csv','archive_sha256'
    sources=find_input_files(input_root,'source_manifest.csv')
    if len(sources)!=1:raise ValueError('Need exactly one expanded source manifest')
    if not {'source_manifest.csv','derived_data/metadata/manifest.csv'}.issubset(expected_files):
        raise ValueError('Expanded dataset needs locked member hashes')
    root=sources[0].parent
    for name,digest in expected_files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path)!=digest:
            raise ValueError(f'Expanded input member hash mismatch: {name}')
    # load_dataset validates every ROI against the now-locked image manifest.
    return root/'derived_data',sources[0],'locked_members_and_image_manifest'
