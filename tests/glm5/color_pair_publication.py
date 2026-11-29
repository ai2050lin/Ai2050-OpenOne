"""Prepare private catalog entries for two already captured color-binding cases."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.test_archive_client import save
from deploy.storage_policy import checked_dir


def publication(run_id, snapshot, first, second, artifact, block, index, module='attn'):
    entries = []
    first_id, second_id = (f'{run_id}-{case}' for case in (first, second))
    for identity, partner, case, other in (
            (first_id, second_id, first, second), (second_id, first_id, second, first)):
        entries.append({
            'id': identity, 'partner': partner, 'caseId': case, 'partnerCaseId': other,
            'title': f'档案颜色绑定 · {case}', 'presentation': 'color_pair',
            'visibility': 'private', 'artifact': artifact, 'snapshot': snapshot, 'run': run_id,
            'location': {'layer': block + 1, 'module': module, 'index': index},
        })
    return {'schema': 'workspace_publication.v1', 'archives': entries}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('snapshot')
    parser.add_argument('first')
    parser.add_argument('second')
    parser.add_argument('artifact')
    parser.add_argument('output', type=Path)
    parser.add_argument('--block', type=int, default=29)
    parser.add_argument('--head', type=int, default=10)
    parser.add_argument('--unit', type=int)
    args = parser.parse_args()
    target = args.output.resolve()
    checked_dir(target.parent, 4096, operation='颜色绑定的私有展示目录')
    if target.exists():
        parser.error('output already exists; merge the new entries into an existing catalog explicitly')
    index,module = (args.head,'attn') if args.unit is None else (args.unit,'mlp')
    if args.block<0 or index<0:
        parser.error('native indices must be zero or larger')
    save(target, publication(args.run,args.snapshot,args.first,args.second,args.artifact,args.block,index,module))
