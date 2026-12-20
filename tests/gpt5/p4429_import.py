"""P4429. Archive the original two exposed data sources, no model forward."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
from deploy.storage_policy import check_write
from deploy.test_archive_client import file_sha, save

def main():
    work = Path(os.environ['AI2050_TEST_WORK_DIR']).resolve()
    data = json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    from deploy.test_archive_client import ROOT as root
    check_write(work, 180 * 2**20)
    entries = []
    print('import 0/2 sources; no model execution',flush=True)
    for name, item in data['inputs'].items():
        origin = root / item['path']
        assert origin.resolve().is_relative_to(root/'tests'/'glm5') and file_sha(origin)==item['sha256']
        shutil.copyfile(origin,work/name)
        assert file_sha(work/name)==item['sha256']
        entries.append(dict(path=name,role=item['role'],retention='important'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=entries))
    cases = data['cases']
    assert len(cases)==412
    with np.load(work/'states_glm.npz',allow_pickle=False) as f:
        states=f['states']
        assert states.shape==(40,378,4096) and np.isfinite(states).all()
    print('import 1/2 verified P4413',flush=True)
    with np.load(work/'raw_arms.npz',allow_pickle=False) as f:
        scores={k:f[k] for k in f.files if k=='m0' or k.startswith('m_')}
        assert all(v.shape==(34,5) and np.isfinite(v).all() for v in scores.values())
        assert np.array_equal(scores['m0'],scores['m_a0'])
    with (work/'case_results.jsonl').open('w',encoding='utf8') as o:
        for i,row in enumerate(cases):
            record=dict(row)
            if i<378:
                record.update(source='states_glm.npz',column=i,observed_l39_norm=float(np.linalg.norm(states[-1,i])))
            else:
                record.update(source='raw_arms.npz',column=i-378,observed_logits={k:v[i-378].tolist() for k,v in scores.items()})
            print(json.dumps(record,ensure_ascii=False),file=o)
    save(work/'conclusion.json',dict(scope='technical import only, no new trials',exposure='all seen',
         limitations=data['limitations'],grid_and_anchors=378,query_rows=34,status='source files verified'))
    print('import 2/2 verified P4426',flush=True)

if __name__=='__main__':
    main()
