"""P4453 disk check with integer object IDs restored only under DP intercepts.
The frozen runner's in-memory verify() compares integer keys to JSON strings.
This entry point restores the original type and checks all remaining fields unchanged.
"""
from fractions import Fraction as F
import json
import numpy as np
import p4453_local as run
from p4443_restore import file_sha, read, need, freeze, check_write

INDEX='89ccb1055d7dec078d9d9aff08f28748da61ea4077f7cbf71ea714f02524817d'


def verify():
    dest=run.DEST
    run.inputs(read(run.PF)['preflight_id'])
    need(file_sha(dest/'index.json')==INDEX and read(dest/'index.json')['files']==run.inventory(),
         'local evidence checksum')
    saved=read(dest/'conclusion.json')
    fresh,layers,rows=run.calculate(lambda n:None)
    need(json.loads(json.dumps(fresh,allow_nan=False))==saved, 'not just JSON key types')
    converted=checked=0
    for condition in saved['conditions'].values():
        for panel in condition['panels'].values():
            for name in ('gold','emitted','group'):
                result=panel['order'][name]
                w=result['witness']
                intercepts=w['intercepts']
                need(all(str(int(k))==k for k in intercepts),'noncanonical key')
                w['intercepts']={int(k):v for k,v in intercepts.items()}
                converted+=len(intercepts)
                hit=0
                for key,values in w['intercepts'].items():
                    target=condition['pairs'][key][name]
                    observed=[run.alg.winner(np.array(values)+bonus) for bonus in (w['skin_bonus'],w['flesh_bonus'])]
                    need(-1 not in observed and -1 not in target,'nonunique witness')
                    hit+=int(observed==target)
                need(hit==(result['maximum'] or 0) and len(intercepts)==result['valid'],'witness recovery')
                checked+=1
            for contrast in panel['contrast'].values():
                if contrast is None:continue
                i,j=contrast['items']
                a,b=map(saved['colors'].index,contrast['colours'])
                def d(k):
                    x=condition['pairs'][k]['scores']
                    return F(x[0][a])-F(x[0][b])-F(x[1][a])+F(x[1][b])
                need(d(i)-d(j)==8*F(contrast['min_max_error_bound'])==F(contrast['interaction']),'contrast')
    need(fresh==saved and layers==read(dest/'layers.json') and len(layers)==41 and
         rows==[json.loads(l) for l in (dest/'case_results.jsonl').read_text(encoding='utf8').splitlines()],
         'readback mismatch')
    return dict(index_sha256=INDEX,validated_rows=len(rows),validated_layers=len(layers),
        colour_witness_panels=checked,integer_keys_restored=converted,
        fix='Original p4453_local.py verify fails on JSON dictionary keys. Restored int IDs only in DP intercepts. '
            'JSON round trip and restored Python structures both exactly match. No observations changed.',
        scope='Local same-machine deterministic readback. No independent replication or registration.',
        verify_code=file_sha(run.HERE/'p4453_verify.py'))

if __name__=='__main__':
    check_write(run.OUT,2**20)
    result=verify()
    freeze(run.OUT/'verification.json',result)
    print(result)
