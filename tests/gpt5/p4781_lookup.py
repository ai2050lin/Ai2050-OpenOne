"""Print a retained trial with full prompt and raw branch scores."""
from p4781_audit import *
def lookup(i):
    assert 0<=i<N
    with (R/'case_results.jsonl').open(encoding='utf8') as f:
        for u,line in enumerate(f):
            if i==u:r=json.loads(line);break
    print(i,'valid',r['valid'],'position',r['position'],'answer',r['answer']);print(r['text'])
    print('arm        G        Up       z        m        top1      L        R        X        Y       sports  weather')
    for h,k in enumerate(arms):
        print(f"{k:10s}",*(f"{r[col][h]:+8.5f}"for col in ['gate','up','applied','m']),r['top3'][h][0],*(f'{v:.6f}'for v in r['options'][h]))
    for h in heads:print(h,dict(zip(arms,zip(r['mass'][h],r['project'][h]))))
if __name__=='__main__':lookup(int(sys.argv[1]))
