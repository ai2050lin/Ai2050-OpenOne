"""Local manifests per phase; keep raw inputs, directional writes and audits."""
from p4724_score import *
def finish():
    check_write(R,1<<29)
    info={}
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for t in MODELS:
            path=R/t
            assert read(path/'plan.json')['seal']==sha(R/'seal.json')
            for n,h in read(path/'done.json').items():assert sha(path/n)==h
            for line in (path/'case_results.jsonl').read_text('utf8').splitlines():
                r=json.loads(line);assert r['model']==t
                out.write(line+'\n')
            q=read(path/'results.json')
            a=q['recovery']['latin'];pred=q['predictions']['latin']
            ran=np.array(a['interval'])[:,1];pos=np.array(a['positive'])[:,1]
            info[t]=dict(model=describe(t),audit=read(path/'readback.json'),rows=6064,
                direction_positive=((ran[:2]>0)&(pos>0)).tolist(),gate_minus_up=a['interval'][-1],
                prediction_passed=bool((np.array(pred['interval'])[:,1]>0).all()),prediction=pred['interval'],flip=pred['h14']['flips'],
                behavior=q['behavior'])
            assert len((path/'atlas.csv').read_text().splitlines())==1+310*4*describe(t)['blocks']
            assert len((path/'endpoints.csv').read_text().splitlines())==1+110*8*17-58*8
    assert len((R/'case_results.jsonl').read_text().splitlines())==18192
    write(R/'conclusion.json',dict(phase=4724,status='local_only',scope='84 genus-disjoint test pairs; 26 dual names; no durable edits',models=info))
    files=[*R.rglob('*'),*R.parent.parent.glob('p4724*.py')]
    m={str(f.relative_to(ROOT)):sha(f)for f in files if f.is_file()and f!=R/'final.json'}
    write(R/'final.json',m)
    assert all(sha(ROOT/f)==h for f,h in read(R/'final.json').items())
    print('verified',len(m),sha(R/'final.json'))
if __name__=='__main__':finish()
