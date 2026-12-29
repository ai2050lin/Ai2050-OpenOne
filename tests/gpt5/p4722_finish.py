"""Local-only manifest. Preserve primary failure and exploratory status separately."""
from p4722_score import *
def main():
    check_write(R,1<<28)
    data={}
    for t in MODELS:
        x=R/t;y=R/'gain'/t
        for folder in (x,y):
            for f,h in read(folder/'done.json').items():assert sha(folder/f)==h,f
            assert 'complete 100/100' in (folder/'progress.log').read_text('utf8')
        k=str(round(describe(t)['blocks']*.85))
        q=read(x/'summary.json')
        assert not q[k]['passed']
        gain=read(y/'result.json')
        assert abs(gain['mean'][1]-q[k]['rescue_means'][1])<1e-4
        assert read(y/'audit.json')['error']<.005
        data[t]=dict(model=describe(t),natural_rows=len(read(R/(t+'.json'))['rows']),primary=q[k]['gate'],passed=q[k]['passed'],behavior=q['behavior'],gain_exploratory=gain['paired'],replay=read(x/'audit.json')['replay'],supplement_replay=read(y/'audit.json')['error'])
    write(R/'conclusion.json',dict(phase=4722,status='local_only',primary='equal_norm_transfer_failed',supplement='exploratory_same_panel',claims='No autonomous identity or persistent edit established',models=data))
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for t in MODELS:
            for line in (R/t/'case_results.jsonl').read_text('utf8').splitlines():
                out.write(json.dumps(dict(model=t,**json.loads(line)))+'\n')
    assert len((R/'case_results.jsonl').read_text().splitlines())==18840
    assert len((R/'atlas.csv').read_text().splitlines())==19105
    files=[*R.rglob('*'),*R.parent.parent.glob('p4722*.py')]
    dig={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file() and p!=R/'final.json'}
    write(R/'final.json',dig)
    assert all(sha(ROOT/p)==h for p,h in read(R/'final.json').items())
    print(len(dig),sha(R/'final.json'))
if __name__=='__main__':main()
