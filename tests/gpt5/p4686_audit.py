"""CPU replay from per-colour scores. Verify timing, dose norms and summary denominators."""
from p4686_panel import *
import csv,re
def audit(tag):
    d=B/tag[0]
    lock=read(d/'locked.json')
    assert sha(d/'forecast.npz')==lock['digest']
    assert lock['code']==sha(ROOT/'tests/gpt5/p4686_predict.py')
    assert lock['development']==sha(B/(tag[0]+'t')/'done.json')
    for f,h in lock['features'].items():assert sha(d/f)==h
    logs=(d/'progress.log').read_text().splitlines()
    pos=next(i for i,line in enumerate(logs) if 'forecast-locked' in line)
    assert ' B19 'in logs[pos-1] and ' B20 'in logs[pos+1] and lock['time']<=logs[pos][:19]
    doc=read(B/f'{tag}_test.json')
    data=dict(np.load(d/'arms.npz'))
    report=read(B/f'{tag}_summary.json')
    with (B/f'{tag}_atlas.csv').open(encoding='utf-8-sig') as f:atlas=list(csv.DictReader(f))
    assert len(doc)==len(atlas)==384
    for j,r in enumerate(doc):
        assert r['text']==atlas[j]['text']
        assert r['ids'][:-4]==doc[j^1]['ids'][:-4] and r['ids'][-3:]==doc[j^1]['ids'][-3:]
        for name,z in data.items():
            scores=z[j].tolist()
            assert int(atlas[j][name+'Win'])==scores.index(max(scores))
            assert abs(float(atlas[j][name+'Margin'])-(scores.pop(r['goal'])-max(scores)))<1e-7
    for k in [8,14,20]:
        norms=np.load(d/f'norms{k}.npz')
        for name in ['random0','random1','random2','other0','other1']:
            assert abs(norms[name+'Dot']-.5).max()<.001 and abs(norms[name+'Norm']-1).max()<.001
        assert abs(data[f'{k}_full']-data['base'][np.arange(384)^1]).max()<.005
    def margin(j,k):
        z=data[k][j].tolist()
        return z.pop(doc[j]['goal'])-max(z)
    pred=np.load(d/'forecast.npz')
    for entry,values in pred.items():
        mode,key=entry.split('_')
        ids=[j for j,r in enumerate(doc) if r['goal']!=r['source']and(mode=='known'or r['frame']>=2)]
        assert len(ids)==(280 if mode=='known'else 140)
        errors=[]
        hits=0
        for i in ids:
            alive=sorted(set(range(11))-{doc[i]['goal'],doc[i]['source']})
            hits+=max(alive,key=lambda c:values[i,2,c+4])==max(alive,key=lambda c:data['20_half'][i,c])
            half=margin(i,'20_half')
            actual=[half,sum(margin(i,'20_random'+str(j))for j in range(3))/3-half,
                    sum(margin(i,'20_other'+str(j))for j in range(2))/2-half,margin(i,'20_full')-margin(i,'20_C')]
            errors.append(abs(values[i,2,:4]-actual))
        check=report['prediction'][mode]['20'][key]
        assert hits==check['third'] and np.max(abs(np.mean(errors,0)-check['mae']))<1e-7
    print(tag,'replay OK',lock['time'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:audit(tag)
