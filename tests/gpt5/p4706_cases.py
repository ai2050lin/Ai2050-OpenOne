"""Flat audit trail of prompts, forced colour winners, and signed response vectors."""
from p4706_score import *
import json
def export(tag):
    folder=R/tag[0]
    doc=read(R/f'{tag}.json')
    z=dict(np.load(folder/'test.npz'))
    cal=np.load(folder/'cal.npy')
    p=predict(dict(np.load(folder/'pred.npz')))
    t=targets(z)
    def label(v):return colors[int(v.argmax())]
    def row(track,i,q,scores,more):
        out=dict(model=tag,track=track,id=i,input=q['text'],winners={key:label(v[i])for key,v in scores.items()if v.ndim==2 and v.shape[1]==11})
        out.update(more)
        return json.dumps(out,ensure_ascii=False,allow_nan=False)
    def info(v,i):
        return {k:(float(v[k][i,0])if v[k].shape[1]==1 else v[k][i].tolist())for k in ['d','u','a','b','g','r','J']}
    path=R/f'{tag}_cases.jsonl'
    with path.open('w',encoding='utf8')as f:
        for i,q in enumerate(doc['rows']):
            print(row('binary',i,q,z,dict(group=q['g'],companion=i^2,opposite=i^1,observed=info(t,i),
                early={k:info(p[k],i)for k in ['h0','h8','h14']},
                paired_own=deriv(z,'A')[i].tolist(),paired_cross=deriv(z,'B')[i].tolist())),file=f)
        for i,q in enumerate(doc['cal']):
            print(row('cal',i,q,dict(single=cal),dict(group=i//3)),file=f)
        for fam in range(3):
            tri=dict(np.load(folder/f'tri{fam}.npz'))
            sim=np.sum(center(tri['V']-tri['inv'])*center(tri['goal']-tri['back']),-1)
            for i,q in enumerate(r for r in doc['three']if r['fam']==fam):
                slot=q['order'][q['slot']]
                print(row('tri'+str(fam),i,q,tri,dict(group=q['g'],condition=modes[q['mode']],cue=q['cue'],
                    nominal_single=label(cal[3*q['g']+slot]),C=float(sim[i]))),file=f)
    with path.open(encoding='utf8')as f:
        count=sum(1 for line in f if json.loads(line)['model']==tag)
    assert count==4064
    print('rows',tag,count)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:export(tag)
