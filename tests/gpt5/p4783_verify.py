"""Independent scalar reconstruction from exported cases. No reuse of the stats aggregation."""
from p4783_audit import *
import math
def main():
    data=read(R/'conclusion.json')
    sums={};err=[];cnt=0
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for t,line in enumerate(f):
            r=json.loads(line)
            assert r['row']==t and r['text']==rows[t]['text']and r['arms']==arms
            if not r['valid']:continue
            cnt+=1;w=not r['code'];y=words.index(r['answer']);other=words.index(r['other'])
            dom=topics[2*r['category']]
            kind=('word'if w else 'code')if r['examples']else 'bare'
            keys=[kind+'_'+label+'_'+cut for label in ['all',dom,'role'if r['mode']else 'letter']+(['eligible']if r['eligible']else [])+(['new']if r['category']!=3 else [])+(['eligibleNew']if r['eligible']and r['category']!=3 else [])for cut in ['both','same'if r['first']==r['second']else 'different']]
            total=[]
            for h,k in enumerate(arms):
                v=r['options'][h];i=r['top3'][h][0];z=r['lse'][h];m=v[y]-v[other]
                assert r['correct'][h]==(i==tokens[y])
                if w:
                    prob=lambda e:sum(math.exp(v[q]-z)for q in (e,e^8))
                    assert abs(prob(y)-r['prob'][h])<1e-6
                    m=math.log(prob(y)/prob(other))
                assert abs(m-r['main'][h])<1e-6
                total.append([1,i==tokens[y],m,abs(r['up'][h]-r['up'][0]),v[y]-v[y^8]if w else 0])
            v=np.array(total)
            for key in keys:sums.setdefault(key,np.zeros_like(v))[:]+=v
    assert t+1==N==3072 and len(arms)==25 and cnt==data['usable']
    assert set(sums)==set(data['groups'])
    for l,b in sums.items():
        g=data['groups'][l];n=g['n']
        for h,k in enumerate(arms):
            x=g['scores'][k];assert b[h,1]==x['ok']and b[h,0]==n
            for u,k0 in enumerate(['avg','upAbs','spelling']):
                if x[k0]!=None:err.append(abs(x[k0][0]-b[h,2+u]/n))
    assert max(err)<1e-6
    out=dict(run=run,n=N,branches=len(arms),groups=len(sums),maxError=max(err))
    write(R/'verify.json',out);print(out)
if __name__=='__main__':main()
