"""Independent reduction from the exported trial records, without p4782_stats."""
from p4782_audit import *
import math
def main():
    data=read(R/'conclusion.json')
    checks={};ind={}
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for t,line in enumerate(f):
            r=json.loads(line)
            assert r['row']==t and r['text']==rows[t]['text']and r['arms']==arms
            if not r['valid']:continue
            w=r['form']in ('lower','title')
            kind='word'if w else 'code'
            head=('demo_' if r['examples'] else 'bare_')
            y=words.index(r['answer']);other=words.index(r['other']);q=r['topic']
            assert other==y^1 and r['answer']==rows[t]['answer']
            keys=(head+kind,head+r['form'])
            for l in keys:
                if l not in checks:
                    checks[l]=np.zeros((len(arms),6));ind[l]=[]
                ind[l].append(t)
            for h,k in enumerate(arms):
                v=r['options'][h];i=r['top3'][h][0];z=r['lse'][h]
                m=v[y]-v[other];p=v[y]-v[y^2]if w else m
                mass=[math.exp(v[e]-z)+math.exp(v[e+2]-z)for e in [q,1-q]]
                assert 0<sum(mass)<1.00001
                s=math.log(mass[0]/mass[1])
                assert abs(r['sem'][h]-s)<1e-5 and abs(r['ruleMargin'][h]-p)<1e-5
                for l in keys:checks[l][h]+=[i==tokens[y],i in (tokens[q],tokens[q+2]),p,m,s,mass[0]]
    assert t+1==N and len(arms)==40
    extra={};errors=[]
    for l,b in checks.items():
        g=data['groups'][l];n=g['n'];assert len(ind[l])==n
        for h,k in enumerate(arms):
            x=g['scores'][k];assert b[h,0]==x['ok']
            use=['avg','correctMargin']
            if x['semantic']is not None:
                assert b[h,1]==x['semantic'];use+=['topicMargin','prob']
            errors.extend([abs(x[k0][0]-b[h,j0+2]/n)for j0,k0 in enumerate(use)])
        for op,s in g['rescue'].items():
            assert s['net']==int(b[j(op),0]-b[j('off'),0])
            extra[l+'_'+op]=dict(net=s['net'],lost=len(s['lost']),recovered=len(s['recovered']))
    assert max(errors)<1e-6
    out=dict(run=run,n=N,branches=len(arms),groups=len(checks),maxError=max(errors),rescue=extra)
    write(R/'verify.json',out)
    print('verified',out['maxError'],N,len(arms))
if __name__=='__main__':main()
