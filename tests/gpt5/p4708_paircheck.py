"""Post-hoc crossover diagnostics, prompted by Qwen's differing cue contrasts."""
from p4708_causal import *
def paired(tag):
    d=read(R/f'{tag}.json');f=R/tag[0]
    cal=np.load(f/'cal.npy').argmax(1).reshape(32,3)
    z=dict(np.load(f/'endpoints.npz'));ans={}
    for tri,mode in [(False,'binary'),(True,'near')]:
        a,b=pair(d,cal,tri);i=np.arange(len(a));j=rotate(len(a))
        ix=i+256*int(tri)
        mask=a!=b
        q=ans[mode]={}
        def margin(h):return h[i,a]-h[i,b]
        def m(x,k=mask):return div(total(x*k),total(k))
        def calc(code):
            return {k:center(z['14'+code+k][ix].astype(float))for k in '0PRF'}
        def E(code):
            w=calc(code)
            return margin(w['0']-w['F'])
        o=calc('o')
        baseline=o['0'].argmax(1)
        eligible=mask&(baseline==a)&(baseline[j]==b)
        q['eligible']=counts(eligible)
        for c in 'obckvm':
            v=calc(c);h=v['0'];r=v['F']
            own=h.argmax(1)==a;opp=r.argmax(1)==b
            delta=h-h[j];err=r-h[j]
            target=v['F']-v['P']-v['R']+h
            q[c]=dict(transferError=ci(np.sqrt(div(total(sq(err)),total(sq(delta))))),
                   transferErrorRaw=ci(np.sqrt(total(sq(err))/len(ix))),
                   fullLength=ci(np.sqrt(total(sq(delta))/len(ix))),
                   nonadditive=ci(np.sqrt(total(sq(target))/len(ix))),
                   kept=int((eligible&own).sum()),opposite=int((eligible&opp).sum()),
                   switched=int((eligible&opp&own).sum()),
                   overlapAll=ci(m(opp&own)),
                   baselineChange=ci(m(margin(h-o['0']))),
                   jointChange=ci(m(margin(r-o['F']))),
                   E=ci(m(E(c))),gain=ci(m(E(c)-E('o'))))
        q['VminusK']=ci(m(E('v')-E('k')))
        q['maskMinusMean']=ci(m(E('b')-E('m')))
        q['positiveBoth']=counts(mask&(E('b')>E('o'))&(E('m')>E('o')))
        if not tri:
            for lab in ['large','left','Turn to','Look for']:
                if lab in ('large','left'):subset=np.array([(' large object 'in row['text'])==(lab=='large')for row in d['binary']])
                else:subset=np.array([lab in row['text']for row in d['binary']])
                q[lab]={c:ci(m(E(c)-E('o'),mask&subset))for c in 'bckvm'}
        else:
            matched=z['null'].argmax(1)
            diff=lambda t:(t==a)*1.-(t==b)*1.
            q['nearVsNull']=ci(m(diff(baseline)-diff(matched)))
        print(tag,mode,q['eligible'],[q[c]['switched']for c in 'obckvm'],np.round(q['VminusK'],4),np.round([q[c]['transferError'][0]for c in 'obckvm'],3))
    write(R/f'{tag}_paircheck.json',ans)
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:paired(t)
