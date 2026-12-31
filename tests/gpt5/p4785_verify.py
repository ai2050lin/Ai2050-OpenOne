"""Independent check of activation predictions in feature space, then recompute from the JSONL ledger."""
from p4785_stats import *
from statistics import fmean
def ridge():
    import scipy.linalg
    raw=natural();p=dict(np.load(R/'prediction.npz'));f=p['fold'];diff={}
    assert len(set((int(x),int(y))for x,y in zip(f,slot)))==128
    for k in ['h0','h8','h14','h17']:
        worst=[]
        for fold in range(4):
            X=raw[k][f!=fold].astype(float);Y=raw['z'][f!=fold].astype(float);x=raw[k][f==fold].astype(float)
            avg=X.mean(0);b=Y.mean(0);X-=avg;Y-=b
            H=X.T@X;H.flat[::len(H)+1]+=.01*np.trace(H)/len(X)
            B=scipy.linalg.solve(H,X.T@Y,assume_a='pos')
            est=(x-avg)@B+b
            worst.append(float(abs(est-p[k][f==fold]).max()))
            assert abs(p['mean'][f==fold]-b).max()<1e-8
        diff[k]=max(worst);assert diff[k]<.0001
        print(k,diff[k],flush=True)
    write(R/'ridge_check.json',diff)
def verify():
    with (R/'case_results.jsonl').open(encoding='utf8')as f:records=[json.loads(l)for l in f]
    A=read(C/'arms.json');D=read(R/'conclusion.json');means=0;one={};hit={};good={}
    for i,r in enumerate(records):
        assert i==r['row']and r['text']==rows[i]['text']and r['hit']==(r['top'][0]==int(vocab[idx[i]]))
        c=r['causal']
        if c is None or not c['valid']:continue
        t=idx[i];q=t^1;keys=A[c['kind']]
        one[i]={k:w[t]-w[q]for k,w in zip(keys,c['option'])}
        hit[i]={k:v[0]==int(vocab[t])for k,v in zip(keys,c['top'])}
        assert list(hit[i].values())==c['hit'];good[i]=c['kind']
    def balanced(ids,g):
        slots=collections.defaultdict(list)
        for i in ids:slots[records[i]['slot']].append(g(i))
        return fmean(fmean(v)for v in slots.values())
    for kind in ('word','code'):
        for sub,res in D.get(kind,{}).items():
            x=[i for i in one if good[i]==kind and sub in ('all','role'if rows[i]['mode']else 'letter','same'if rows[i]['topic']==rows[i]['series'][-1]else 'different')]
            assert len(x)==res['n']
            for k,v in res['arms'].items():
                assert sum(hit[i][k]for i in x)==v['hit']
                assert abs(balanced(x,lambda i:one[i]['clean']-one[i][k])-v['loss'][0])<1e-6
                means+=1
            for k,y in res['effects'].items():
                a,b=k.split('-')
                assert abs(balanced(x,lambda i:one[i][a]-one[i][b])-y[0])<1e-6
            for k,y in res['rescue'].items():
                b={'pred1':'zero1','pred8':'zero8','cutPred':'off8'}[k]
                assert sum(not hit[i][b]and hit[i][k]for i in x)==y['saved']
                assert sum(hit[i][b]and not hit[i][k]for i in x)==y['new']
    for q in D['distance']:
        ids=[i for i in one if good[i]==q['kind'] and i+6 in one and i+12 in one and
            (q['group']=='all'or records[i+6]['hit']and records[i+12]['hit'])]
        def value(i):
            a,b,c=[one[i+k][q['control']]-one[i+k]['off8']for k in (0,6,12)]
            return {'rival':a,'neutral':b,'far-near':(b-c)*(1-2*records[i]['speaker']),'rival-neutral':a-b}[q['contrast']]
        assert len(ids)==q['n']and abs(balanced(ids,value)-q['loss'])<1e-6
    out=dict(run=runID,rows=len(records),armsRecomputed=means,causal=len(one),predictionCheck=read(R/'ridge_check.json'),cases=sha(R/'case_results.jsonl'))
    print(out);write(R/'verify.json',out)
if __name__=='__main__':
    if 'ridge'in sys.argv:ridge()
    else:verify()
