from p4798_stats import *
from scipy.special import logsumexp
def audit():
    d=read(R/'test.json');s=read(R/'stats.json');b=verified('base');v=verified('fixed');e=verified('extra');extra=read(R/'more.json')
    g=collections.defaultdict(dict)
    for x in v:g[x['case']][x['arm']]=x
    rows=[];err=0.;op=[];tests={};pr=s['groups']['primary'];sel=extraids(e,extra)
    for k in ('fixed','extra'):
        add=k=='extra'
        with np.load(R/k/('scores.npz'if add else 'qkv.npz'))as f:
            Q=f['q'if add else 'rotated'].astype(float);K=f['k'if add else 'K'].astype(float)
            h=extra if add else d
            N=[];L=[];elig=np.load(R/'extra/trace.npz')['head26'][0]if add else None
            for i in range(len(Q)):
                ix=i if add else g[i]['natural']['seq']
                pos=h['spans'][ix];other=np.setdiff1d(np.arange(len(h['seq'][ix])),pos)
                logits=Q[i]@K[i].T/np.sqrt(128)
                N.append(logsumexp(logits[:,pos],1));L.append(logsumexp(logits[:,other],1))
            N=np.stack(N);L=np.stack(L)
            if add:
                pe=abs(expit(N-L)-elig[:,[15,6]]).max();assert pe<.01
                err=max(err,pe)
            else:
                err=max(err,abs(N-f['N']).max(),abs(L-f['L']).max())
                assert err<.01
                for key,ind in [('C',False),('U',True)]:
                    a=f[key];V=f['V'];mask=f['span'];end=f['p']
                    for i,q in enumerate(Q):
                        p=np.where((mask[i]==ind)&(np.arange(K.shape[1])<=end[i]))[0]
                        sc=q@K[i,p].T/128**.5
                        err=max(err,abs(np.exp(sc-logsumexp(sc,axis=1,keepdims=True))@V[i,p]-a[i]).max())
                assert err<.01
            for i in (sel if add else [2*j for j in pr]):
                ix=i if add else g[i]['natural']['seq'];a=(e if add else b)[ix]
                dn=N[i+1]-N[i];dl=L[i]-L[i+1]
                flags=(dn*dl<0).astype(int).tolist()
                op.append(flags)
                rows.append(dict(stage=k,seq=ix,name=a['name'],family=a['family'],prompt=a['prompt'],form=a['form'],first=a['text'],second=(e if add else b)[ix+1]['text'],H15=flags[0],H6=flags[1],deltaN15=dn[0],negDeltaL15=dl[0],deltaN6=dn[1],negDeltaL6=dl[1]))
    assert len(rows)==len(set(x['family']for x in rows))
    tests.update(primary=tally(op[:len(pr)]),extra=tally(op[len(pr):]),pooled=tally(op),error=float(err),extraids=sel)
    assert tests['primary']['oppose']==s['summary']['primary']['oppose']
    table('replication',rows)
    table('supplement',[{k:v for k,v in x.items()if k in 'seq name entity family form slot label fresh prompt text stop at state'.split()}for x in e])
    tests['posthoc']={}
    for scope in ('primary','fresh','distinct','same'):
        idx=s['groups'][scope];pairs=[]
        for j in idx:
            def mad(k):return float(np.mean([abs(g[i][k]['margin']-g[i]['natural']['margin'])for i in (2*j,2*j+1)]))
            a=g[2*j]['natural'];w=b[a['seq']]
            pairs.append(dict(scope=scope,name=w['name'],form=w['form'],pair=j,**{k:mad(k)for k in ['L','C','L15','L6','C15','C6','matched15','matched6','partV','restV','ablate','active','deep36','deep38']}))
        tests['posthoc'][scope]={x+'>'+y:sum(a[x]>a[y]for a in pairs)for x,y in [('matched15','matched6'),('L','C'),('L15','L6'),('C15','C6'),('ablate','active'),('deep36','deep38')]}
        if scope=='distinct':table('magnitudes',pairs)
    tests['templates']={}
    for form in range(8):
        picks=[j for j in s['groups']['distinct']if b[d['pairs'][j]]['form']==form]
        if not picks:continue
        with (atlas/'heads.csv').open(encoding='utf-8-sig')as f:vals=list(csv.DictReader(f))
        tests['templates'][form]=tally([[int(vals[j*4+u]['oppose'])for u in range(2)]for j in picks])
    write(R/'replication.json',tests)
    return tests
if __name__=='__main__':
    print(audit())
    lines=(R/'case_results.jsonl').read_text('utf8').splitlines()
    if len(lines)==len(read(R/'base/outputs.json'))+len(read(R/'fixed/outputs.json')):
        with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
            for r in verified('extra'):f.write(json.dumps(dict(stage='extra',trace=r),ensure_ascii=False)+'\n')
