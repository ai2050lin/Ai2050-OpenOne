"""Offline verification. Recompute assignments, actual margins and basic invariants."""
from p4777_stats import *
import p4777_stats as d
def verify(start):
    p=np.load(part(start));ii=a[start:start+384];A=read(M/'arms.json')
    for k in ['ids','logits','option','z','up','gate','shift18','shift20']:
        assert np.isfinite(p[k]).all()
    x=p['option'];assert np.all(p['logits'][:,:,0]>=x.max(2)-.0001)
    assert (p['ids'][:,:2,0]==p['orig_ids'][:,None,0]).all()
    err=abs(x[:,:2]-p['orig_option'][:,None]).max()
    assert err<.03
    uerr=0.
    for l in range(14,21):
        for key in 'HM':
            s,q,b=p[str(l)+key+'amp'].T
            assert np.allclose(s,q*b,atol=.001,rtol=.001)
            assert np.allclose(s,np.linalg.norm(p[str(l)+key+'write'],axis=1),atol=.001,rtol=.001)
        z=p[f'{l}G'];y=p[f'{l}U']
        uerr=max(uerr,float(abs(z/(1+np.exp(-z))*y-p[f'{l}M']).max()))
    assert uerr<.002
    for h,k in enumerate(arms):
        lo,hi,g,op,offset=A[k]
        if op!='copy' and op!='transfer':continue
        for r,b in zip(ii,p['source'][h]):
            assert slot[r]==slot[b]
            if op=='transfer':
                assert (mapping[r]==2)!=(mapping[b]==2)
                assert mode[r]!=mode[b] and topic[b]==topic[r]^offset
            elif k.endswith(('rev','replay','self')):
                assert b==(r^offset)
            else:
                cell=k.replace('content','')[-2:]
                assert mode[b]!=mode[r] and topic[b]==topic[r]^int(cell[0])
                if mapping[r]!=2:assert idx[b]==idx[r]^int(cell[1])
                assert (pos[b]==pos[r])==('content'in k or cell[0]=='0')
    return float(err),uerr
def main():
    checks=[verify(i)for i in range(0,1536,384)]
    d.load_data()
    v=read(R/'conclusion.json')['results']
    for h,f in enumerate(names2):
        for c,i in [('codes',a[(mode==h)&(mapping<2)]),('direct',a[(mode==h)&(mapping==2)])]:
            s=v[f][c]
            for k,key in enumerate(arms):
                assert s['arms'][key]['ok']==int((tokens[idx[i]]==d.ids[i,k]).sum())
                assert abs(s['arms'][key]['margin'][0]-d.m[i,k].astype('float64').mean())<1e-6
            if c=='codes':
                assert abs(s['cross']['mid']['adv'][0]-(d.m[i,j('mid01')]-d.m[i,j('mid10')]).astype('float64').mean())<1e-6
    n=0
    with (R/'case_results.jsonl').open(encoding='utf8') as rr:
        for t in rr:
            x=json.loads(t);r=x['row'];n+=1
            if x['phase']=='held':
                assert x['text']==rows[r]['text'] and x['tokens']==doc['seq'][r]
                for k,key in enumerate(arms):
                    z=x['acts'][key]
                    assert z['top3'][0]==d.ids[r,k] and abs(z['goal']-z['other']-d.m[r,k])<1e-5
    assert n==2304
    print('verified',n,checks)
if __name__=='__main__':main()
