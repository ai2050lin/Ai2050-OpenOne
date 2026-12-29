"""Local reconstruction and end-to-end influence through six regenerated V slots."""
from p4704_panel import *
from p4704_predict import sumg,ci
from p4703_score import gates
import json
def sq(v):return (v*v).sum(-1)
def ratio(a,b):return ci(sumg(a)/sumg(b))
def evaluate(z):
    x=z['F000']
    d=z['target']-x
    e=sumg(sq(d))
    def p(v):return sumg((v*d).sum(-1))/e
    b=z['opp']
    def r(y,t=x+d):return 1-sumg(sq(y-t))/sumg(sq(x-t))
    def full(v):return ci(r(v,b))
    def winner(y):return np.argmax(y,axis=1)
    flip=winner(x)!=winner(x+d)
    effects={}
    for code,v in z.items():
        effects[code]=dict(R=ci(r(v)),p=ci(p(v-x)),nat=full(v),energy=ratio(sq(v-x),sq(d)),
            hits=int(((winner(v)==winner(x+d))&flip).sum()),false=int(((winner(v)!=winner(x))&~flip).sum()))
    table={i:r(z[f'F{i:03b}'])for i in range(8)}
    decomp={}
    for name,bit in zip(['S','L','U'],[4,2,1]):
        shap=sum((table[i+bit]-table[i])/(3 if i.bit_count()!=1 else 6)for i in range(8)if not i&bit)
        drop=ci(table[7]-table[7-bit])
        a=ci(shap)
        decomp[name]=dict(marginal=a,drop=drop,passed=bool(a[1]>0 and drop[1]>0),
                          alone=bool(table[bit][0]>=.80 and ci(table[bit])[1]>0))
    assert abs(sum(e['marginal'][0]for e in decomp.values())-table[7][0])<1e-8
    q={'orig':ci(p(z['F100']-x))}
    for i,key in enumerate(['V','K','KV'],1):
        q[key]=ci(p(z[f'X{i+4:03b}']-z[f'X{i:03b}']))
    return dict(effect=effects,parts=decomp,projections=q,reverse=bool(q['orig'][1]>0 and q['V'][2]<0),
        flip=int(flip.sum()),n=len(x),den=e[0])
def temporal(root):
    with np.load(root/'trace.npz')as t:
        obs=t['obs'][:,1024:].astype(float)
        eff=t['energy'].astype(float)
    codes=read(root/'audit.json')['arms']+['target']
    on=np.isin(np.arange(1024)%4,[0,3])
    a=obs[:,:,:,0]**2
    att=obs[:,:,:,6]
    ans={}
    for k,key in enumerate(codes):
        err=eff[:,:,k,1];den=eff[:,:,k,2]
        assert den.min()>=0 and den.sum(1).min()>0
        ans[key]=dict(R=ci(1-sumg(err.T)/sumg(den.T)),layers=(1-err.sum(1)/den.sum(1)).tolist())
    def window(u,v):
        def ratio1(z):return ratio(z[u:v,~on].sum((0,2)),z[u:v,on].sum((0,2)))
        return dict(energy=ratio1(a),mass=ratio1(att))
    return dict(V=ans,off={f'{u}-{v-1}':window(u,v)for u,v in [(0,8),(8,14),(14,20),(20,26),(26,32),(14,len(a))]},
                strength=np.sqrt(a.sum(2).mean(1)).tolist(),
                ratio=(a[:,~on].sum((1,2))/a[:,on].sum((1,2))).tolist(),
                share=(att[:,~on].sum((1,2))/att[:,on].sum((1,2))).tolist())
def main(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    raw=dict(np.load(root/'arms.npz'))
    base=raw.pop('natural')[1024:]
    i=np.arange(1024)
    z={key:center(a.astype(float))for key,a in raw.items()}
    z['opp']=center(base[i^1].astype(float))
    outcomes={}
    cal=np.load(prev02/tag[0]/'arms.npz')['cal'][96:]
    where=np.array([r['chosen']for r in doc['rows'][1024:]])
    for label,sel in [('all',i>=0),('space',i%32<16),('size',i%32>=16)]+[(str(j),i//4%8==j)for j in range(8)]:
        report=evaluate({k:v[sel]for k,v in z.items()})
        report['gate']=gates(dict(cal=cal,base=np.repeat(base,2,axis=0)),2*i[sel],where[sel])
        outcomes[label]=report
    write(R/f'{tag}_stats.json',outcomes)
    trace=temporal(root);write(R/f'{tag}_layers.json',trace)
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as f:
        for j,r in enumerate(doc['rows'][1024:]):
            f.write(json.dumps(dict(model=tag,row=j,group=j//32,prompt=r['text'],other=doc['rows'][1024+(j^1)]['text'],
                frame=r['frame'],chosen=r['chosen'],winners={k:colors[int(v[j].argmax())]for k,v in z.items()},
                error={k:float(sq(v[j]-z['target'][j]))for k,v in z.items()}))+'\n')
    a=outcomes['all']
    print(tag,'gate',[k for k,v in outcomes.items()if not v['gate']['pass']],a['gate']['both'],a['flip'])
    print('R',[(k,round(b['R'][0],3))for k,b in a['effect'].items()])
    print('target vs natural',a['effect']['target']['nat'])
    print('parts',a['parts'],'Q',a['projections'],'off',trace['off'][f"14-{len(trace['ratio'])-1}"])
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:main(tag)
