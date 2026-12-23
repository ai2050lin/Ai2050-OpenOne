from p4589_predict import *
from p4589_gpu import AR
import itertools
doc=jsonread(D/'panel.json');test=doc['test'];rows=doc['rows'][1];ix9={r['id']:i for i,r in enumerate(test)}
E,C,W=np.array([[ix9[y]for y in q]for q in doc['triples']]).T
fam9=np.array([r['family']for r in test]);gen9=np.array([r['genus']for r in test])
label=np.array([r['gold']for r in test]);ref=np.array([r['ref'] for r in test])
def weights9(f):
    keys,j=np.unique(f,return_inverse=True);m=len(keys)
    x=np.random.default_rng(4589).multinomial(m,[1/m]*m,8000)[:,j]
    v=np.vstack([np.ones(len(f)),x])
    return v/v.sum(1,keepdims=True)
def stats(x,f=fam9[E]):
    a=x.reshape(len(f),-1).mean(1)
    return dict(ci=ci(weights9(f)@a),wins=int((a>0).sum()),species=len(a),families=len(set(f)),macro=float(np.mean([a[f==k].mean()for k in set(f)])))
def validate(d):
    setup();verify(TR);p=verify(d)
    check(D/'seal.json',p['design']['seal']);check(Path(__file__).with_name('p4589_predict.py'),jsonread(D/'seal.json')['code'])
    need(jsonread(D/'seal.json')['time']<jsonread(d/'index.json')['start'],'seal')
    for k,h in jsonread(D/'seal.json')['files'].items():check(D/k,h)
    return p
def report(d):
    p=validate(d);z=np.load(d/'scores.npz');q=np.load(d/'donors.npz')
    lookup={t:i for i,t in enumerate(q['use'])}
    eidx=4*E[:,None]+np.arange(4)
    idx=np.array([[lookup[i]for i in g]for g in eidx])
    need(np.array_equal(q['wrong'][idx],4*W[:,None]+(np.arange(4)^2)) and np.array_equal(q['alias'][idx],eidx^2),'donor map')
    pick=z['full'].argmax(-1).reshape(-1,4);vocab=z['top'].reshape(-1,4)
    goldpick=pick==label[:,None];hit=goldpick.all(1)
    top=np.array([np.isin(v,p['choices'][c])for v,c in zip(vocab,label)])
    def reliable(e,c,w):
        a=test[e];h={int(k):v for k,v in a['hist'].items()}
        h[label[c]]-=1
        if gen9[w]==gen9[e]:h[label[w]]-=1
        return sum(h.values())>=3 and h[ref[e]]*2>sum(h.values())
    stable=hit[E];all3=stable&hit[W]&hit[C]
    refok=np.array([reliable(*t) for t in zip(E,C,W)])
    old=np.array([r['hits']==4 for r in test]);orig=np.array([r['original']==4 for r in test])
    macro=np.array([any(hit[j]and old[j] and gen9[j]==gen9[i]and label[j]==ref[i]for j in range(len(test)))for i in E])
    groups=dict(all=np.ones(len(E),bool),stable=stable,same=gen9[E]==gen9[W],different=gen9[E]!=gen9[W],stableBoth=stable&hit[W],sameStable=stable&hit[W]&(gen9[E]==gen9[W]),reliable=all3&refok&old[C],
      length=np.array([list(map(len,test[e]['token']))==list(map(len,test[w]['token'])) for e,w in zip(E,W)]))
    out=dict(count=len(E),stable=int(stable.sum()),strong=int(sum(test[i]['strong']and hit[i]for i in E)),vocab=int(top[E].all(1).sum()),vocabBoth=int((top[E].all(1)&orig[E]&stable).sum()),majorOld=int(old[C].sum()),majorNow=int(hit[C].sum()),majorAny=int((stable&macro).sum()),stableW=int((hit[W]&stable).sum()),ref=int(refok.sum()),bothOldNew=int((old[C]&hit[C]&stable&refok).sum()),clean3=int(groups['reliable'].sum()),bycell=goldpick[E].sum(0).tolist(),totalHits=int(hit.sum()),replay=float(abs(z['full'][q['use']]-z['self']).max()))
    c=label[E];h=ref[E]
    def margin(x):
        return np.array([a[...,j]-a[...,k]for a,j,k in zip(x,c,h)]).astype(float).reshape(-1,2,2)
    scores={k:z[k][eidx if k in AR[:3]else idx]for k in AR}
    m={k:margin(v)for k,v in scores.items()}
    effects=dict(G=m['full']-m['noG'],S=m['full']-m['noS'],J=m['full']-m['noS']-m['noG']+m['cut'],total=m['full']-m['cut'],alias=m['alias']-m['cut'],wrong=m['wrong']-m['cut'],gap=m['alias']-m['wrong'],near=m['alias']-m['near'],roll=m['alias']-m['roll'],sens=(m['plus']-m['minus'])/.1)
    g=dict()
    for key,b0 in groups.items():
        if not b0.any():g[key]=None;continue
        g[key]={k:dict(**stats(x[b0],fam9[E[b0]]),byForm=[stats(x[b0,j],fam9[E[b0]])['ci']for j in range(2)],cells=x[b0].mean(0).tolist(),allPos=int((x[b0]>0).all((1,2)).sum()))for k,x in effects.items()}
    out['effects']=g
    out['correct']={k:(x.argmax(-1)==c[:,None]).sum(0).tolist()for k,x in scores.items()}
    out['restored']={}
    for key in ['alias','wrong','near','roll']:
        full,pred,zero=[scores[k].argmax(-1) for k in ['full',key,'cut']]
        drop=(full==c[:,None])&(zero!=c[:,None])
        out['restored'][key]=[int(drop.sum()),int(((pred==c[:,None])&drop).sum()),int(((full==c[:,None])&(pred!=c[:,None])).sum())]
    fs=np.unique(fam9[E]);perm=np.array(list(itertools.product([-1,1],repeat=len(fs))))
    tails={}
    for k,x in dict(G=-effects['G'][:,0],S=effects['S'][:,0],J=-effects['J'][:,0],gap=effects['gap']).items():
        a=np.array([x[fam9[E]==f].sum()for f in fs]);tails[k]=float((perm@a>=a.sum()-1e-9).mean())
    adj=0;out['directional']={}
    for j,k in enumerate(sorted(tails,key=tails.get)):
        adj=max(adj,min(1.,(4-j)*tails[k]));out['directional'][k]=[tails[k],adj]
    def tops(i):return '|'.join(HUES[j]for j in pick[i])
    with (D/'cohort.csv').open('w',encoding='utf-8-sig',newline='')as file:
        w=csv.writer(file);w.writerow(['E','C','W','latin','alias','family','color','majority','topE','topC','topW','oldC','strongE','sameGenusW','validRef','Eall','CAll','Wall','EoldAndNewVocab','triple',*effects])
        for l,(i,j,k)in enumerate(zip(E,C,W)):
            w.writerow([test[i]['id'],test[j]['id'],test[k]['id'],*test[i]['names'],fam9[i],HUES[c[l]],HUES[h[l]],tops(i),tops(j),tops(k),int(old[j]),int(test[i]['strong']),int(groups['same'][l]),int(refok[l]),int(hit[i]),int(hit[j]),int(hit[k]),int(top[i].all()and orig[i]),int(groups['reliable'][l]),*[x[l].mean() for x in effects.values()]])
    with (D/'causal.csv').open('w',encoding='utf-8-sig',newline='')as file:
        w=csv.writer(file);w.writerow(['id','form','frame','condition','choice','margin',*HUES])
        for l,j,k,arm in itertools.product(range(len(E)),range(2),range(2),AR):
            a=scores[arm][l,j*2+k]
            w.writerow([test[E[l]]['id'],j,k,arm,HUES[a.argmax()],m[arm][l,j,k],*a])
    save(D/'results.json',out);np.savez(D/'effects.npz',**effects)
    print({k:v for k,v in out.items() if k not in ['effects','correct']})
    for k,r in g['all'].items():print(k,np.round(r['ci'],3),np.round(r['byForm'][0],3))
if __name__=='__main__':report(D/sys.argv[-1]/'local')
