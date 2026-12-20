"""Ask whether joint name-token matching can resolve color attribution or anticipate spillover."""
import p4482_lock as lk
import p4481_exact as e
from p4482_lock import (init,source,sent,paths,b,src,BASE,file_sha,read,save,need,f64,threadpool_limits,
    double,grid,fam,center,flow,np,execute,base,check_write,HUES,lines,ci,logger,HEAD)
ROOT=BASE/'alias';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='d0bd4a9fca707bb4c79ee6b2efe5d76d1f7640b6639fff82fe21a8cf0e0f16d6'
RULE=('Exposed 170 same-flower species P4478 sentence. Cross common to scientific among 170 and reverse. '
 'Symmetric mean of best token cosines using all name span tokens (embeddings and contextual hs28); '
 'compare char trigrams, token mean, name last, head pair, terminal hs32. Primary context token set vs '
 'heads and embedding mean +.05 family lower>0 and >=.5 both directions. No answer selection. '
 'Test whether pairs with all 4 alias matches correct (heads; auxiliary hs32 and token set) have more consistent '
 'flower-fruit differences across names vs others. Require >=20 pairs per stratum, lower>0 gain>=.1. '
 'Secondary P4481 exact actual unintended readers only, large dose. Rank top quartile of shared-row '
 'exposures by ambiguity (negative first token margin), two-head natural attention mass at changed token, '
 'and mass times value norm, tied weights fractional. Success for mass*value >=10 points over margin, '
 'family lower>0 among >=20 observed changes, conditional descriptive (also group by changed input token). '
 'Each (row,peer,prompt) counted once. CPU 1200s <10MiB. No rerun or new effects.')
def design():
    return init(__file__,'alias','多词元物名联合定位、花果差异及误伤预测',
        '整段物名的上下文词元相似性较双头更能跨名匹配，读入量能预报同词片的误伤。',
        '独立核对同色 170 种的双向别名检索，以冻结旧干预记录比较简单风险指标。',
        RULE,dict(exact=REF,control=file_sha(e.pulse.D/'index.json'),lock=file_sha(lk.D/'index.json')),
        ['p4482_lock.py','p4481_predict.py','p4481_pulse.py','p4481_share.py','p4481_repair.py','p4481_exact.py'],
        False,[0,28,30,32,40],'Name token span, terminal readout, prior input-row perturbation outcomes')
def prior():
    need(file_sha(e.D/'index.json')==REF,'exact')
    for m in [lk,e,e.pulse]:b.prior(m)
    source(paths,['prefix.npy','qkv28.npz','qkv30.npz','roles.npy'])
    source(sent,['embeddings.npz','questions.json','main_base.npz','main_hs32.npy','main_28.npz','main_30.npz'])
def unit(x):return x/np.maximum(1e-12,np.linalg.norm(x,axis=1,keepdims=True))
def sim(x):
    a,c=x[1::2],x[::2]
    return unit(a-a.mean(0))@unit(c-c.mean(0)).T
def set_sim(lst):
    def cat(a):
        h=np.cumsum([0]+[len(x) for x in a])
        v=np.concatenate(a);return h,unit(v-v.mean(0))
    f,x=cat(lst[1::2]);g,y=cat(lst[::2])
    S=x@y.T
    def side(S,f,g):
        best=np.maximum.reduceat(S,g[:-1],axis=1)
        return np.add.reduceat(best,f[:-1],axis=0)/np.diff(f)[:,None]
    return (side(S,f,g)+side(S.T,g,f).T)*.5
def keys(q):
    a=q['cases'][:340];mat=np.load(sent.D/'embeddings.npz')
    w=dict(zip(mat['keys'],f64(mat['vectors'])))
    x=np.load(paths.D/'prefix.npy',mmap_mode='r')
    emb=[];hid=[];grams=[]
    for i,v in enumerate(a):
        ids=v['spans']['N'];offset=64-len(v['ids'])
        emb.append(np.stack([w[v['ids'][u]] for u in ids]))
        hid.append(f64(x[i,np.array(ids)+offset]))
        z=' '+v['noun'].lower()+' ';grams.append({z[k:k+3] for k in range(len(z)-2)})
    vocab=sorted(set.union(*grams))
    avg=lambda a:sim(np.stack([u.mean(0) for u in a]))
    return dict(char=sim(np.array([[v in g for v in vocab] for g in grams],float)),mean=avg(emb),tokens=set_sim(emb),
        contextual=set_sim(hid),pool=avg(hid),last=sim(np.stack([v[-1] for v in hid])),
        heads=sim(np.column_stack([f64(np.load(sent.D/f'main_{l}.npz')['head'][:340,:128]) for l in HEAD])),
        hs32=sim(f64(np.load(sent.D/'main_hs32.npy',mmap_mode='r')[:340,-1])))

def spill(q):
    _,_,known,tasks=e.layout(q);tasks=tasks[32:]
    need(all(v not in known for v in tasks),'unintended')
    row,peer,id0=np.array(tasks).T;orig=np.load(e.pulse.D/'scores.npy')[:,0]
    mask=np.zeros((len(id0),64))
    for j,(r,_,i) in enumerate(tasks):
        v=q['cases'][i]['ids'];mask[j,-len(v):]=np.array(v)==r
    need(mask.sum(1).min()>=1,'token')
    weight=np.zeros(len(id0));value=weight.copy()
    for l in HEAD:
        a,v,_=paths.source(l)
        w=a[id0,0]*mask;weight+=w.sum(1)
        value+=np.linalg.norm((w[:,:,None]*v[id0]).sum(1),axis=1)
    cur=np.load(e.D/'scores.npy')[32:,1]
    diff=b.color(cur,q)!=b.color(orig[id0],q)
    return dict(row=row,peer=peer,id=id0,changed=diff,margin=orig[id0,14]-orig[id0,13],attention=weight,value=value)
def top(x):
    q=len(x)*.25;t=np.sort(x)[-int(np.ceil(q))]
    sel=(x>t).astype(float);sel[x==t]=(q-sel.sum())/(x==t).sum()
    return sel
def gap(agree,g,f):
    if not g.any() or g.all():return [None]*3
    a,r=np.unique(f,return_inverse=True)
    ids=np.random.default_rng(4475).integers(len(a),size=(4000,len(a)))
    def rate(mask):
        c=np.bincount(r,weights=agree*mask);d=np.bincount(r,weights=mask)
        den=d[ids].sum(1)
        return np.r_[c.sum()/d.sum(),c[ids].sum(1)/np.where(den>0,den,np.nan)]
    v=rate(g)-rate(~g)
    return [float(v[0]),*np.nanquantile(v[1:],[.025,.975]).tolist()]
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('tokens',0,2);save(D/'questions.json',q)
    np.savez(D/'similarity.npz',**keys(q));log('risk',1,2)
    np.savez(D/'risk.npz',**spill(q));log('done',2,2)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    v=np.load(D/'similarity.npz');raw=np.load(D/'risk.npz');f=fam(q)
    need(q==read(D/'questions.json') and all(np.allclose(v[k],x,rtol=0,atol=1e-12) for k,x in keys(q).items())
            and all(np.array_equal(raw[k],x) for k,x in spill(q).items()),'replay')
    d=np.array([z['alias'] for z in lines(lk.D) if z['key']=='color_changed'])
    agree=(np.sign(d)+1)*.5
    rep={};res={};tab=[];stats=[]
    for k in v:
        hit=[]
        for j,x in enumerate([v[k],v[k].T]):
            best=x.argmax(1);other=np.partition(x,-2,axis=1)[:,-2]
            good=(best==np.arange(170))&(x.max(1)>other);hit.append(good)
            for i in range(170):
                tab.append(dict(method=k,direction=j,id=i,guess=int(best[i]),ok=bool(good[i]),genus=q['cases'][2*i]['genus'],
                   separation=float(x[i,best[i]]-other[i]),pair_aligned=float(agree[i//2])))
        h=np.array(hit);res[k]=h.astype(float)
        g=h.reshape(2,85,2).all((0,2));n=int(g.sum());effect=gap(agree,g,f)
        rep[k]=dict(directions=h.sum(1).tolist(),pairs=n,aligned=float(agree[g].sum()),gain=effect,
            stratified=20<=n<=65 and effect[0]>=.1 and effect[1]>0)
        stats.append(dict(method=k,to_taxon=int(h[0].sum()),to_common=int(h[1].sum()),both=int(h.all(0).sum()),
            complete=n,aligned=float(agree[g].sum())))
    gain={k:[ci(x,np.repeat(f,2)) for x in res['contextual']-res[k]] for k in ['mean','heads']}
    rep['primary']=dict(gains=gain,passed=min(rep['contextual']['directions'])>=85 and
            all(x[0]>=.05 and x[1]>0 for y in gain.values() for x in y))
    vals={k:top(raw[k]) for k in ['margin','attention','value']};diff=raw['changed'].astype(float)
    f0=np.array([q['cases'][i]['family'] for i in raw['id']])
    gain={k:flow.prev.ratio(diff*(vals['value']-vals['margin']),diff,g) for k,g in [('family',f0),('row',raw['row'])]}
    rep['spill']=dict(n=len(diff),changes=int(diff.sum()),hits={k:float(v@diff) for k,v in vals.items()},gain=gain,
        passed=bool(diff.sum()>=20 and all(t[0]>=.1 and t[1]>0 for t in gain.values())))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
