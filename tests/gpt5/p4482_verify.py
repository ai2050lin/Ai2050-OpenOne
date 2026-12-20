"""Local readback, independent color reclassification, contrasts, group and donor checks."""
import p4473_verify as audit
import p4482_lock as lk,p4482_factor as fact,p4482_reset as rst,p4482_alias as ali,p4482_shared as sh
from p4482_lock import (np,need,file_sha,read,save,lines,src,check_write,BASE,LAST,HERE,f64,sent,fresh)
def contrasts(x):
    a=np.arange(340).reshape(85,2,2)
    v=x[:340]-x[340:]
    return v[a[:,0]]-v[a[:,1]]
def y0(scores):
    x=scores[:,:,:11].astype(float);x-=x.mean(2,keepdims=True)
    return contrasts(x).transpose(2,0,1,3).reshape(scores.shape[1],-1)
def frac(x,w):return float((x*w).sum()/(w*w).sum())
def same(x,y):need(np.max(np.abs(np.asarray(x)-np.asarray(y)))<1e-10,'projection')
def check(q):
    rows=q['cases'];f=np.array([v['family'] for v in rows[:340:4]])
    res={};C={}
    for mod in [fact,rst,sh]:
        x=np.load(mod.D/'scores.npy')
        t=audit.decisions(x,q)
        need(np.array_equal(t,np.array([z['color'] for z in lines(mod.D)])),'color')
        C[mod]=y0(x);res[mod.ROOT.name]=int(t.size)
    h=np.load(lk.D/'locked.npz')
    need(h['select'][0]==9998 and len(set(h['select'])&set(h['active']))==66,'rank')
    i,j=lk.indices(q)
    need(i.size+j.size==2720 and len(set(np.r_[i.flatten(),j.flatten()]))==2720,'cases')
    a=lk.dataset(fresh)['cases']
    need(not ({a[k]['genus'] for k in i.flatten()}&{a[k]['genus'] for k in j.flatten()}),'split')
    S=f64(lk.prod(fresh)[i]);d=(S[:,0,0]-S[:,1,0])-(S[:,0,1]-S[:,1,1])
    v=(d[:,0]+d[:,1])*(d[:,2]+d[:,3])/4
    same(v.sum(0)/len(v),h['cross'])
    raw=lk.natural(fresh)[j[:,:,:,::2]]
    x=(raw[:,0,0]-raw[:,1,0])-(raw[:,0,1]-raw[:,1,1])
    z=contrasts(lk.natural(sent))
    counts=[int(((x*z[:,:, :]).sum((1,2))>0).sum()),int(((x*z[:,::-1]).sum((1,2))>0).sum())]
    need(counts==[80,41],'alias')
    w=C[fact];rep=read(fact.D/'conclusion.json')
    for k in fact.TAGS:
        same(frac(w[fact.ARMS.index(k+'_roll')] - w[fact.ARMS.index(k)],w[0]),rep['effects'][k]['net'][0])
    a=np.load(fact.D/'parts.npz');need(np.array_equal(a['z'],lk.prod(sent)[:,h['select']]),'z')
    w=C[rst];rep=read(rst.D/'conclusion.json')
    for l in rst.CUTS:
        same(frac(w[rst.loc(l,'roll')]-w[rst.loc(l,'free')],w[0]),rep['color'+str(l)]['res'][0])
    v=np.load(ali.D/'similarity.npz');need(v['contextual'].shape==(170,170),'sim')
    mat=np.load(sh.D/'donors.npz')
    need(np.array_equal(mat['weights']>0,f[:,None]!=f[None,:]) and np.all(f[mat['peer']]!=f),'donors')
    same(mat['weights'].sum(1),1.)
    w=C[sh];rep=read(sh.D/'conclusion.json')
    r=lambda k:1-((w[sh.idx(k)]-w[0])**2).sum()/(w[0]**2).sum()
    same(r('shared'),rep['color_interaction']['shared']['R'][0])
    same(r('aliasE'),rep['color_interaction']['alias']['R'][0])
    return dict(reclassified=res,assignment=counts,shared_R=float(r('shared')),alias_R=float(r('aliasE')))
def main():
    check_write(BASE,2**20);stats={}
    for mod in [lk,fact,rst,ali,sh]:
        stats[mod.ROOT.name]=audit.stage(mod)
        need(all(v['reasons']==['shared_domain'] for v in read(mod.PF)['matches']),'receipt')
        _,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+mod.ROOT.name)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    for a,c in zip(['lock','factor','reset','alias'],['factor','reset','alias','shared']):
        need(stats[a]['end']<stats[c]['start'],'order')
    need(file_sha(LAST/'verification.json')==lk.REF,'prior')
    out=dict(stages=stats,code=file_sha(HERE/'p4482_verify.py'),previous=lk.REF,
        bytes=sum(v['bytes'] for v in stats.values()),audit=check(q))
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print('verified',file_sha(dest))
if __name__=='__main__':main()
