"""Post-seal state-only teacher starts. Recheck measured inputs against the closed index."""
from p4598_score import *
def diag98(tag):
    checkseal()
    dr=D/tag/'local'
    paths=[dr/f'h{l}.npy'for l in [8,14,20]]
    manifest={v.name:sha(v)for v in paths}
    stage=jsonread(dr/'index.json')
    if stage.get('state')=='completed':valid98(tag)
    rr,n,i,j,f,H,U=data98()
    tm=time.monotonic()
    def log(label,k):
        z=time.monotonic()-tm
        line=f'{clock()} {label} {k}/6 elapsed={z:.1f}s ETA={z*(6-k)/k:.1f}s'
        print(line,flush=True)
        with (D/'startpoints.log').open('a',encoding='utf8')as fp:print(line,file=fp,flush=True)
    log('start',1)
    r=rr[n:];c=jsonread(D/'panel.json')['main']
    a,h=[np.array([z[k]for z in c])for k in 'ab']
    fam=np.array([z['family']for z in r])
    pred=dict(np.load(D/'pred.npz'))
    I=i[f<0]-n;J=j[f<0];fold=f[f<0]
    def split(x,l,y):
        dev=H[l]
        m=len(dev);i0=np.r_[i[:m],I+n];j0=np.r_[j[:m],J]
        # This diagnostic uses real developer prefixes as references; only held queries are retained.
        z=np.concatenate([dev,x])
        local,joint,g=branch(i0,j0,np.r_[f[:m],fold],z,dev,H[y])
        return local[m:].copy(),joint[m:].copy(),g[m:]
    true8=raw(dr,8);true14=raw(dr,14);true20=raw(dr,20)
    need(true8.shape==true14.shape==true20.shape==(len(I),5120),'shapes')
    for k,x in [(8,true8),(14,true14)]:pred['copy'+str(k)]=x@U
    l,j0,g=split(true8,8,14);log('8-14',2)
    joint=split(j0,14,20)[1];pred['true8roll']=joint@U;del joint
    log('8-20 fixed',3)
    z=l+(j0-l)*g[:,None];l,j0,g=split(z,14,20)
    pred['true8step']=(l+(j0-l)*g[:,None])@U
    log('8-20 step',4)
    l,j0,g=split(true14,14,20);pred['true14roll']=j0@U;pred['true14step']=(l+(j0-l)*g[:,None])@U
    log('14-20',5)
    coeff,errs=coeff98(r,a,h,fam,true20@U,pred)
    w=Family(fam[a]);gain={}
    for k in ['true8roll','true8step','true14roll','true14step']:
        base=errs['copy8' if '8'in k else 'copy14']
        gain[k]=reg(w,errs[k],base)
    for k,v in coeff['methods'].items():print(k,np.round(v['gain'],4),round(v['cos'],4),round(v['norm'],4))
    for v in paths:check(v,manifest[v.name])
    save(D/'startpoints.json',dict(source=manifest,metrics=coeff,vsCopy=gain,stage=tag))
    np.savez(D/'teacher.npz',**{k:z for k,z in pred.items() if k.startswith('true')})
    log('done',6)
if __name__=='__main__':diag98(sys.argv[-1])
