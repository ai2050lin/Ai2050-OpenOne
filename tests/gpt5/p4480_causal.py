"""Compare prospective coordinates and strength with observed 9998 up-branch corrections."""
import p4480_tangent as tan, p4480_cuda as cuda
from p4480_tangent import (TAGS,METHODS,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,
    save,check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center)
from p4480_cuda import ARMS,I,loc,MODES
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f65f5be68513f4875e621ec05ad52ed36663a51abdf7b1af7dc0b83eacbba34d'
RULE=('Actual BF16 mask. Require base/self exact terminal states through hs40 and first 15 scores. End primary, '
 'early secondary. Full z restoration vs RMS matched rolled column within 5%, support if alignment gain >=.05 '
 'with family lower >0. Restore only predicted top 128 terms of the single 9998 up row by subtracting observed '
 'sum wj*dxj on frozen indices from native u, round BF16. Require recovery 1-SSE/energy of up change >.25, '
 'gain >=.05 over each equally sized natural, weight and shuffled list, family lower>0. Top32 descriptive. '
 'Distinguish predicted amount only versus direct amount, true full up, full product. Report all strict baseline '
 'flower first losses, gains, new losses. No per-test target selection. No new data claims, no persistent edits. ')
def design():
    return tan.study(__file__,'causal','P4480 词尾与前段的双头值阻断和第 9998 单元上投影分项恢复',
       '仅依据自然轨迹选择少量输入项，能比固定大权重更好地恢复单元变化。','原生末列定域遮蔽，单元内比较项恢复与预报量补偿。',
       RULE+tan.RULE,dict(seed=4440,parent=REF,lock=file_sha(tan.D/'locked.npz'),arms=ARMS),
       ['p4480_tangent.py','p4480_cuda.py'])
def prior():
    need(file_sha(tan.D/'index.json')==REF and read(tan.D/'conclusion.json')['lock']==file_sha(tan.D/'locked.npz'),'forecast')
    for m in [tan,paths,sent,ctl]:b.prior(m)
def run(q,s):
    save(D/'questions.json',q)
    cuda.cuda(D,q,dict(np.load(tan.D/'locked.npz')))
def test(a,y,z,f):
    return flow.prev.test_forecast(*(v.reshape(len(f),-1).astype(float) for v in (a,y,z)),f)
def align(a,b,f):return flow.alignment(a,b,f)
def contrast(x,y,f):
    return flow.prev.ratio(x,y,f)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];N=len(rows);fam=np.array([u['family'] for u in rows])
    need(tan.masks(rows)[1].any(1).all() and q==read(D/'questions.json'),'set')
    old=dict(np.load(tan.D/'locked.npz'));data=dict(np.load(D/'block34.npz'))
    raw=np.load(D/'scores.npy');y=center(raw);effect=y-y[:,:1]
    pick=b.color(raw.reshape(-1,16),q).reshape(N,-1)
    need(np.isfinite(raw).all(),'scores')
    for j in [0,1]:need(np.array_equal(raw[:,j,:15],np.load(sent.D/'main_base.npz')['scores'][:,:15]),'base')
    x=f64(data['x']);g,u,z,pre=[f64(data[k]) for k in ['gate','up','z','raw']]
    na=np.load(sent.D/'main_address.npz')
    for k in ['x','gate','up','z']:need(np.array_equal(na[k],data[k][:,0]),k)
    ident=np.stack([pred.identify(q,v) for v in x.transpose(1,0,2)],1)
    if first:np.save(D/'identity.npy',ident)
    need(np.max(abs(ident-np.load(D/'identity.npy')))<1e-8,'identity')
    strict=np.array([v['strict'] is True for v in read(sent.D/'natural.json') if v['stage']=='main'])&np.array([r['field']=='flower' for r in rows])
    need(strict.sum()==176,'strict')
    changed=pick!=pick[:,:1];stats=[];rep={}
    for j,tag in enumerate(TAGS):
        i=loc(tag);block=effect[:,i];den=u[:,i]-u[:,0]
        seg=slice(i,i+len(MODES));need(np.all(pre[:,seg]==pre[:,i,None]) and np.all(g[:,seg]==g[:,i,None]),'pre')
        need(np.array_equal(u[:,loc(tag,'U')],u[:,0]) and np.array_equal(z[:,loc(tag,'Z')],z[:,0]),'restored')
        need(np.array_equal(z[:,i],z[:,loc(tag,'roll')]),'roll')
        detail=rep[tag]={};table=detail['forecast']={}
        estimate=old['estimate'][j];direct=old['direct'][j]
        for k,(name,y0) in enumerate([('gate',g),('up',u),('z',z)]):
            table[name]=test(y0[:,i]-y0[:,0],estimate[:,k],direct[:,k],fam)
        table['color']=test(block,old['color'][j],np.zeros_like(block),fam)
        table['x']=test(x[:,j+1]-x[:,0],old['dx'][j],np.zeros_like(x[:,0]),fam)
        lost=(ident[:,0,1]>0)&(ident[:,j+1,1]<=0)
        actual=ident[:,j+1,2];a=(estimate[:,5]==actual)&lost;ref=(ident[:,0,2]==actual)&lost
        gain=contrast(a.astype(float)-ref,lost,fam)
        detail['rival']=dict(events=int(lost.sum()),hits=int(a.sum()),baseline=int(ref.sum()),gain=gain,
                      passed=bool(lost.sum()>=20 and gain[0]>=.1 and gain[1]>0))
        rms=np.sqrt(np.mean(data[tag+'dose'].astype(float)**2,0));ratio=float(rms[1]/max(rms[0],1e-15))
        gain=align(effect[:,loc(tag,'roll')]-effect[:,loc(tag,'Z')],block,fam)
        detail['restore']=dict(dose=ratio,gain=gain,passed=bool(abs(ratio-1)<.05 and gain[0]>=.05 and gain[1]>0))
        err=lambda key:(u[:,loc(tag,key)]-u[:,0])**2
        quality=contrast(den**2-err('dynamic'),den**2,fam)
        comp={k:contrast(err(k)-err('dynamic'),den**2,fam) for k in METHODS[1:]}
        detail['coordinates']=dict(R=quality,control_gain=comp,passed=bool(quality[0]>.25 and all(v[0]>=.05 and v[1]>0 for v in comp.values())))
        for k in MODES:
            t=loc(tag,k)
            recovery=contrast(den**2-err(k),den**2,fam)
            a=align(block-effect[:,t],block,fam)
            stats.append(dict(span=tag,arm=k,up=recovery[0],u_lo=recovery[1],u_hi=recovery[2],color=a[0],c_lo=a[1],c_hi=a[2],
                changed=int(changed[:,t].sum()),lost=int((strict&changed[:,t]).sum()),rescued=int((strict&changed[:,i]&~changed[:,t]).sum()),
                new=int((strict&~changed[:,i]&changed[:,t]).sum())))
    tab=[dict(id=v['case_id'],name=v['noun'],field=v['field'],taxon=v['taxon'],strict=bool(strict[i]),choices=pick[i].tolist(),
       gate=g[i].tolist(),up=u[i].tolist(),z=z[i].tolist(),identity=ident[i].tolist()) for i,v in enumerate(rows)]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
