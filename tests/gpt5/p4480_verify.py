"""Integrity and numeric replay. No new model calls."""
import p4473_verify as audit, p4480_causal as m
from p4480_causal import (tan,paths,sent,ctl,fit,src,np,need,read,save,file_sha,check_write,lines,HERE,BASE,
    threadpool_limits,TAGS,MODES,METHODS,loc,flow)
def bits(x):return audit.bits(x).astype(float)
def audit_prediction(q):
    locked=np.load(tan.D/'locked.npz')
    up=np.load(sent.D/'main_address.npz')
    W=np.array([bits(up[k+'_row']) for k in ['gate','up']]).T
    x=bits(up['x']);dx=locked['dx'].astype(float)
    writes=locked['writes']
    norm=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    err=norm(writes.sum(0),dx@W)
    need(err<.002 and norm(locked['estimate'][:,:,:2],dx@W)<1e-8,'account')
    parts,res,w,eps=tan.direct(q)
    base=tan.baseline(parts,res,w,eps)
    need(np.allclose(locked['direct'],tan.forecast(q,x,base),atol=1e-9),'direct')
    need(np.max(abs(locked['source'].sum(0)-tan.tangent_read(parts.sum(0),res,w,eps,W)))<1e-8,'sources')
    need(norm(locked['source'][0],writes[0])<.01,'first head')
    return dict(account=err,first=norm(locked['source'][0],writes[0]),levels=locked['errors'].tolist())
def audit_gpu(q):
    sel=tan.masks(q['cases']);hs=bits(np.load(m.D/'block28.npz')['heads'])
    a,v,reg=paths.source(28);errors=[]
    for j in range(3):
        xx=v if j==0 else np.where(sel[j-1,:,:,None],0.,v)
        errors.append(float(np.linalg.norm((a[:,:1]@xx)[:,0]-hs[:,j])/np.linalg.norm(hs[:,j])))
    need(max(errors)<.01,'V mask')
    for l in paths.HEAD:
        need(np.array_equal(np.load(m.D/f'block{l}.npz')['heads'][:,0],np.load(sent.D/f'main_{l}.npz')['head'][:,:128]),'heads')
    arr=np.load(m.D/'block34.npz');locked=np.load(tan.D/'locked.npz');na=np.load(sent.D/'main_address.npz')
    x,g,raw,u,z=[bits(arr[k]) for k in ['x','gate','raw','up','z']]
    ids=[0,loc('end'),loc('early')]
    for k,w in [('gate',g),('up',raw)]:
        ref=x@bits(na[k+'_row'])
        errors.append(float(np.linalg.norm(ref-w[:,ids])/np.linalg.norm(ref)))
    value=g/(1+np.exp(-g))*u
    # Reconstruct the masked row with double precision terms, bound possible BF16 rounding.
    worst=0.
    for j,tag in enumerate(TAGS):
        i=loc(tag);value[:,loc(tag,'Z')]=value[:,0]
        changes=(x[:,0]-x[:,j+1])*bits(na['up_row'])
        for key in ['top32',*METHODS,'predicted','direct']:
            if key in ('predicted','direct'):
                diff=-locked['estimate' if key=='predicted' else 'direct'][j,:,1]
            else:
                rank=locked['rank'][j,:,0 if key=='top32' else METHODS.index(key),:32 if key=='top32' else 128]
                diff=np.take_along_axis(changes,rank,1).sum(1)
            ref=raw[:,i]+diff
            worst=max(worst,float(np.max(abs(u[:,loc(tag,key)]-ref)/np.maximum(1.e-3,abs(ref)))))
    errors.append(float(np.linalg.norm(value-z)/np.linalg.norm(z)))
    need(worst<.005 and max(errors)<.01,'up and product')
    choice=audit.decisions(np.load(m.D/'scores.npy'),q)
    need(choice.tolist()==[v['choices'] for v in lines(m.D)],'readout')
    lookup=read(fit.D/'anchors.json')['latin']
    ix=np.array([lookup.index(v['taxon']) for v in q['cases']])
    W=np.load(ctl.D/'X.npy').reshape(2,340,-1).sum(0)
    identity=np.load(m.D/'identity.npy')
    for j in range(3):
        y=x[:,j]@W.T
        y[np.arange(len(ix)),ix]=-np.inf
        need(np.array_equal(y.argmax(1),identity[:,j,2]),'rival')
    return dict(errors=errors,rounding=worst,choices=choice.size)
import p4480_relay as failed,p4480_relay2 as relay,p4480_bridge as br
def audit_bridge(q):
    a=np.load(br.D/'block34.npz')
    u,g,z=[bits(a[k]) for k in ['up','gate','z']]
    err=float(np.linalg.norm(g/(1+np.exp(-g))*u-z)/np.linalg.norm(z))
    need(err<.01,'product2')
    it=np.load(relay.D/'sets.npz');history=read(br.D/'conclusion.json')
    for l in [28,30]:
        need(np.array_equal(np.load(br.D/f'block{l}.npz')['heads'],np.load(m.D/f'block{l}.npz')['heads']),'blocked')
    rmax=0.
    for j,k in enumerate(TAGS):
        order=abs(it['dp'][j]*it['grad'][j])
        need(np.all(order[:,1:]<=order[:,:-1]),'ranking')
        for key in br.MODES[1:-1]:
            ids=it[key][j];need(ids.min()>=0 and ids.max()<17408 and np.diff(np.sort(ids,1),axis=1).all(),'set')
        for t,key in enumerate(br.MODES[1:],1):
            y=u[:,br.loc(k,key)]-u[:,br.loc(k)]
            yhat=it['changes'][j,:,t]
            R=1-((y-yhat)@(y-yhat))/(y@y)
            rmax=max(rmax,float(abs(R-history[k]['predict'][key][0])))
    need(rmax<1e-10,'predictions')
    choices=audit.decisions(np.load(br.D/'scores.npy'),q)
    need(choices.tolist()==[row['choices'] for row in lines(br.D)],'relay choices')
    return dict(product=err,worst=rmax,choices=choices.size)
def stop(mod):
    v=read(mod.D/'index.json');pf=read(mod.PF);tag=mod.ROOT.name
    need(v['state']=='failed' and '23674880' in v['error'] and not (mod.D/'sets.npz').exists(),'failed stage')
    need(v['files']==src.inventory(mod.D) and v['run_id'] is None,'failed index')
    need(audit.digest(mod.design()[0])==audit.digest(read(mod.ROOT/'plan.json'))==pf['plan_sha256'],'failed plan')
    return dict(receipt=file_sha(mod.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],matches=len(pf['matches']),
        historical=len(pf['historical_matches']),bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()),
        state='failed',index=file_sha(mod.D/'index.json'),start=v['start'],end=v['end'])

import p4480_review as review
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    stats={};last=''
    for mod in [tan,m,failed,relay,br,review]:
        v=stop(mod) if mod is failed else audit.stage(mod)
        stats[mod.ROOT.name]=v
        need(v['start']>last,'chronology');last=v['end']
        need(all(x['reasons']==['shared_domain'] for x in read(mod.PF)['matches']),'duplicates')
        if mod is failed:continue
        _,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'score '+mod.ROOT.name)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    need(file_sha(tan.LAST/'verification_all.json')==tan.REF,'prior')
    need(file_sha(tan.D/'locked.npz')==read(m.D/'selection.json')['lock'] and file_sha(relay.D/'sets.npz')==read(br.D/'selection.json')['lock'],'locks')
    report=dict(stages=stats,code=file_sha(HERE/'p4480_verify.py'),previous=tan.REF,
       bytes=sum(v['bytes'] for v in stats.values()),prediction=audit_prediction(q),causal=audit_gpu(q),relay=audit_bridge(q))
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,report)
    need(read(dest)==report,'manifest')
    print('verified',file_sha(dest))
if __name__=='__main__':main()
