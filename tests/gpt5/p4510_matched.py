"""P4510 follow-up. Out-of-family selection, up vs gate with matched output displacements."""
from p4510_field import *
RB=BASE10/'matched';DB=RB/'local'
NAMESB=['F','T']+[k+'_'+a for k in ('all','static','weighted','energy','roll','weighted_holdUp','weighted_holdGate','trio','up','gate',
        'lowUp','lowGate','turn','capGate','capUp') for a in ('copy','restore')]
def proposal(plan):
    return dict(phase=4510,scope=SCOPE10,receipt=None,parent=digest(plan),input=file_sha(D10/'index.json'),
        score=file_sha(BASE10/'scores'/'local'/'index.json'),code=file_sha(Path(__file__)),arms=NAMESB,
        purpose='Follow-up chosen after observed dose gap and static selection. Exposed only. Is stronger effective up response solely due to dose? Does response-weighted selection improve transfer?',
        method='Same computation as field. At each B31..33, other families card only RMS of native dz(T-F) per product times norm of effective trio up rows projected on down column (weighted) or times down column norm (energy). Top 128. Apply to both frames, both precisions without same-family training. Compare to static, energy and realized M displacement rolled. Restore original recipient trio up or gate in weighted arms.',
        factors='At B34 use actually delivered M deltas from up and gate arms. At each question and direction rescale each delta before residual add to min(up,8*gate) primary or min(up,gate) secondary, zero both for missing. Rotate capUp by one residual channel for control. Recompute layers 35..39. No claim of native factors from scaled directions.',
        rule='All 16 ten cells. Weighted vs all requires R>.1 and R advantage>=.05 lower>0 against static, energy, roll and matched roll RMS [.95,1.05]. CapUp vs trio requires R>.1 and advantage>=.05 lower>0 vs capGate and turn. Match delivered M RMS [.95,1.05], nonzero coverage >=95% of all exposures per frame and direction (86/2720 zero native gate known). Low pair descriptive. Family bootstrap 4000 seed4475. Report first choice joint and natural alias controls. No new lockbox or storage conclusion.',
        resources='CUDA 2700 seconds, 1800MiB disk check. Input replay exact BF16 15 scores and tail32 <1e-4: F/T, all, static, trio, up, gate.')
def selection(q,l):
    r=np.load(D10/f'rank{l}.npz')
    ff=np.tile(fam(q).repeat(8),2)
    z=np.load(D10/f'z{l}.npy',mmap_mode='r')
    a=f64(z[:680]).astype(float)
    dz2=(a[:,1]-a[:,0])**2
    main=np.linalg.norm(r['projection'][3:].astype(float),axis=0);norm=r['norm']
    out=np.empty((N,3,128),np.int64);out[:,0]=r['order'][:128]
    for h in np.unique(ff):
        sel=ff[:680]!=h
        rms=np.sqrt(dz2[sel].mean(0))
        for j,p in enumerate([main,norm],1):
            out[ff==h,j]=np.argsort(-rms*p,kind='stable')[:128]
    need(len(set(ff))==44 and np.array_equal(out[:680],out[680:]),'family partition')
    return out
def editb(t,layer,x,l,idx,detail):
    if l>34:return x+layer.mlp(layer.post_attention_layernorm(x))
    ml=layer.mlp;m=layer.post_attention_layernorm(x)
    g=ml.gate_proj(m);u=ml.up_proj(m);z=ml.act_fn(g)*u
    M=ml.down_proj(z)[:,:32].contiguous()
    if l<34:
        donor=z[:,:2].flip(1)
        for a,j in [(4,0),(6,1),(8,2),(12,1),(14,1)]:
            col=idx[:,j,None,:].expand(-1,2,-1)
            z[:,a:a+2].scatter_(2,col,donor.gather(2,col))
        out=ml.down_proj(z)[:,:32].contiguous()
        out[:,2:4]=M[:,:2].flip(1)
        diff=out[:,6:8].float()-M[:,6:8].float()
        out[:,10:12]=(M[:,10:12].float()+diff.roll(1,2)).to(x.dtype)
        detail.append(((out.float()-M.float()).square().sum(2),))
    else:
        need(t.equal(x[:,6:8],x[:,12:14]) and t.equal(x[:,6:8],x[:,14:16]),'weighted duplicate')
        need(t.equal(x[:,16:32],x[:,:2].repeat(1,8,1)),'recipient')
        gs=g[:,:32,TRIO];us=u[:,:32,TRIO];zs=z[:,:32,TRIO]
        go=gs[:,:2];uo=us[:,:2]
        z[:,12:14,TRIO]=ml.act_fn(gs[:,12:14])*uo
        z[:,14:16,TRIO]=ml.act_fn(go)*us[:,14:16]
        z[:,16:18,TRIO]=zs[:,:2].flip(1)
        z[:,18:20,TRIO]=ml.act_fn(go)*uo.flip(1)
        z[:,20:22,TRIO]=ml.act_fn(go.flip(1))*uo
        out=ml.down_proj(z)[:,:32].contiguous()
        base=M[:,:2].float()
        du=out[:,18:20].float()-base;dg=out[:,20:22].float()-base
        nu=du.norm(dim=2,keepdim=True);ng=dg.norm(dim=2,keepdim=True)
        low=t.minimum(nu,ng);cap=t.minimum(nu,ng*8)
        vu=du/nu.clamp_min(1e-15);vg=dg/ng.clamp_min(1e-15)
        for a,change in [(22,low*vu),(24,low*vg),(26,cap*vu.roll(1,2)),(28,cap*vg),(30,cap*vu)]:
            out[:,a:a+2]=(base+change).to(x.dtype)
        dose=(out.float()-M.float()).square().sum(2)
        residual=((x[:,:32]+out).float()-(x[:,:32]+M).float()).square().sum(2)
        detail.append((dose,gs.float(),us.float(),zs.float(),residual))
    return x[:,:32]+out
@threadpool_limits.wrap(limits=3)
def compute_b(q):
    d=DB;t,old,log=gpu_entry(d)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        peerid=t.arange(8,device='cuda')^2;dr=[];saveall={}
        for l in range(40):
            quota(d);cache=[];nat=[];fp=[];ix=None
            if l==28:Y=t.cat([s[:,-1:].repeat(1,32,1) for s in states]).float()
            if l==31:
                a=t.from_numpy(np.load(D/'step30.npy')[:,1].copy()).cuda().view(t.bfloat16)
                ends=list(a.repeat(1,16,1).split(8));del a
                Y=Y[:,:2].repeat(1,16,1)
            if 31<=l<=33:ix=t.from_numpy(np.load(d/f'ids{l}.npy')).cuda()
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:continue
                    Q,K,V=net.qkv(layer,raw,rot);peer=None
                    if l in HEAD:
                        peer=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)[:,:,-1].reshape(8,5120)[peerid].contiguous()
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),peer))
                    if l>=31:
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                        x=tr.pack(t,ends[j])+att.o_proj(tr.pack(t,h))
                        ends[j]=editb(t,layer,x,l,None if ix is None else ix[j*8:j*8+8],nat)[:,:32].contiguous()
                        if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural terminal')
                if l>=28:
                    x=post32(t,net,layer.float(),Y,meta,cache,l,dr,None,None)
                    if l<31:Y=t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in x.split(80)])
                    else:Y=t.cat([editb(t,layer,u,l,ix[j*80:j*80+80] if ix is not None else None,fp) for j,u in enumerate(x.split(80))])
                    del x
                    cache.clear();need(t.isfinite(Y).all(),'finite')
                if 31<=l<=34:
                    for mode,items in [('native',nat),('tail32',fp)]:
                        for key,data in zip(['dose'+str(l),'gate','up','product','residual'],zip(*items)):
                            saveall[mode+'_'+key]=t.cat(data).cpu().numpy()
                    if l==34:np.savez(d/'detail.npz',**saveall)
                if l%4==0 or l>=26:log('B'+str(l),l+1,41)
        tr.finish(d,t,net,t.cat(ends),Y);log('done',41,41)


def checkb():
    a=np.load(DB/'scores.npz');c=np.load(D10/'scores.npz');r={}
    for k in ['native','tail32']:
        e=float(abs(a[k][:,[*range(6),*range(16,22)],:15]-c[k][:,[*range(6),*range(22,28)],:15]).max())
        need(np.isfinite(a[k]).all() and e<(1e-12 if k=='native' else 1.e-4),k+' anchor '+str(e))
        r[k]=e
    return r
def verifyb(plan):
    ix=read(DB/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(DB) and ix['plan']==file_sha(RB/'offline_plan.json')==digest(proposal(plan))
         and ix['anchors']==checkb(),'matched index')
    return ix
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check']);a=arg.parse_args().action
    p,q=preflight();verify10(p);plan=proposal(p)
    if a=='local':
        RB.mkdir(exist_ok=True);b.host.freeze(RB/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            DB.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(DB))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                for l in (31,32,33):np.save(DB/f'ids{l}.npy',selection(q,l))
                compute_b(q);ix['anchors']=checkb();ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(DB),end=parent.now());save(DB/'index.json',ix)
    print(parent.now(),verifyb(p)['anchors'],file_sha(DB/'index.json'))
if __name__=='__main__':main()
