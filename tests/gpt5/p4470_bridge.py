"""Read the changing span at each layer through the same B28/H6 V edge. No decoding labels as features."""
import p4470_transfer as tr,p4470_cuda as engine,p4470_heads as h
from p4470_heads import (np,BASE,read,save,need,file_sha,HERE,validate_plan,b,src,execute,threadpool_limits,f64,check_write)
ROOT=BASE/'bridge';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='ff91f560d254417709d81a0790ffa71deea7d1393fc41d54d80dfd51c5ae4695'
RULE=('P4470 after observing H6 effect. Same 336 natural eligible directional contrasts, no new blind claim. '
 'Measure B28/H6 cue-V changes obtained at each hs0..28 from actual entire aligned name span '
 '(organ control uses P), with B28 frozen pre-attn norm and V projection. Own attention unchanged. '
 'Inject early donor minus own V difference, and remove it from donor V, on cue only. Hs28 exact native '
 'boundary. Matched norm cyclic coordinate shift at 28, and 9998 reset on native cueV. Need exact '
 'natural partial stored positions, hs25 full, transfer base/all/h6/cueV scores, complement controls. '
 'Signed projection, relative RMS on change of first donor-own margin vs native cueV, not all, plus '
 'V-coordinate discrepancy and U9998. Primary new pairs, known replication and weak organ descriptive. '
 'Gate both NP and PN: >=20 pairs pooled and native cueV projection vs all >=.05 both; '
 'early usable if >=.5 projection vs cueV, rel RMS<=.75, removal loss>=.5, beat rolled projection '
 'by .10 with positive paired 95% lower bound for advantage. 4000 draws by pair, seed 4470. '
 'Assess input and first persistent index (all later pass) descriptively, no multiple test claims. '
 'Same ordinal name frame. No earlier-state decoding impossibility inferred if fails. '
 'CUDA BF16 SDPA 2400s 12GiB GPU, 9GiB RAM, 5GiB disk.')
def design():
    q=tr.data()
    arms=['base','all','h6','cueV','roll','resetV']+[p+str(i) for p in ('add','sub') for i in range(29)]
    s=dict(source=REF,arms=arms,seed=4440)
    plan,_,_=h.make(__file__,['p4470_transfer.py','p4470_natural.py','p4470_focus.py','p4470_cuda.py','p4440_order.py'],
        'P4470 物名及部位从整段词嵌入到 B28 第6头的逐层固定值读取与互补干预',
        '用同一个值投影读取早层自然状态差，可否恢复物名作用并影响第9998单元。',RULE,'bridge',q,s)
    plan['dataset']['exposure']='Development only, P4470 transfer contrasts previously seen, aligned multi-token trajectories unavailable.'
    plan['family_ids']=['plant-4470-modal-flower','plant-alias-organ']
    plan['acquisition']['capture'].update(layers=list(range(41)),readouts=['noun','part','answer'],
        boundary='hs00..28 aligned span, frozen B28/H6 V changes, B34/U9998, hs40 final')
    validate_plan(plan)
    return plan,q,s
def prior():
    need(file_sha(tr.D/'index.json')==REF,'source')
    b.prior(tr);tr.prior()
class Trace(tr.Verify):
    def inputs(self,net,old,t,log):
        final,meta=super().inputs(net,old,t,log)
        ins=[old.inputs(net,self.rows[i:i+8]) for i in range(0,len(self.rows),8)]
        X=[x[0] for x in ins];pos=t.cat([x[3] for x in ins]);del ins
        self.zone_all=t.from_numpy(self.cue).cuda()
        self.span=[]
        np.save(D/'scope.npy',self.cue)
        for l in range(29):
            if l==25:need(all(t.equal(u,v) for u,v in zip(X,final,strict=True)),'prefix')
            src=np.load(tr.n.D/f'main_hs{l:02d}.npy',mmap_mode='r')
            Y=t.cat(X)
            need(np.array_equal(old.bits(Y[t.arange(len(Y),device='cuda')[:,None],pos]),src[self.orig]),'raw'+str(l))
            z=Y[self.zone_all]
            self.span.append(z)
            np.save(D/f'span{l:02d}.npy',old.bits(z))
            del Y
            if l==28:break
            if l==25:
                # Keep original prefix for the counterfactual runs.
                X=list(final)
            with net.block(l) as layer:
                X=[old.apply(layer,x,*m) for x,m in zip(X,meta)]
            if l%4==3:
                check_write(D,3*2**30)
                log('span'+str(l+1),l+1,28)
        return final,meta
    def start(self,t,l,layer):
        super().start(t,l,layer)
        if l!=28:return
        out=[]
        for raw in self.span:
            n=len(raw);pad=(-n)%512
            x=t.nn.functional.pad(raw,(0,0,0,pad)).reshape(-1,64,5120)
            out.append(t.cat([layer.self_attn.v_proj(layer.input_layernorm(y))[:,:,128:256].reshape(-1,128)
                for y in x.split(8)])[:n].contiguous())
        self.span=None
        self.Vhist=t.stack(out)
        np.save(D/'Vhist.npy',self.old.bits(self.Vhist))
        self.offset=0
    def context(self,t,l,j,raw,Q,K,V,mask):
        super().context(t,l,j,raw,Q,K,V,mask)
        if l!=28:return
        v=V[:,6];zone=self.zone
        orig=v[zone];n=len(orig)
        hs=self.Vhist[:,self.offset:self.offset+n];self.offset+=n
        need(t.equal(hs[-1],orig),'pre-norm V')
        grid=t.zeros((29,8,64,128),dtype=t.float32,device='cuda')
        grid[:,zone]=hs.float()
        delta=grid[:,self.flip]-grid
        other=v[self.flip]
        add=(v[None].float()+delta).to(v.dtype)
        sub=(other[None].float()-delta).to(v.dtype)
        add[28]=other;sub[28]=v
        self.val=t.cat([v.expand(4,-1,-1,-1),(v.float()+delta[-1].roll(1,-1)).to(v.dtype)[None],
            other[None],add,sub])
    def mix(self,t,l,j,beg,last,keys,vals):
        if l!=28:return
        v=self.V[:,6]
        for k in range(max(3,beg),last):
            if k==3:change=v[self.flip]
            else:change=self.val[k]
            vals[k-beg,:,6]=t.where(self.zone[:,:,None],change,v)
    def product(self,t,l,j,mid,G,U,mod):
        for x in [G,U]:x[:,5,9998]=x[:,0,9998]
    def end(self,t,l,out,old):
        super().end(t,l,out,old)
        if l==28:need(self.offset==self.Vhist.shape[1],'scope')
        if l>=28:
            need(t.equal(out[:,34],out[:,3]) and t.equal(out[:,63],out[:,0]),'complements')
def run(q,s):
    rows=q['cases']
    need(len(rows)%8==0 and len(s['arms'])==64,'counts')
    key=h.flag({k:({l:h.ALL for l in range(25,40)} if k=='all' else {28:[6]} if k=='h6' else {}) for k in s['arms']})
    z=Trace(rows,new=True)
    engine.run(q,D,key,key,{},inputs=z.inputs,extra=z)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];names=s['arms']
    y=np.array([v['gold'] for v in rows]);target=y[np.arange(len(y))^1]
    raw=np.load(D/'scores.npy');orig=read(tr.D/'selection.json')['arms']
    need(np.array_equal(raw[:,:4],np.load(tr.D/'scores.npy')[:,[orig.index(a) for a in names[:4]]]),'anchors')
    need(np.array_equal(raw[:,[34,63]],raw[:,[3,0]]),'ends')
    d=h.margin(raw,y,target)
    z=f64(np.load(D/'z.npy'));z-=z[:,:1].copy()
    hits=b.color(raw.reshape(-1,16),q).reshape(d.shape)
    mask=np.load(D/'scope.npy');i=np.where(mask)[0]
    ids=np.zeros_like(mask,dtype=int);ids[mask]=np.arange(len(i))
    mate=ids[np.arange(len(mask))^1][mask]
    need((mate[mate]==np.arange(len(i))).all(),'mates')
    a=np.load(D/'Vhist.npy',mmap_mode='r')
    v=f64(a[-1]);dv=v[mate]-v
    norms=np.zeros((len(rows),30))
    np.add.at(norms[:,-1],i,(dv**2).sum(1))
    for l in range(29):
        t=f64(a[l])
        np.add.at(norms[:,l],i,((t[mate]-t-dv)**2).sum(1))
    stats=[];result={}
    ids=np.array([r['pair'] for r in rows])
    for panel in ['new','known','organ']:
        pool=np.array([r['panel']==panel for r in rows])
        valid=len(set(ids[pool]))>=20
        passed=np.ones(29,bool)
        res={}
        for order in ['NP','PN','both']:
            sub=pool&np.array([order=='both' or r['order']==order for r in rows])
            x=d[sub];ref=x[:,3];un=z[sub];u=un[:,3]
            def p(A,B):return A.T@B/(B@B)
            need(ref@ref>0,'support')
            proj=p(x,ref);urel=p(un,u) if u@u>0 else None
            rel=np.linalg.norm(x-ref[:,None],axis=0)/np.linalg.norm(ref)
            vv=norms[sub].sum(0)
            keys,idx=np.unique(ids[sub],return_inverse=True)
            emp=np.zeros((len(keys),30))
            mat=np.column_stack([x[:,6:35]-x[:,4:5],ref])*ref[:,None]
            np.add.at(emp,idx,mat)
            boot=np.random.default_rng(4470).multinomial(len(keys),np.ones(len(keys))/len(keys),4000)@emp
            lo=np.quantile(boot[:,:29]/boot[:,-1:],.025,axis=0) if min(boot[:,-1])>0 else [None]*29
            base=p(ref,x[:,1])
            if order!='both':valid&=bool(base>=.05)
            for l in range(29):
                k=6+l
                ok=proj[k]>=.5 and rel[k]<=.75 and 1-proj[35+l]>=.5 and proj[k]-proj[4]>=.1 and lo[l] is not None and lo[l]>0
                if order!='both':passed[l]&=bool(ok)
                stats.append(dict(panel=panel,order=order,n=int(sub.sum()),pairs=len(keys),layer=l,
                    projection=float(proj[k]),rel=float(rel[k]),loss=float(1-proj[35+l]),roll=float(proj[4]),
                    lo=None if lo[l] is None else float(lo[l]),vrms=float(np.sqrt(vv[l]/vv[-1])),
                    unit=None if urel is None else float(urel[k]),hit=int((hits[sub,k]==target[sub]).sum()),ok=bool(ok)))
            res[order]=dict(n=int(sub.sum()),pairs=len(keys),ref=float(base),roll=float(proj[4]),reset_loss=float(p(x[:,3]-x[:,5],x[:,1])),
                ref_hit=int((hits[sub,3]==target[sub]).sum()),reset_hit=int((hits[sub,5]==target[sub]).sum()))
        result[panel]=dict(signal=valid,input=bool(valid and passed[0]),metrics=res,
           persistent=next((l for l in range(29) if valid and passed[l:].all()),None),both=np.where(passed)[0].tolist())
    tab=[dict(case_id=x['case_id'],panel=x['panel'],order=x['order'],own=int(y[j]),target=int(target[j]),
        first=hits[j].tolist(),changes=d[j].tolist(),unit=z[j].tolist()) for j,x in enumerate(rows)]
    return result,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,5)
