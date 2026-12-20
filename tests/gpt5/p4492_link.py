"""B31-33 and 9998 conditional clamping with explicit terminal attention source attribution."""
from p4492_base import *
import p4492_path as path,p4492_white as priorwhite
ROOT=BASE/'link';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR=priorwhite.PAR
ARMS=['base','self','full','noG','noU','cut','unit','cutunit','noGunit','noUunit','bridge','rot',
      'early','b34','late','att','noN','onlyN','noP','onlyP','exact','exactcut','exactunit']
L=len(ARMS);idx=ARMS.index
def prior():priorwhite.prior()
def design():
    return plan92(__file__,'link','三块与单元9998的条件依赖及非物名注意力来源',
       '9998 传递部分三块响应，其他位置也影响固定物名读入量的颜色效应。',
       '同一信号，交叉钳制总乘积或单支及9998，回填该单元与错列对照。分别去掉物名、部位和剩余注意力响应。',
       'New interventions on P4492 path. Cross natural G,U or GU clamps with B34 unit clamped natural. '
       'Primary controlled difference (full-unit)-(cut-cutunit), and transplant full unit into cut vs '
       'same delta on 15391 matched by down norm (RMS .95..1.05). Both controlled projection '
       'and bridge gain, excess >=.025 lower>0 both part and interaction in BF16 and tail32, both forms. '
       'Also white vs residual, natural z. Only terminal output updates, no claim of unique path. '
       'Remove A or source contributions of prompt N, P or complement excluding pinned heads with '
       'conditional attention weights. Explicit probability computation float32; in BF16 use difference '
       'added to native output. Other than N matters more if loss >=.05 and exceeds N by .025 lower>0. '
       'Also remaining MLP clamped B28..30, B34, B35..39. Repeat D with exact head subtraction in '
       'FP32 tail for full, cut and unit; compare projected effects tolerance .01. Shared arms exact '
       'first 15 native and 1e-4 FP32 max error. Known material, family bootstrap 4000 seed4475. '
       'CUDA 2700s 72MiB.',
       dict(parent=PAR,arms=ARMS),['p4492_predict.py','p4492_path.py','p4492_white.py'],True)
def regions(t,rows):
    z=np.zeros((len(rows),2,64))
    for i,row in enumerate(rows):
        for k,name in enumerate(['N','P']):
            for j in row['spans'][name]:
                z[i,k,64-len(row['ids'])+j]=1.
    need(z.sum(1).max()==1 and z.sum(2).min()>0 and z[:,:,-1].sum()==0,'span')
    return t.tensor(z,device='cuda',dtype=t.float32)
def attcut(t,x,q,k,v,last,mask,reg,l,scale):
    # Native SDPA is kept for each arm. Compute only the change of selected terms explicitly.
    h=x.shape[0];keys=k.float()
    q=q[:,:,[0,16,17,18,19]].float()
    scores=q@keys.transpose(-2,-1)
    scores[:,:,:,-1]=(q*last[:,:,[0,16,17,18,19]].float()).sum(-1)
    w=(scores*scale).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
    reg=reg[:,None,[0,0,1,1]]
    changes=(((w[:,:,1:]-w[:,:,:1])*reg)@v.float()).transpose(1,2).reshape(h,4,-1)
    if l in HEAD:
        start=128*HEAD[l];changes[:,:,start:start+256]=0
        pin=x[:,15:20,start:start+256].clone()
    x[:,15]=x[:,0]
    x[:,16:20:2]=x[:,16:20:2].float()-changes[:,::2]
    x[:,17:20:2]=x[:,:1].float()+changes[:,1::2]
    if l in HEAD:x[:,15:20,start:start+256]=pin
    return x
def slopes(t,ml,l):
    if l==34:return ml.down_proj.weight[:,[9998,15391]].float().norm(dim=0)
def product(t,ml,x,l,sel,unit,amp):
    a=ml.act_fn(ml.gate_proj(x));u=ml.up_proj(x)
    if l in (31,32,33):
        for j in [3,5,7,8,10,11,21]:a[:,j]=a[:,0]
        for j in [4,5,7,9,10,11,21]:u[:,j]=u[:,0]
    z=a*u
    if 28<=l<=30:z[:,12]=z[:,0]
    if l>=35:z[:,14]=z[:,0]
    if l==34:
        z[:,13]=z[:,0]
        for j in [6,7,8,9,22]:z[:,j,9998]=z[:,0,9998]
        diff=z[:,2,9998].float()-z[:,5,9998].float()
        z[:,10,9998]=z[:,2,9998]
        old=z[:,11,15391].float().clone()
        z[:,11,15391]=old+diff*sel[0]/sel[1]
        amp.append(t.stack([diff*sel[0],(z[:,11,15391].float()-old)*sel[1]],1))
        unit.append(z[:,:L,9998].clone())
    return ml.down_proj(z)
def extend(t,net,layer,X,meta,cache,l,unit,amp,reg,d):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v,pin)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1)
        z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        out=out.transpose(1,2).reshape(8,L,-1)
        if pin is not None:
            h=128*HEAD[l];out[:,:,h:h+256]=pin.float()
            out[:,20:23,h:h+128]=pin[:,:1,:128].float()-d[8*i:8*i+8,None]
        keep.append(attcut(t,out,q0,k,v,k0,mask,reg[8*i:8*i+8],l,att.scaling))
    y=X+att.o_proj(t.cat(keep))
    sel=slopes(t,layer.mlp,l)
    return t.cat([r+product(t,layer.mlp,layer.post_attention_layernorm(r),l,sel,unit,amp) for r in y.split(80)])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    cases92(q);wrt=fixed(q);save(D/'source.json',dict(path=PAR,ref=REF92,grid=digest(q)))
    t,old,log=runner(D)
    rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=regions(t,rows)
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D);cache=[];att_dose=[];unit=[];amp=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<28:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                    if l==27:X=t.cat(ends,1).transpose(0,1).float().contiguous()
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                sel=slopes(t,ml,l)
                if l in HEAD:
                    d=t.tensor(np.split(wrt,2,axis=1)[int(l==30)],dtype=t.float32,device='cuda')
                actual_head=[]
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h0=HEAD[l];sl=slice(h0*128,(h0+1)*128);adj=slice((h0+1)*128,(h0+2)*128)
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H
                        heads[2:,:,sl]=(H-d[ix])[None]
                        actual_head.append(H-heads[2,:,sl].float())
                        att_dose.append((heads[:,:,sl].float()-H).square().sum(2).T)
                        pin=heads[:,:,sl.start:adj.stop].transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    heads=attcut(t,heads.transpose(0,1).contiguous(),q1.permute(1,2,0,3),K,V,k1.permute(1,2,0,3),mask,reg[ix],l,att.scaling).transpose(0,1)
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    M=product(t,ml,mid,l,sel,unit,amp)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l in HEAD:
                    actual0=t.cat(att_dose).cpu().numpy()
                    np.save(D/f'applied{l}.npy',t.cat(actual_head).cpu().numpy())
                    np.save(D/f'dose{l}.npy',actual0)
                if l==34:
                    np.save(D/'unit.npy',old.bits(t.cat(unit)));np.save(D/'amp.npy',t.cat(amp).cpu().numpy())
                unit=[];amp=[]
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,unit,amp,reg,d)
                if l==34:
                    np.save(D/'unit32.npy',t.cat(unit).cpu().numpy());np.save(D/'amp32.npy',t.cat(amp).cpu().numpy())
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                cache.clear();log('B'+str(l),l+1,41)
        raw=base.util.logits(t,net,native.contiguous())
        need(np.isfinite(raw[:,:,:11]).all(),'scores')
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)

def qc():
    a=np.load(D/'scores.npz');b0=np.load(path.D/'scores.npz')
    old=[0,1,17,15,13,11,18,16];new=[0,1,2,3,4,5,6,15]
    need(np.array_equal(a['native'][:,new,:15],b0['native'][:,old,:15]),'BF16 reference')
    drift=float(np.max(abs(a['tail32'][:,new]-b0['tail32'][:,old])))
    need(drift<1e-4,'FP32')
    need(np.array_equal(a['native'][:,20:23,:15],a['native'][:,[2,5,6],:15]),'exact reference')
    for l in HEAD:need(np.array_equal(np.load(D/f'applied{l}.npy'),np.load(path.D/f'applied{l}.npy')),'dose')
    for suffix in ['','32']:
        u=np.load(D/f'unit{suffix}.npy')
        need(np.array_equal(u[:,new],np.load(path.D/f'unit{suffix}.npy')[:,old]),'unit')
        need(np.array_equal(u[:,10],u[:,2]) and np.array_equal(u[:,11],u[:,5]) and
             np.all(u[:,6:10]==u[:,0:1]),'bridge')
    return drift
def measures(d,f,rms):
    y=d['full'];cut=d['cut'];u=y-d['unit']
    med=u-(cut-d['cutunit'])
    def p(v):return align(v,y,f)
    tests=dict(med=p(med),gate=p(u-d['noG']+d['noGunit']),up=p(u-d['noU']+d['noUunit']),
          recover=p(d['bridge']-cut),control=p(d['bridge']-d['rot']),nonname=p(y-d['onlyN']),
          excess=p(d['noN']-d['onlyN']),name=p(y-d['noN']),part=p(y-d['noP']),
          exactUnit=p(d['exact']-d['exactunit']-u),exactMiddle=p(d['exact']-d['exactcut']-y+cut))
    def good(key,a):return tests[key][0]>=a and tests[key][1]>0
    passed=dict(bridge=all(good(k,.025) for k in ['med','recover','control']) and .95<=rms<=1.05,
          nonname=good('nonname',.05) and good('excess',.025),
          exact=all(abs(tests[k][0])<.01 for k in ['exactUnit','exactMiddle']))
    return dict(tests=tests,passed=passed,loss={k:p(y-a) for k,a in d.items()})
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=cases92(q);f=fam(q);out=dict(drift=qc());tab=[];summary=[]
    raw=np.load(D/'scores.npz')
    votes=b.color(raw['native'].reshape(-1,16),q).reshape(-1,L)
    for j,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],field=r['field'],**{k:int(votes[j,u]) for u,k in enumerate(ARMS)}))
    for mode,tag in [('native',''),('tail32','32')]:
        v=center(raw[mode]);amp=np.load(D/f'amp{tag}.npy').astype(float)
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);r=out.setdefault(mode,{})[frame]={}
            rms=float(np.linalg.norm(amp[sl,1])/np.linalg.norm(amp[sl,0]))
            r['rms']=rms
            for metric,fn in [('record',lambda x:x),('part',bypart),('interaction',cross)]:
                Z=v[sl]
                d={k:fn(Z[:,1]-Z[:,u]).reshape(85,-1,11) for u,k in enumerate(ARMS)}
                o=r[metric]={}
                for group,op in [('full',lambda v:v),('white',priorwhite.white),('ten',priorwhite.ten)]:
                    x=o[group]=measures({k:op(val) for k,val in d.items()},f,rms)
                    summary.append(dict(frame=frame,mode=mode,metric=metric,group=group,rms=rms,
                        **{k:w[0] for k,w in x['tests'].items()},
                        **{k:x['loss'][k][0] for k in ['early','b34','late','att','cut','unit']}))
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
