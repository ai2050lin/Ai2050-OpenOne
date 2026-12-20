"""Paired rescue, removal and same-length rotation of six frozen B34 units. Donor ranking by derivatives."""
from p4493_base import *
import p4493_trace as tr,p4493_trial as trial,p4492_stress as stress
from p4493_trace import qkv,norm
ROOT=BASE/'cells';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='196a273e0f049a37f3fcc21f4cfece25357029190bfccf04953c8db73763ea7c'
SEL=[8362,7339,15391,4422,15287,14017]
ARMS=['base','self','full','b34','unit']+[k+str(u) for k in ['keep','drop','spin'] for u in SEL]
L=len(ARMS);idx=ARMS.index
def prior():
    trial.prior();checkmod(trial,PAR)
    need(list(np.load(tr.D/'ranking.npz')['ids'][0,:6])==SEL,'selection')
def design():
    return plan93(__file__,'cells','排在前六位的原生单元和异名干扰的局部导数预报',
       '第一名的单元在十色效应中既可恢复也可削弱物种差异。自然导数能预报哪种异名干预更接近目标。',
       '只留该单元或在9998之外去掉它，真实下投影等长错位。使用相同自然前缀求六个单元和三个候选方向的解析导数。',
       'Post-selection P4493, 6 fixed by original 376 development ranks. No rescoring candidates. '
       'Primary rank 1, others descriptive. Conditional on 9998 held natural and fixed D. '
       'Require single rescue from B34 frozen and deletion from unit each >=.05, rescue excess over '
       'same-length rolled terminal MLP output >=.05 lower>0 and spin RMS [.95,1.05]. '
       '10 scores part and interaction, both frames and precisions. Additional hue energies and '
       'local derivative predictions. Separately P4491 matched true vs other alias preference, '
       'no donor outputs as inputs. Predict by derivative at BF16 natural boundaries. Independent '
       'held intervention check vs P4492 tensor, projected, always alias at >=.6 gain>=.05 lower>0, '
       'both frames and precisions. Family 4000 seed4475. Require exact common arms through first 15, '
       'FP32 max drift <1e-4 and fixed D derivative replay relative <1e-4. CUDA 2700s 72MiB.',
       dict(trial=PAR,units=SEL,arms=ARMS),['p4493_predict.py','p4493_trace.py','p4493_trial.py'],True)
def product(t,ml,x,l,sel,unit,amp):
    if l!=34:return ml(x)
    z=ml.act_fn(ml.gate_proj(x))*ml.up_proj(x)
    z[:,3]=z[:,0];z[:,4,9998]=z[:,0,9998]
    z[:,5:11]=z[:,:1].clone()
    z[:,11:17,9998]=z[:,0:1,9998].clone()
    for j,u in enumerate(SEL):
        z[:,5+j,u]=z[:,2,u]
        z[:,11+j,u]=z[:,0,u]
    unit.append(z[:,:L,SEL].clone())
    M=ml.down_proj(z)
    h0=M[:,0:1].float()
    M[:,17:23]=h0+(M[:,5:11].float()-h0).roll(1,-1)
    amp.append((M[:,:L].float()-h0).norm(dim=-1))
    return M
def slopes(t,ml,l):return None
def local(t,net,layer,x,dx,angles,mask,prefix,pin,d,l,reg,check):
    a=layer.self_attn;ml=layer.mlp
    k0,v0=[z.float().repeat_interleave(net.G,1) for z in prefix]
    q,k,v,dq,dk,dv=qkv(t,net,layer,x,dx,angles)
    keys=t.cat([k0,k],2);values=t.cat([v0,v],2)
    prob=((q@keys.transpose(-2,-1))*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
    dp=dq@keys.transpose(-2,-1)
    dp[:,:,:,-1]+=(q*dk).sum(-1)
    dw=prob*(dp-(dp*prob).sum(-1,keepdim=True))*a.scaling
    o=(prob@values).transpose(1,2).flatten(2)
    lastV=prob[:,:,:,-1:]*dv;lastW=dw[:,:,:,-1:]*v
    do=dw@values+lastV
    do=do.transpose(1,2).flatten(2)
    if l in HEAD:
        left=128*HEAD[l]
        o[:,:,left:left+256]=pin
        do[:,:,left:left+128]=d
        do[:,:,left+128:left+256]=0
    y=x+a.o_proj(o);dy=dx+a.o_proj(do)
    u,du=norm(t,layer.post_attention_layernorm,y,dy)
    g=ml.gate_proj(u);sig=g.sigmoid();b0=ml.up_proj(u)
    dz=sig*(1+g*(1-sig))*b0*ml.gate_proj(du)+g*sig*ml.up_proj(du)
    h=y+ml.down_proj(ml.act_fn(g)*b0)
    if check:
        def fn(x0,pp):
            q1,k1,v1=net.qkv(layer,x0,angles)
            w=(q1@t.cat([k0,k1],2).transpose(-2,-1)*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
            out=(w@t.cat([v0,v1],2)).transpose(1,2).flatten(2)
            if l in HEAD:out=t.cat([out[:,:,:left],pp,out[:,:,left+256:]],2)
            yy=x0+a.o_proj(out)
            return yy+ml(layer.post_attention_layernorm(yy))
        pp=t.zeros((len(x),1,256),device='cuda') if pin is None else pin
        delta=t.zeros_like(pp)
        if l in HEAD:delta[:,:,:128]=d[:,:1]
        _,dv0=t.autograd.functional.jvp(fn,(x,pp),(dx[:,:1],delta))
        err=float((dv0-dy[:,:1]-ml.down_proj(dz[:,:1])).norm()/dv0.norm().clamp_min(1e-12))
    else:err=None
    return h,dy,dz,err
def extend(t,net,layer,X,meta,cache,l,unit,amp,reg,d,doses):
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
        keep.append(out)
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
    with t.no_grad():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=None
        donors=stress.donor_vectors(q).reshape(3,len(rows),256).transpose(1,0,2)
        directions=t.tensor(np.concatenate([wrt[:,None],donors],1),device='cuda',dtype=t.float32)
        dy=t.zeros((len(rows),10,5120),device='cuda')
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D);cache=[];att_dose=[];unit=[];amp=[];doses=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp;layer.requires_grad_(False)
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
                before=t.cat([z[:,-1:] for z in states]).float()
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
                layer.float()
                parts=[]
                for beg in range(0,len(rows),40):
                    sl=slice(beg,beg+40)
                    aa=meta[beg//8:beg//8+5];cc=cache[beg//8:beg//8+5]
                    angles=tuple(t.cat([m[1][j][:,-1:] for m in aa]).float() for j in range(2))
                    valid=t.cat([m[0][:,:,-1:] for m in aa])
                    kv0=[t.cat([m[j][:,:,:-1] for m in cc]) for j in [0,1]]
                    pair0=direction=None
                    if l in HEAD:
                        pair0=t.cat([m[2][:,:1] for m in cc]).float()
                        direction=directions[sl,:,(0 if l==28 else 128):(128 if l==28 else 256)]
                        direction=t.cat((direction,direction[:,:1].expand(-1,6,-1)),1)
                    _,base0,dz,err=local(t,net,layer,before[sl],dy[sl],angles,valid,kv0,pair0,direction,l,None,not beg)
                    if not beg:need(err<.001,'gradient')
                    if l==34:
                        base0[:,4:]=0;dz[:,4:]=0
                        for j,u in enumerate(SEL):dz[:,4+j,u]=dz[:,0,u]
                    parts.append(base0+ml.down_proj(dz))
                dy=t.cat(parts)
                X=extend(t,net,layer.float(),X,meta,cache,l,unit,amp,reg,d,doses)
                if l==34:
                    np.save(D/'unit32.npy',t.cat(unit).cpu().numpy());np.save(D/'amp32.npy',t.cat(amp).cpu().numpy())
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                cache.clear();log('B'+str(l),l+1,41)
        raw=base.util.logits(t,net,native.contiguous())
        need(np.isfinite(raw[:,:,:11]).all(),'scores')
        gradient=tr.readout(t,net,native[:,:1].float(),dy)
        np.save(D/'gradient.npy',gradient)
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)

def contrast(x,z,f):
    w=ten(x);g=ten(z)
    return align(g,w,f)
def evaluate(x,u,ref,amp,grad,f):
    # score each 11-color group independently, including the part contrast
    base=ref-x[:,4];keep=ref-x[:,5+u];loss=x[:,11+u]-x[:,4];rot=ref-x[:,17+u]
    ratio0=float(np.linalg.norm(amp[:,17+u])/np.linalg.norm(amp[:,5+u]))
    r={'rms':ratio0}
    for name,fn in [('record',lambda x:x),('part',bypart),('interaction',cross)]:
        a,b0,c,d,z=[fn(ten(w)) for w in [base,keep,loss,rot,grad]]
        comp=dict(rescue=align(b0,a,f),deletion=align(c,a,f),excess=align(b0-d,a,f))
        vals=fn(keep).reshape(85,-1,11)
        sh=hue.shares(vals,f)
        win=int(np.argmax([v[0] for v in sh]))
        r[name]=dict(**comp,pred=fitstat(b0,z,b0*0,f)['R'],energy=sh,largest=win,
               passed=bool(.95<=ratio0<=1.05 and all(v[0]>=.05 and v[1]>0 for v in comp.values())))
    return r
def score(q,s,first):
    rows=cases92(q);f=fam(q);a=np.load(D/'scores.npz')
    prev=np.load(trial.D/'scores.npz')
    need(np.array_equal(a['native'][:,:5,:15],prev['native'][:,:5,:15]),'parity')
    off=float(abs(a['tail32'][:,:5]-prev['tail32'][:,:5]).max())
    grad=np.load(D/'gradient.npy').astype(float)
    old=tr.loadterms()['all'];err=float(np.linalg.norm(grad[:,0]-old)/np.linalg.norm(old))
    need(off<1e-4 and err<1e-4,'drift')
    rep=dict(gradient_relative=err,drift=off);summary=[];tab=[]
    adv=((grad[:,1]-grad[:,3])**2-(grad[:,1]-grad[:,2])**2).sum(1)
    signed=match.signs
    known=lines(stress.D);votes=b.color(a['native'].reshape(-1,16),q).reshape(-1,L)
    for j,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],gap=float(adv[j]),**{k:int(votes[j,u]) for u,k in enumerate(ARMS)}))
    for mode,suffix in zip(MODES,['','32']):
        sources=[v for v in known if v['mode']==mode]
        need([v['case'] for v in sources]==[t['case_id'] for t in rows],'orientation')
        labels=signed(np.array([v['truth'] for v in sources]))
        forecasts={k:np.array([v[k] for v in sources]) for k in ['always','tensor','projected']}
        forecasts['gradient']=adv
        hits={k:(1+signed(w)*labels)/2 for k,w in forecasts.items()}
        amp=np.load(D/f'amp{suffix}.npy').astype(float);x=center(a[mode])
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);r=rep.setdefault(mode,{})[frame]={}
            r['wins']={k:aggregate(v[sl],f) for k,v in hits.items()}
            gains=r['gain']={k:aggregate(hits['gradient'][sl]-w[sl],f) for k,w in hits.items() if k!='gradient'}
            r['donor_pass']=r['wins']['gradient'][0]>=.60 and all(w[0]>=.05 and w[1]>0 for w in gains.values())
            for j,k in enumerate(SEL):
                v=r[str(k)]=evaluate(x[sl],j,x[sl,3],amp[sl],grad[sl,4+j],f);m=v['interaction']
                summary.append(dict(mode=mode,frame=frame,unit=k,ratio=v['rms'],rescue=m['rescue'][0],
                      deletion=m['deletion'][0],excess=m['excess'][0],R=m['pred'][0],
                      strongest=q['design']['colors'][m['largest']],share=m['energy'][m['largest']][0],
                      passed=m['passed'] and v['part']['passed']))
    return rep,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
