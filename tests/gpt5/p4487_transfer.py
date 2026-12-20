"""P4487 exploratory shared part vector transplant within the native mixed product."""
import p4487_field as field,p4487_native as native,p4487_forecast as forecast
from p4487_common import *
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='1df1bf6b26d1e671c810a43e61edc954deeb37f51639ca82b4867ec1efd7108b'
ARMS=['base','self','cut','shared','shared_reverse','shift','alias','alias_reverse',
      'alias_live','alias_live_reverse','part_alias','hs15','hs15_reverse','emb','emb_reverse',
      'cut_gate_species','cut_up_species','shared_any','shared_alias_form','alias_norm','reverse_norm']
L=len(ARMS);idx=ARMS.index
def prior():
    field.prior();need(file_sha(BASE/'audit.json')==PAR,'audit')
    for m in [field,native,forecast]:
        checkmod(m,read(BASE/'audit.json')['stages'][m.ROOT.name]['index'])
def design():
    return study(__file__,'transfer','共享部位与物种差的交叉替换',
       '局部新乘积交互可以复用开发属的部位平均，同时要求能区分异名、反向物种和早期预报。',
       '冻结 47 属输入，学习物种端差或直接取活值。交换学名和俗名的物种因子、部位因子，分别替换局部新乘积，保留传入交互。',
       'Exploratory follow-up, both exposed forms. B31..33 terminal live mixed term only. Compare '
       'mixed deletion to full restoration using dev signed part means and live species main effects, '
       'same means x species main from other name or predicted by normalized ridge .25 on hs15 name '
       'difference or average embedding difference. No use of test output as selector. Primary R=1-'
       'SSE(rewrite vs natural centered 11 interaction)/SSE(mix deletion vs natural), >.10 and '
       'gain>=.05 lower>0 vs cut and own sign reversed, shared also vs cyclic shift, hs15 also vs '
       'embedding. Require both forms. Report projected recovery separately. Live alias, norm matched '
       'to current product (oracle), alias part and deleting each mix orientation diagnostic. '
       'Self, base, cut parity through top 2. Cluster bootstrap 4000 seed4475. CUDA 2700s,384 MiB.',
       getgrid(),dict(parent=PAR,arms=ARMS),['p4487_field.py','p4487_forecast.py','p4487_native.py'],True)
def kernel(x):
    z=forecast.byname(x).reshape(TOTAL//4,-1)
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    d=DEV//4
    return (z[d:]@z[:d].T)@np.linalg.inv(z[:d]@z[:d].T+.25*np.eye(d))
def develop(t,old,l,ml,ks):
    x=t.from_numpy(np.load(field.D/f'x{l}.npy')[:DEV]).view(t.bfloat16).cuda()
    aa=[];uu=[];gg=[]
    for chunk in x.split(8):
        y=chunk[:,None].expand(-1,64,-1).contiguous()
        g=ml.gate_proj(y)
        gg.append(g[:,0].clone());aa.append(ml.act_fn(g)[:,0].clone());uu.append(ml.up_proj(y)[:,0].clone())
    a=t.cat(aa);u=t.cat(uu);v=np.load(field.D/f'unit{l}.npz')
    for y,k in [(a*u,'z'),(t.cat(gg),'g'),(u,'u')]:
        need(np.array_equal(old.bits(y[:,v['ix'].tolist()]),v[k][:DEV]),'dev replay')
    def factors(y):
        h=y.float().reshape(-1,2,2,2,y.shape[-1])
        p=(h[:,0]-h[:,1]).mean((0,1))*.5
        s=((h[:,:,0]-h[:,:,1]).mean(1)*.5).flatten(0,1)
        return p,[(k@s).reshape(-1,2,s.shape[-1]) for k in ks]
    pa,sa=factors(a);pu,su=factors(u)
    return pa,pu,sa,su
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save(D/'source.json',dict(questions=digest(q),parent=PAR))
    t,old,log=runner(D)
    ks=[t.tensor(kernel(v),device='cuda',dtype=t.float32) for v in [forecast.states(15)[:,0],forecast.vectors(q)]]
    rows=both(q)[DEV:];N=len(rows)
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];ii=t.arange(8,device='cuda')
        for i in range(0,N,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        def inter(y):return ((y-y[ii^2])-(y[ii^4]-y[ii^6]))*.25
        def sp(y):return ((y-y[ii^2])+(y[ii^4]-y[ii^6]))*.25
        def pt(y):return ((y-y[ii^4])+(y[ii^2]-y[ii^6]))*.25
        for l in range(40):
            disk(D);keep={}
            def store(k,val):keep.setdefault(k,[]).append(val.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in BLOCKS[:3]:
                    pa,pu,sa,su=develop(t,old,l,ml,ks)
                    np.savez(D/f'dev{l}.npz',a=pa.cpu().numpy(),u=pu.cpu().numpy(),sa=t.stack(sa).cpu().numpy(),su=t.stack(su).cpu().numpy())
                    sp_sign=(1-2*((ii>>1)&1))[:,None];pt_sign=(1-2*(ii>>2))[:,None]
                    P=pa[ii%2]*pt_sign;U=pu[ii%2]*pt_sign
                    z0=np.load(field.D/f'unit{l}.npz')
                    ids=t.tensor(z0['ids'],device='cuda')
                    natural=t.from_numpy(np.load(field.D/f'x{l}.npy')[DEV:]).view(t.bfloat16).cuda()
                    sel=t.tensor(z0['ix'],device='cuda')
                    prod=t.from_numpy(z0['z'][DEV:]).view(t.bfloat16).cuda()
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<31:
                        if l==30:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                        continue
                    Y=ends[j]
                    _,K,V=net.qkv(layer,raw,rot)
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
                    pre=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre)
                    if l not in BLOCKS[:3]:M=ml(mid)
                    else:
                        a=ml.act_fn(ml.gate_proj(mid));u=ml.up_proj(mid);z=a*u
                        need(t.equal(mid[:,0],natural[ix]) and t.equal(z[:,0,sel],prod[ix]),'state')
                        g0=a[:,:L].float();u0=u[:,:L].float()
                        A=sp(g0);B=sp(u0);C=pt(g0);E=pt(u0)
                        mix1=A*E;mix2=B*C;mix=mix1+mix2
                        basez=z[:,:L].float()-mix
                        def put(k,h):z[:,idx(k)]=basez[:,idx(k)]+h
                        put('cut',0);put('self',mix[:,1])
                        put('cut_gate_species',mix2[:,idx('cut_gate_species')])
                        put('cut_up_species',mix1[:,idx('cut_up_species')])
                        for mode in ['shared','alias','alias_live','hs15','emb']:
                            for sign,tail in [(1,''),(-1,'_reverse')]:
                                k=mode+tail;r=idx(k)
                                if mode=='shared':h=A[:,r]*U+B[:,r]*P
                                elif mode=='alias':h=A[ii^1,r]*U+B[ii^1,r]*P
                                elif mode=='alias_live':h=A[ii^1,r]*E[:,r]+B[ii^1,r]*C[:,r]
                                else:
                                    n=0 if mode=='hs15' else 1
                                    h=sp_sign*(sa[n][j,ii%2]*U+su[n][j,ii%2]*P)
                                put(k,sign*h)
                        for name in ['part_alias','shared_any','shared_alias_form','shift','alias_norm','reverse_norm']:
                            r=idx(name)
                            if name=='part_alias':h=A[:,r]*E[ii^1,r]+B[:,r]*C[ii^1,r]
                            elif name=='shared_any':h=pt_sign*(A[:,r]*pu.mean(0)+B[:,r]*pa.mean(0))
                            elif name=='shared_alias_form':h=A[:,r]*U[ii^1]+B[:,r]*P[ii^1]
                            elif name=='shift':h=(A[:,r]*U+B[:,r]*P).roll(1,-1)
                            else:
                                h=A[ii^1,r]*U+B[ii^1,r]*P
                                h=h*(mix[:,r].norm(dim=-1,keepdim=True)/h.norm(dim=-1,keepdim=True).clamp_min(1e-15))
                                if name=='reverse_norm':h=-h
                            put(name,h)
                        store('dose',(z[:,:L].float()-basez).square().sum(-1))
                        M=ml.down_proj(z)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:np.save(D/f'dose{l}.npy',t.cat(keep['dose']).cpu().numpy())
            if l%2 or l>=30:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x=np.load(D/'scores.npy');y=np.load(native.D/'scores.npy')
    for k,n in [('base','base'),('self','base'),('cut','mix_all')]:
        need(np.array_equal(x[:,idx(k),:15],y[:,native.idx(n),:15]),'branch '+k)
    ds=sum(np.load(D/f'dose{l}.npy').astype(float) for l in BLOCKS[:3])
    rep={};tab=[];stats=[];fam=getfam(q)
    pick=b.color(x.reshape(-1,16),q).reshape(-1,L)
    for i,row in enumerate(both(q)[DEV:]):
        tab.append(dict(case=row['case_id'],noun=row['noun'],field=row['field'],**{k:int(pick[i,r]) for r,k in enumerate(ARMS)}))
    for i,label in enumerate(['card','profile']):
        sl=slice(i*HOLD,(i+1)*HOLD);d=ds[sl].sum(0);out={}
        z=cross(center(x[sl]));v={k:native.flat(z[:,:,idx(k)]-z[:,:,idx('cut')]) for k in ARMS}
        for k in ARMS:
            refs=['cut']
            if k in ['shared','alias','hs15','emb','alias_live']:refs.append(k+'_reverse')
            if k=='shared':refs.append('shift')
            if k=='hs15':refs.append('emb')
            if k=='alias_norm':refs.append('reverse_norm')
            scores={n:flow.prev.test_forecast(v['base'],v[k],v[n],fam) for n in refs}
            a=flow.alignment(v[k],v['base'],fam)
            r=scores['cut']['R'];op=int((pick[sl,idx(k)]!=pick[sl,0]).sum())
            out[k]=dict(tests=scores,projection=a,passed=all(t['passed'] for t in scores.values()),flips=op)
            stats.append(dict(frame=label,arm=k,R=r[0],lo=r[1],hi=r[2],projection=a[0],rms=float((d[idx(k)]/d[0])**.5),flips=op))
        rep[label]=out
    return rep,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
