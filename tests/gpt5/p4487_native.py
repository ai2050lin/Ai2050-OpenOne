"""Subtract the live factorial term of native products. Complementary restoration and matched rotation."""
import p4487_field as field
from p4487_common import *
ROOT=BASE/'native';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='e6c5deb2fd82975d6f137799736ef912919e1abc5ca24eec392a800fc82fefbc'
ARMS=['base','self','all','slope','active','product','random','rotate','adjacent','retain_slope',
      'retain_active','retain_product','retain_random','first','mix','inherited','late9998','slope9998','all9998',
      'adjall','only31','only32','only33','mix_all','inherited_all']
L=len(ARMS);idx=ARMS.index
def prior():field.prior();checkmod(field,PAR)
def design():
    return study(__file__,'native','原生乘积双差删除、保留与错位控制',
      '斜率挑选的原生单元在未用于挑选的科和新问法上，因果承载部分颜色交互。',
      '每次按当前活状态消去物种与部位交互，分别删除所选或消去其补集。与强激活、乘积、相邻窗口及相同写入剂量错位对比。',
      'No weights. Both 85 genus frames. Frozen selection 64/block. Final token only, live factorial '
      'I(z)/4 with signs in each species x part dyad per name. Whole B31..33 projected loss lower>0 '
      'and point>=.10, relative to intact 11 centered interaction. Candidate slope removal and recovery '
      'by retaining slope while removing rest both >=.02 lower>0, exceed active, random and product '
      'controls lower>0, removal also beats adjacent B34..36 and cyclic rotation of same down-write '
      '(RMS .95..1.05). Gates on each form. Explicit branch controls are diagnostics. Local mixing '
      'species(a)*part(u)+part(a)*species(u) vs remainder, a=SiLU(g). Single leading unit per block, '
      'individual blocks, B34/9998 alone and downstream clamp under deletion exploratory. Baseline/self '
      'exact through top2, Qwen BF16. Family bootstrap 4000 seed4475. GPU 2700s 384MiB.',
      getgrid(),dict(parent=PAR,arms=ARMS),['p4487_field.py'],True)
def run(q,s):
    save(D/'source.json',dict(questions=digest(q),parent=PAR))
    t,old,log=runner(D)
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
                if l in BLOCKS:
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
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l not in BLOCKS:M=ml(mid)
                    else:
                        a=ml.act_fn(ml.gate_proj(mid));u=ml.up_proj(mid);z=a*u
                        need(t.equal(mid[:,0],natural[ix]) and t.equal(z[:,0,sel],prod[ix]),'native parity')
                        if l<34:
                            # The spare slot follows the live slope branch without touching its product.
                            z[:,L]=z[:,idx('slope')]
                            rows0=z[:,:L].float()
                            delta=inter(rows0)
                            altered=rows0-delta
                            for k in ['all','all9998','only'+str(l)]:
                                z[:,idx(k)]=altered[:,idx(k)]
                            for m,k in enumerate(field.METHODS):
                                col=ids[m]
                                j0=idx(k)
                                z[:,j0,col]=altered[:,j0,col].to(z.dtype)
                                r=idx('retain_'+k)
                                z[:,r]=altered[:,r]
                                z[:,r,col]=rows0[:,r,col].to(z.dtype)
                            col=ids[0]
                            js=idx('slope9998')
                            z[:,js,col]=altered[:,js,col].to(z.dtype)
                            j1=idx('first')
                            z[:,j1,col[:1]]=altered[:,j1,col[:1]].to(z.dtype)
                            for k in ['mix','inherited','mix_all','inherited_all']:
                                r=idx(k);g0=a[:,r].float();u0=u[:,r].float()
                                mix=sp(g0)*pt(u0)+sp(u0)*pt(g0)
                                v=rows0[:,r]-mix if k.startswith('mix') else altered[:,r]+mix
                                if k.endswith('_all'):z[:,r]=v
                                else:z[:,r,col]=v[:,col].to(z.dtype)
                            M=ml.down_proj(z)
                            d=M[:,idx('slope')].float()-M[:,L].float()
                            rot0=M[:,idx('rotate')].float()
                            M[:,idx('rotate')]=rot0+d.roll(1,-1)
                            store('dose',t.stack([d.square().sum(1),(M[:,idx('rotate')].float()-rot0).square().sum(1)],1))
                        else:
                            if l==34:
                                store('z',z[:,:L,9998])
                                z[:,idx('late9998'),9998]=z[:,0,9998].float()-inter(z[:,0,9998].float())
                                for k in ['slope9998','all9998']:z[:,idx(k),9998]=z[:,0,9998]
                            col=ids[0];v=z[:,idx('adjacent'),col].float()
                            z[:,idx('adjacent'),col]=(v-inter(v)).to(z.dtype)
                            v=z[:,idx('adjall')].float()
                            z[:,idx('adjall')]=v-inter(v)
                            M=ml.down_proj(z)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:
                    np.savez(D/f'block{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%2 or l>=30:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
def flat(v):return v.reshape(HOLD//8,-1)
def evaluation(x,rows,q,dose,fam):
    pred=b.color(x.reshape(-1,16),q).reshape(HOLD,L)
    truth=np.array([v['gold'] if v['field']=='flower' else -2 for v in rows])
    ok=(pred==truth[:,None]);answers=pred!=pred[:,:1]
    t=cross(center(x));v={k:flat(t[:,:,j]) for j,k in enumerate(ARMS)}
    ref=v['base'];align=lambda y:flow.alignment(y,ref,fam)
    lost={k:ref-y for k,y in v.items()}
    gain={k:v['retain_'+k]-v['all'] for k in field.METHODS}
    ds=float((dose[:,1].sum()/dose[:,0].sum())**.5)
    rep=dict(loss={k:align(y) for k,y in lost.items()},
      recovery={k:align(y) for k,y in gain.items()},dose=ds,
      lift={k:align(lost['slope']-lost[k]) for k in ['rotate','adjacent','active','random','product']},
      recovery_lift={k:align(gain['slope']-gain[k]) for k in ['active','random','product']},
      clamp={k:align(v[k+'9998']-v[k]) for k in ['all','slope']},
      baseline_matches=int(ok[:,0].sum()),behavior={k:dict(flips=int(answers[:,j].sum()),
        tokens=int((x[:,0,11]!=x[:,j,11]).sum()),lost=int((ok[:,0]&~ok[:,j]).sum()),
        gained=int((~ok[:,0]&ok[:,j]).sum())) for j,k in enumerate(ARMS)})
    def hit(p,cut):return p[0]>=cut and p[1]>0
    rep['broad']=hit(rep['loss']['all'],.1)
    rep['specific']=rep['broad'] and hit(rep['loss']['slope'],.02) and hit(rep['recovery']['slope'],.02) and .95<=ds<=1.05 and all(
        v[1]>0 for side in ['lift','recovery_lift'] for v in rep[side].values())
    table=[dict(case=r['case_id'],name=r['noun'],field=r['field'],family=r['family'],gold=int(truth[i]),
                   **{k:int(pred[i,j]) for j,k in enumerate(ARMS)}) for i,r in enumerate(rows)]
    return rep,table
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');orig=np.load(field.D/'main.npy')[DEV:]
    need(np.isfinite(raw).all() and np.array_equal(raw[:,0,:15],orig[:,:15]) and
         np.array_equal(raw[:,0],raw[:,1]),'parity')
    dose=sum(np.load(D/f'block{l}.npz')['dose'].astype(float) for l in BLOCKS[:3])
    rep={};tab=[];stats=[]
    for i,k in enumerate(['card','profile']):
        sl=slice(HOLD*i,HOLD*(i+1))
        r,a=evaluation(raw[sl],both(q)[DEV:][sl],q,dose[sl],getfam(q))
        rep[k]=r;tab.extend(a)
        for name,p in r['loss'].items():
            stats.append(dict(frame=k,arm=name,loss=p[0],low=p[1],high=p[2],**r['behavior'][name]))
    return rep,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
