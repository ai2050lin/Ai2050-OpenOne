"""Factorial replacement of terminal name readouts and a controlled native product recovery."""
from p4488_common import *
import p4488_read as broken
import p4488_record as rec,p4488_aligned as pre
ROOT=BASE/'factor';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='cf61fa128c946b7f2a9b1465e2ebff9618846f8f51fe08a440b9461a392d4f8e'
FACT=['m','w','v','mw','mv','wv','mwv']
ARMS=['base','self']+FACT+['adj_v','adj_mw','adj_mwv','roll_v','roll_mw','roll_mwv',
    'fix_mwv','wrong_mwv','fix_v','wrong_v','fix_mw','wrong_mw','full_mwv','miss_mwv',
    'single','drop_v','drop_mw','drop_mwv','keep9998','one28','one30']
L=len(ARMS);idx=ARMS.index
def prior():pre.prior();checkmod(pre,PAR);checkmod(broken,'13edbbe3c6f08f3456b80a1aba79f0ffffcfa25308c48a777b84d190fb98a833')
def design():
    return protocol(__file__,'factor','修正双差投影后复核物名读入选择和内容对原生乘积的因果贡献',
        '物名词片内容比条件选择承担更多物种差异，二者的部分影响通过晚段局部乘积传递。',
        '开发组固定物名总权重、段内分配或 V。原模型七种组合，邻头、错位、乘积恢复和错位恢复。独立于四格选择干预对象。',
        'Exposed 85 genera in two frames. Pin selected and adjacent terminal head to natural plus '
        'analytical delta. Outside conditional vector held fixed. Replace m=mass, w=within name QK '
        'distribution, v=token values with dev means aligned by fractional token bins. Primary projection '
        'loss of 11 hue interaction and native mixed down interaction over B31..33 for V-only exceeds MW, '
        'adj V and rotated V by .05 lower>0 and loss >=.10 lower>0 both frames. Require native head '
        'reconstruction relative rms <.01 and aggregate rotation RMS within .95..1.05. Full MWV '
        'restoring live mixed product to natural vs cyclic rotation gain and recovered projection each '
        '>=.05 lower>0 on centered interaction. Both arms use oracle pairs. Remaining controls, '
        'Shapley decomposition of 7 replacements, sibling contrasts of a,u, single-deletion '
        'difference in differences and B34/9998 diagnostic. Bootstrap 4000 seed4475. CUDA 2700s 192MiB.',
        dict(parent=PAR,arms=ARMS,correction='Use direct interaction, verify positive denominator and unchanged arms',earlier='13edbbe3c6f08f3456b80a1aba79f0ffffcfa25308c48a777b84d190fb98a833'),['p4488_read.py','p4488_single.py','p4488_record.py','p4488_predict.py','p4488_aligned.py'],True)
def prepared(q,l,t):
    d=np.load(rec.D/f'head{l}.npz');p,n=pre.parts(q)
    return tuple(t.tensor(a[DEV:],device='cuda',dtype=t.float32) for a in pre.weights(d,p,n))
def intervene(t,heads,l,ix,factors,K,V,Q,att,names,store):
    h=HEAD[l]
    w,pi,v,V0,m,m0,qq=[a[ix] for a in factors]
    need(t.equal(qq,Q[:,h:h+2,-1].float()),'query')
    for off in [0,1]:
        j=h+off;sl=slice(j*128,(j+1)*128)
        logits=(Q[:,j,-1:].float()*K[:,j].float()).sum(-1)*att.scaling
        outside=(logits.masked_fill((names==0)|(names==2),-t.inf).softmax(1)[:,:,None]*V[:,j].float()).sum(1)
        def compose(k):
            mass=(m0 if 'm' in k else m)[:,off,None]
            val=V0 if 'v' in k else v
            weights=(pi if 'w' in k else w)[:,off]
            return mass*(weights[:,:,None]*val).sum(1)+(1-mass)*outside
        ref=compose('');H=heads[0,:,sl].float()
        store('err'+str(off),t.stack([(ref-H).square().sum(1),H.square().sum(1)],1))
        delta={k:compose(k)-ref for k in FACT}
        for i,k in enumerate(ARMS):
            a=k.split('_')[-1];adj=k.startswith('adj_')
            if k in ['keep9998','one'+str(l)]:a='mwv'
            changed=(off==int(adj) and a in FACT)
            if not changed:heads[i,:,sl]=H
            else:
                z=delta[a].roll(1,-1) if k.startswith('roll_') else delta[a]
                heads[i,:,sl]=H+z
        store('dose'+str(off),(heads[:,:,sl].float()-H).square().sum(-1).T)
def moments(t,y):
    # For each dyad, compare all arms to its own intact contrast.
    u=y.float().flatten(2)
    return t.stack([((u[0]-u)*u[0]).sum((1,2)),(u[0]*u[0]).sum().expand(L)],-1)[None]
def run(q,s):
    save(D/'source.json',dict(reference=REF,grid=digest(q)))
    t,old,log=runner(D);rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];ii=t.arange(8,device='cuda')
        reg=t.tensor(paths.role(rows),device='cuda')
        part=t.tensor([int(v['field']=='fruit') for v in rows],device='cuda')
        form=t.tensor([int(v['name']=='common') for v in rows],device='cuda')
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        def sp(y):return ((y-y[ii^2])+(y[ii^4]-y[ii^6]))*.25
        def inter(y):return ((y-y[ii^2])-(y[ii^4]-y[ii^6]))*.25
        def pt(y):return ((y-y[ii^4])+(y[ii^2]-y[ii^6]))*.25
        ref={l:t.from_numpy(np.load(rec.D/f'write{l}.npy')[DEV:,0].copy()).view(t.bfloat16).cuda() for l in BLOCKS[:3]}
        for l in range(40):
            disk(D);keep={}
            def store(k,v):keep.setdefault(k,[]).append(v.contiguous().clone())
            if l in HEAD:factors=prepared(q,l,t)
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in BLOCKS[:3]:
                    d=np.load(rec.D/f'mean{l}.npz')
                    mu,nu=[t.from_numpy(d[k]).cuda().mean(1) for k in ['a','u']]
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                        continue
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
                    if l in HEAD:intervene(t,heads,l,ix,factors,K,V,Q,att,reg[ix],store)
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l in BLOCKS[:3]:
                        a=ml.act_fn(ml.gate_proj(mid));u=ml.up_proj(mid);z=a*u
                        a=a[:,:L].float();u=u[:,:L].float()
                        sa=sp(a);su=sp(u)
                        store('a',moments(t,sa.transpose(0,1)))
                        store('u',moments(t,su.transpose(0,1)))
                        mix=sa*pt(u)+su*pt(a)
                        saved=z[:,:L].float()
                        z[:,L:2*L]=mix
                        for k in ['mwv','v','mw']:
                            for tag in ['fix','wrong']:
                                r=idx(tag+'_'+k);d=mix[:,0]-mix[:,r]
                                z[:,r]=saved[:,r]+(d if tag=='fix' else d.roll(1,-1))
                        dz=inter(saved)
                        for k in ['full_mwv','miss_mwv']:
                            r=idx(k);d=dz[:,0]-dz[:,r]
                            z[:,r]=saved[:,r]+(d if k=='full_mwv' else d.roll(1,-1))
                        p=part[ix];pa=(mu[p]-mu[1-p])*.5;pu=(nu[p]-nu[1-p])*.5
                        for k in ['single','drop_mw','drop_v','drop_mwv']:
                            r=idx(k);delta=(a[:,r]-mu[p])*pu+(u[:,r]-nu[p])*pa
                            z[:,r]=saved[:,r]-delta
                        M=ml.down_proj(z)
                        W=M[:,L:2*L]
                        need(t.equal(W[:,0],ref[l][ix]),'mixed write')
                        store('mixed',moments(t,inter(W.float()).transpose(0,1)))
                    elif l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998]);z[:,idx('keep9998'),9998]=z[:,0,9998]
                        M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:
                    np.savez(D/f'b{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
def report(p,f):
    den=p[:,0,1];x=p[:,:,0]
    def test(u):return ratio(u,den,f)
    def v(name):return x[:,idx(name)]
    losses={k:test(v(k)) for k in ARMS}
    comp={k:test(v('v')-v(k)) for k in ['mw','adj_v','roll_v']}
    recover={k:test(v(k)-v('fix_'+k)) for k in ['mw','v','mwv']}
    contrast={k:test(v('wrong_'+k)-v('fix_'+k)) for k in ['mw','v','mwv']}
    import itertools
    def sh(k):
        paths=[]
        for order in itertools.permutations('mwv'):
            before=order[:order.index(k)]
            get=lambda s:v(''.join(z for z in 'mwv' if z in s) or 'base')
            paths.append(get(before+(k,))-get(before))
        return test(np.mean(paths,0))
    def hit(t,c):return t[0]>=c and t[1]>0
    return dict(loss=losses,compare=comp,shapley={k:sh(k) for k in 'mwv'},recovery=recover,
           vs_rotation=contrast,pass_v=hit(losses['v'],.1) and all(hit(c,.05) for c in comp.values()),
           pass_mix=hit(recover['mwv'],.05) and hit(contrast['mwv'],.05),
           whole=test(v('mwv')-v('full_mwv')),clamp=test(v('mwv')-v('keep9998')))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x=np.load(D/'scores.npy');scores=np.load(rec.D/'scores.npy')[DEV:]
    good=[idx(k) for k in ARMS if k not in ('full_mwv','miss_mwv')]
    need(np.array_equal(x[:,good,:15],np.load(broken.D/'scores.npy')[:,good,:15]),'unaffected')
    for k in ['base','self','single']:
        need(np.array_equal(x[:,idx(k),:15],scores[:,rec.idx('single' if k=='single' else 'base'),:15]),'branch '+k)
    y=center(x);f=fam(q);out={};tab=[];stats=[]
    picks=b.color(x.reshape(-1,16),q).reshape(len(x),L)
    for i,r in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=r['case_id'],noun=r['noun'],field=r['field'],**{k:int(picks[i,j]) for j,k in enumerate(ARMS)}))
    for i,name in enumerate(['card','profile']):
        ix=slice(i*HOLD,(i+1)*HOLD);g=slice(i*85,(i+1)*85)
        r={};out[name]=r
        d=sum(np.load(D/f'b{l}.npz')['dose0'][ix].astype(float).sum(0) for l in HEAD)
        rms=[float((d[idx('roll_'+k)]/d[idx(k)])**.5) for k in ['v','mw','mwv']]
        err=max(float((s0/t0)**.5) for l in HEAD for off in range(2)
               for s0,t0 in [np.load(D/f'b{l}.npz')['err'+str(off)][ix].astype(float).sum(0)])
        need(err<.01 and min(rms)>=.95 and max(rms)<=1.05,'controls')
        r.update(error=err,rms=rms)
        for col in ['a','u','mixed']:
            p=sum(np.load(D/f'b{l}.npz')[col][g].astype(float) for l in BLOCKS[:3])
            need(np.all(p[:,0,1]>0) and np.isfinite(p).all(),'moments denominator')
            if col=='mixed':
                natural=np.concatenate([f64(np.load(rec.D/f'write{l}.npy',mmap_mode='r')[DEV:][ix,0]) for l in BLOCKS[:3]],1)
                need(np.allclose((flat(cross(natural))**2).sum(1)/4,p[:,0,1],rtol=1e-5,atol=0),'oracle norm')
            r[col]=report(p,f)
        v=cross(y[ix]).transpose(0,2,1,3).reshape(85,L,-1)
        den=(v[:,0]**2).sum(1)
        p=np.stack([((v[:,:1]-v)*v[:,:1]).sum(-1),np.broadcast_to(den[:,None],(85,L))],-1)
        r['logit']=report(p,f)
        u=y[ix,idx('single')]-y[ix,0];r['attenuation']={}
        for k in ['v','mw','mwv']:
            a=u-(y[ix,idx('drop_'+k)]-y[ix,idx(k)])
            r['attenuation'][k]=dict(single=align(a,u,f),interaction=align(cross(a),cross(u),f))
        for j,k in enumerate(ARMS):
            stats.append(dict(frame=name,arm=k,flips=int((picks[ix,j]!=picks[ix,0]).sum()),
                           **{c:r[c]['loss'][k][0] for c in ['a','u','mixed','logit']}))
    return out,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
