"""Single-question centered product estimate, measured against live 2x2 deletion."""
from p4488_common import *
ROOT=BASE/'single';D=ROOT/'local';PF=ROOT/'preflight.json'
ARMS=['base','self','oracle','single','shift','form','a','u','alias','false','replace','wrong',
      'donor','neighbor','pure','shared_oracle','only31','only32','only33','single9998']
L=len(ARMS);idx=ARMS.index
def design():
    return protocol(__file__,'single','单条花果问题上的部位乘积估计',
        '仅使用当前问题的两个 MLP 乘数及开发部位常数，可以重现四题交互删除的模型效应。',
        '先在开发属算均值。原生乘积上删除单问估计，对照真实四格、错位、分名称均值、另一名称和同属误配。保留全问与个体双差。',
        'Exposed P4487. Train pooled a,u per part on 47 dev genera. For each question subtract '
        '(a-dev_part_mean_a)*signed_dev_halfdiff_u plus symmetric term, separately at B31..33 last token, '
        'current layer live. Compare changes to P4487 four-cell mix deletion. Primary centered 11 hue score '
        'change single question AND interaction R>0.10 gain>=.05 lower>0 vs zero and 1-column rotation '
        'on both 85-genus forms. Rotation RMS .95..1.05. Require alias deletion vs wrong species alternative '
        'name same R and gain over wrong and zero for address. No true pair available for single. Other arms, '
        'down writes, component and B34/9998 diagnostic only. Exact natural and oracle replay top 15. '
        'Also preserve mean hs15 name, name K/V, terminal queries and attention masses for pre-outcome '
        'predictors. Bootstrap 4000 by family seed4475. CUDA 2700s,192 MiB.',
        dict(arms=ARMS,heads=[list(p) for p in HEAD.items()]),gpu=True)
def prior():parent_check()
def dev(t,ml,l):
    X=t.from_numpy(np.load(field.D/f'x{l}.npy')[:DEV]).view(t.bfloat16).cuda()
    z0=np.load(field.D/f'unit{l}.npz')
    def factors(m,k):
        v=t.cat([m(y[:,None].expand(-1,64,-1).contiguous())[:,0].clone() for y in X.split(8)])
        need(t.equal(v[:,z0['ix'].tolist()],t.from_numpy(z0[k][:DEV]).view(t.bfloat16).cuda()),'dev')
        y=(ml.act_fn(v) if k=='g' else v).float().reshape(-1,2,2,2,v.shape[-1])
        return y.mean((0,2))
    return factors(ml.gate_proj,'g'),factors(ml.up_proj,'u')
def capture(t,net,layer,states,meta,reg,l,old):
    rows=[];h=HEAD[l]
    for j,(raw,(mask,rope)) in enumerate(zip(states,meta)):
        x,k,v=net.qkv(layer,raw,rope);f=reg[j*8:j*8+8]
        Q=x[:,h:h+2,-1];K=k[:,h];V=v[:,h]
        w=((Q[:,:,None].float()*K[:,None].float()).sum(-1)*layer.self_attn.scaling)
        prob=w.masked_fill(f[:,None]==0,-t.inf).softmax(-1)
        r=t.where(f==2);p=(f==2).cumsum(1)[r]-1
        def pad(x):
            z=x.new_zeros((8,10,128))
            z[r[0],p]=x[r];return z
        rows.append([Q,pad(K),pad(V),(prob*(f[:,None]==2)).sum(-1)])
    a,b0,c,d=[t.cat(x) for x in zip(*rows)]
    np.savez(D/f'head{l}.npz',q=old.bits(a),k=old.bits(b0),v=old.bits(c),mass=d.cpu().numpy())
def run(q,s):
    save(D/'source.json',dict(reference=REF,grid=digest(q)))
    t,old,log=runner(D);rows=q['cases']
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];ii=t.arange(8,device='cuda')
        reg=t.tensor(paths.role(rows),device='cuda')
        part=t.tensor([int(v['field']=='fruit') for v in rows],device='cuda')
        form=t.tensor([int(v['name']=='common') for v in rows],device='cuda')
        for i in range(0,TOTAL,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        def sp(y):return ((y-y[ii^2])+(y[ii^4]-y[ii^6]))*.25
        def pt(y):return ((y-y[ii^4])+(y[ii^2]-y[ii^6]))*.25
        for l in range(40):
            disk(D);keep={}
            def store(k,v):keep.setdefault(k,[]).append(v.contiguous().clone())
            if l==15:
                for j,raw in enumerate(states):
                    w=(reg[8*j:8*j+8]==2).float()
                    store('mean',((w/w.sum(1,keepdim=True))[:,:,None]*raw.float()).sum(1))
                np.save(D/'mean15.npy',t.cat(keep.pop('mean')).reshape(-1,2,4,5120)[:,0].cpu().numpy())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in HEAD:capture(t,net,layer,states,meta,reg,l,old)
                if l in BLOCKS[:3]:
                    ga,gu=dev(t,ml,l);mu=ga.mean(1);nu=gu.mean(1)
                    np.savez(D/f'mean{l}.npz',a=ga.cpu().numpy(),u=gu.cpu().numpy())
                    natural=t.from_numpy(np.load(field.D/f'x{l}.npy')).view(t.bfloat16).cuda()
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
                    if l in BLOCKS[:3]:
                        need(t.equal(mid[:,0],natural[ix]),'native')
                        a=ml.act_fn(ml.gate_proj(mid));u=ml.up_proj(mid);z=a*u
                        a=a[:,:L].float();u=u[:,:L].float()
                        p0=part[ix];f0=form[ix]
                        def center0(m):
                            return m[p0,None],((m[p0]-m[1-p0])*.5)[:,None]
                        A,pa=center0(mu);U,pu=center0(nu)
                        d1=(a-A)*pu;d2=(u-U)*pa;d=d1+d2
                        real=sp(a)*pt(u)+pt(a)*sp(u)
                        ctrl=sp(a)*pu+sp(u)*pa
                        def form0(m):
                            return m[p0,f0],(m[p0,f0]-m[1-p0,f0])*.5
                        a0,pa0=form0(ga);u0,pu0=form0(gu)
                        def drop(k,w):
                            r=idx(k);z[:,r]=z[:,r].float()-w
                        drop('oracle',real[:,2])
                        for k in ['single','single9998','only'+str(l)]:drop(k,d[:,idx(k)])
                        r=idx('form');drop('form',(a[:,r]-a0)*pu0+(u[:,r]-u0)*pa0)
                        drop('a',d1[:,idx('a')]);drop('u',d2[:,idx('u')])
                        drop('shift',d[:,idx('shift')].roll(1,-1))
                        drop('shared_oracle',ctrl[:,idx('shared_oracle')])
                        drop('pure',real[:,idx('pure')]-d[:,idx('pure')])
                        for alt,pairnames in [(1,('alias','replace','donor')),(3,('false','wrong','neighbor'))]:
                            k,b1,b2=pairnames
                            drop(k,d[ii^alt,idx(k)])
                            drop(b1,d[:,idx(b1)]-d[ii^alt,idx(b1)])
                            drop(b2,real[:,idx(b2)]-d[ii^alt,idx(b2)])
                        z[:,L]=real[:,0];z[:,L+1]=d[:,0]
                        store('dose',t.stack([d[:,idx(k)].square().sum(-1) for k in ['single','shift','alias','false']],1))
                        M=ml.down_proj(z);store('write',M[:,L:L+2])
                    elif l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('unit',z[:,:L,9998])
                        z[:,idx('single9998'),9998]=z[:,0,9998]
                        M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                for k,v in keep.items():
                    np.save(D/f'{k}{l}.npy',old.bits(t.cat(v)) if k!='dose' else t.cat(v).cpu().numpy())
            if l%3==0 or l>=30:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
def compare(y,f):
    d={k:y[:,idx(k)]-y[:,0] for k in ARMS}
    score={}
    for k in ['single','form','alias','false','shift','a','u','shared_oracle','only31','only32','only33','single9998']:
        g=d[k];ref=d['oracle'];r='false' if k=='alias' else 'shift'
        score[k]=dict(zero=fitstat(ref,g,d['base'],f),control=fitstat(ref,g,d[r],f),projection=align(g,ref,f))
    return score
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x=np.load(D/'scores.npy');s0=np.load(transfer.D/'scores.npy')
    need(np.isfinite(x).all() and np.array_equal(x[:,0,:15],np.load(field.D/'main.npy')[:,:15]) and
         np.array_equal(x[:,0],x[:,1]) and np.array_equal(x[DEV:,2,:15],s0[:,2,:15]),'answers')
    dose=sum(np.load(D/f'dose{l}.npy').astype(float) for l in BLOCKS[:3])
    y=center(x);color=b.color(x.reshape(-1,16),q).reshape(TOTAL,L)
    tab=[];stats=[];rep={};f=fam(q)
    for l in HEAD:
        v=np.load(D/f'head{l}.npz')
        for k in ['k','v']:need(np.array_equal(v[k],v[k][np.arange(TOTAL)^4]),'name tokens')
    for panel,ix in panels():
        d=dose[ix].sum(0)
        r=dict(rms=(d/d[0])**.5,record=compare(y[ix],f),interaction=compare(cross(y[ix]),f),blocks={})
        r['rms']=r['rms'].tolist()
        for key,k in [('individual','single'),('identity','alias')]:
            r[key]=all(r[mode][k][base]['passed'] for mode in ['record','interaction'] for base in ['zero','control'])
        r['individual']=r['individual'] and .95<=r['rms'][1]<=1.05
        for l in BLOCKS[:3]:
            w=f64(np.load(D/f'write{l}.npy',mmap_mode='r')[ix])
            q0,w0=w[:,0],w[:,1]
            r['blocks'][str(l)]=dict(record=fitstat(q0,w0,np.zeros_like(q0),f)['R'],
                interaction=fitstat(cross(q0),cross(w0),np.zeros_like(cross(q0)),f)['R'])
        rep[panel]=r
        for i,k in enumerate(ARMS):
            t=color[ix,i];ref=color[ix,0]
            u=(y[ix,i]-y[ix,0]);oracle=y[ix,2]-y[ix,0]
            stats.append(dict(frame=panel,arm=k,flips=int((t!=ref).sum()),tokens=int((x[ix,i,11]!=x[ix,0,11]).sum()),
                changed_vs_oracle=int((t!=color[ix,2]).sum()),record=fitstat(oracle,u,u*0,f)['R'][0],
                interaction=fitstat(cross(oracle),cross(u),cross(u)*0,f)['R'][0]))
    for i,v in enumerate(q['cases']):
        tab.append(dict(case=v['case_id'],name=v['noun'],part=v['field'],family=v['family'],
                        **{k:int(color[i,j]) for j,k in enumerate(ARMS)}))
    return rep,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
