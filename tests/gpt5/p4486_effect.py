"""Matched name content, causal paired reversal, and prospective derivative checks."""
import p4486_pair as pair,p4486_tangent as tan
from p4486_pair import *
ROOT=BASE/'effect';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='abe72d4626ab2dcae13bd4c79568c1f59edc812cfaf7f709c376856a567db6a8'
MODES=['own','alias','residual','rotation','strong','small','clamp']
ARMS=['base','self','cut','center','full','false']+[k+sign for k in MODES for sign in ['+','-']]
L=len(ARMS);idx=ARMS.index
def design():
    return init(__file__,'effect','固定属内平均值，正反翻转个体差并检验预报',
      '保持接收端名称类型与属平均不动，另一名称的个体差可以恢复同色物种的个体差，且效果可提前预测。',
      '正负成对，同名、异名、词形残差、等长错位、强激活、局部扰动及钳制 9998，留出重叠科新干预。',
      'NP terminal two heads pinned, T normalized PN mass-weighted name term. Own m=(a+b)/2, d=(a-b)/2, '
      'use m+/-d (same / neighbor), m+/-matched orthogonal alias, crossfit spelling residual, alias rotated by '
      'one column, or strongest 16 absolute alias coordinates, each per head. Clean plus/minus .25 matched '
      'alias is local diagnostic. Clamp alias z9998 to center. Reuse P4485 exact own+/- and full +/- cases '
      'for receiver and dose parity, include new linked 38. Primary identity: alias signed half difference '
      'on centered 11 scores must agree with own half difference, R>.10 and gain>=.05 lower>0 vs zero, '
      'strong and rotation separately on both 85 and 38 panels, aggregate RMS dose [0.95,1.05]. '
      'Residual and local diagnostic separately. Tangent predeclared R>.10 and gain>.05 lower>0 vs '
      'direct and zero on alias half-difference, same panels. Unit and saved/new flower failures descriptive. '
      '4000 family bootstraps seed4475. All species exposed, new intervention arms only. CUDA 2700s 1GiB.',
      build(),dict(parent=PAR,arms=ARMS,lock=file_sha(tan.D/'pred.npz')),['p4486_pair.py','p4486_tangent.py'],
      True,boundary='Final B28/H6 B30/H5 pins and B34/9998 before down, final 11 and top 2')
def prior():
    pair.prior();b.prior(tan)
    need(file_sha(tan.D/'index.json')==PAR and file_sha(tan.D/'pred.npz')==read(tan.D/'conclusion.json')['locked'],'lock')
def run(q,s):
    save(D/'source.json',dict(questions=digest(q),parent=PAR,gate=info(q)))
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'][:N];ix0=grid()[0]
    terms=tan.get_terms(tan.D);sig=tan.signals(terms)
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[]
        for i in range(0,N,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8])
            states.append(x);meta.append((mask,rot))
        for l in range(40):
            check_write(D,2**30);keep={}
            def store(k,val):keep.setdefault(k,[]).append(val.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in HEAD:
                    h=HEAD[l];sl=slice(h*128,(h+1)*128);ind=list(HEAD).index(l)
                    H=t.from_numpy(np.load(fresh.D/f'main_{l}.npz')['head'][ix0,:128].copy()).view(t.bfloat16).cuda().float()
                    term,donor=t.from_numpy(terms[:,:,ind].copy()).cuda().float()
                    di={k:t.from_numpy(sig[i,:,ind].copy()).float().cuda() for i,k in enumerate(tan.DIR)}
                    ii=t.arange(N,device='cuda');size0=lambda x:x.norm(dim=1,keepdim=True)
                    target=dict(cut=H-term,center=H+di['center'])
                    for k,w in [('own+',0),('own-',2),('full',1),('false',3)]:
                        d=donor[ii^w];target[k]=H-term+d*(size0(term)/size0(d))
                    for k in MODES[1:]:
                        for factor,sign in [(1,'+'),(-1,'-')]:
                            key='alias' if k in ['small','clamp'] else k
                            target[k+sign]=(H+factor*.25*di[key] if k=='small' else target['center']+factor*di[key])
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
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
                    if l in HEAD:
                        need(t.equal(heads[0,:,sl].float(),H[ix]),'natural head')
                        heads[1,:,sl]=heads[0,:,sl]
                        for k,x in target.items():heads[idx(k),:,sl]=x[ix].to(heads.dtype)
                        termlen=(heads[6:,:,sl].float()-heads[2,:,sl].float()).norm(dim=-1)
                        half=(heads[6::2,:,sl].float()-heads[7::2,:,sl].float()).norm(dim=-1)*.5
                        store('scale',termlen.T);store('dose',half.T)
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998])
                        for k in ['clamp+','clamp-']:z[:,idx(k),9998]=z[:,idx('center'),9998]
                        M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:
                    np.savez(D/f'block{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%2:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)


def half(x,k):
    if k=='full':return (x[:,idx('full')]-x[:,idx('false')])*.5
    return (x[:,idx(k+'+')]-x[:,idx(k+'-')])*.5
def group(x):return x.reshape(len(x)//8,-1)
def paircontrast(x):
    y=x.reshape(len(x)//8,2,2,2,-1)
    return (y[:,:,0]-y[:,:,1]).reshape(len(y),-1)
def forecast(ref,pred,ctrl,f):
    u=flow.prev.test_forecast(ref,pred,ctrl,f)
    z=flow.prev.test_forecast(ref,pred,np.zeros_like(ref),f)
    u['pass_zero']=z['passed']
    return u
def panel(y,u,pred,f):
    d={k:group(half(y,k)) for k in MODES+['full']};g=d['own']
    metric=lambda v:flow.alignment(v,g,f)
    compare={k:forecast(g,d[k],d['strong'],f) for k in ['alias','residual','rotation','full']}
    rotated=forecast(g,d['alias'],d['rotation'],f)
    v=compare['alias']
    report=dict(identity=compare,rotated=rotated,identity_pass=bool(v['passed'] and v['pass_zero'] and rotated['passed']),
        proj={k:metric(t) for k,t in d.items()},z_added=metric(d['alias']-d['clamp']),
        unit_change=flow.alignment(d['alias']-d['clamp'],d['alias'],f))
    tests={}
    for k in MODES[:-1]:
        j=tan.DIR.index('alias' if k=='small' else k);scale=.25 if k=='small' else 1.
        dy=group(pred['dy'][j,:,:11]*scale);lin=group(pred['linear'][j,:,:11]*scale)
        dz=group(pred['dz'][j]*scale);dt=group(half(u,k))
        score=forecast(d[k],dy,lin,f)
        tests[k]=dict(y=score,unit=flow.prev.test_forecast(dt,dz,np.zeros_like(dt),f)['R'])
    report['tests']=tests;v=tests['alias']['y'];report['dynamic_pass']=v['passed'] and v['pass_zero'] and v['gain'][0]>.05
    reference=paircontrast(y[:,0]-y[:,2])
    report['old_gap']=flow.alignment(paircontrast(half(y,'full')*2),reference,f)
    return report
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');z=np.load(D/'block34.npz')['z'];a=dict(np.load(tan.D/'pred.npz'))
    need(np.isfinite(raw).all() and np.array_equal(raw[:,0],raw[:,1]) and
         np.array_equal(raw[:,0,:15],baseline(q)[:N,:15]),'base')
    old=np.load(cr.D/'scores.npy')[old_index()[:OLD]]
    for k,v in [('cut','cut'),('own+','same'),('own-','neighbor'),('full','alias'),('false','false')]:
        need(np.array_equal(raw[:OLD,idx(k),:15],old[:,cr.idx(v),:15]),'replication '+k)
    need(np.array_equal(z[:,idx('alias+')],z[:,idx('clamp+')]) and
        np.array_equal(z[:,idx('alias-')],z[:,idx('clamp-')]),'clamp')
    rows=q['cases'][:N];pick=b.color(raw.reshape(-1,16),q).reshape(N,L)
    f=families(q);y=center(raw);report={};stats=[]
    for key,sl in SPLITS.items():
        ix=slice(8*sl.start,8*sl.stop)
        u=panel(y[ix],f64(z[ix])[:,:,None],{k:a[k][:,ix] for k in ['dy','dz','linear']},f[sl])
        ratios=[]
        for l in HEAD:
            d=np.load(D/f'block{l}.npz')
            for term in ['dose','scale']:
                r0=np.linalg.norm(d[term][ix].astype(float),axis=0)
                test=(r0/r0[0])[:(5 if term=='dose' else 10)]
                ratios.extend(test.tolist())
        u['dose']=[min(ratios),max(ratios)];u['matched']=min(ratios)>=.95 and max(ratios)<=1.05
        report[key]=u;p=pick[ix]
        ok=np.array([row['field']=='flower' and row['gold']==p[i,0] for i,row in enumerate(rows[ix])])
        loss=p[:,0]!=p[:,idx('center')]
        for j,k in enumerate(ARMS):
            flip=p[:,0]!=p[:,j]
            stats.append(dict(panel=key,arm=k,n=len(p),changed=int(flip.sum()),explicit=int((flip&(p[:,0]>=0)&(p[:,j]>=0)).sum()),
                eligible=int(ok.sum()),lost=int((loss&ok).sum()),saved=int((ok&loss&~flip).sum()),new=int((ok&~loss&flip).sum())))
    for field in ['identity_pass','dynamic_pass']:
        report[field]=all(report[k][field] and report[k]['matched'] for k in ['same','overlap'])
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[i].tolist()) for i,v in enumerate(rows)]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
