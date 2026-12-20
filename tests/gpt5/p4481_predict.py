"""Full-prefix forward tangent from one input row. Project Q, K and V paths into the final query separately."""
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='5d256e52706ef68e0ebf24a594d3b35bc74f65575c31f7423f59a9cb1c99ea43'
DOSES=[.125,.5]
CUTS=['K','V','siteK','siteV','head']
LABEL=['full',*CUTS,'KV','siteKV','bypass']
RULE=('680 old P4478 prompts; frozen differing single name row. Input-only in each question independently: move the '
 'selected occurrence by 1/8 or 1/2 original embedding norm toward the same-genus same-reference-flower '
 'peer token. Do not change IDs, length, position, output layer or weight tables. Only mixed states. One matched '
 'control at 1/8: fixed sham direction rolled by one coordinate from the paired change, same norm. Natural BF16 base, JVP via '
 'BF16 linear kernels and FP32 tangent algebra; softmax and norms analytic; reset at natural block. Predict '
 'both pre-O heads and their Q/K/V components; track source vs remainder of name and answer. From altered '
 'prefix isolate effect of only K, V, KV of name (site = single token), only two full pre-O heads, or full '
 'edit with both head endpoints set back to natural at final query. All other K,V unchanged on isolation arms. '
 'Use B34 u g z first derivative and final 11 centered color log scores. Require 41 saved endpoints bitwise '
 'parity and both head values analytic RMS error <1%. Primary 1/8 full R>.10 over zero with family 95% lower>0 '
 'for A,B,z and 11-vector. Same rules secondary larger dose. Compare 11 score direction to normalized peer '
 'natural gap times dose and matched roll. K/V pathways require own R>.10 with positive lower before claiming '
 'predictability. Full pulse does not represent natural identity change. Family bootstrap 4000 seed4475, '
 'no gold selection. No independent new objects. GPU 12GiB free RAM9GiB disk1GiB time3600s.')
def design():
    return plan_for(__file__,'predict','P4481 由单个物名输入行预报全层传播和键值路径',
       '输入行的局部扰动能沿自然状态传到末位注意力与颜色输出。','显式逐坐标微分全前缀和末位，冻结两剂量、键、值、单点与整头预测。',
       RULE,dataset(sent),dict(seed=4440,parent=REF,angles=DOSES,cuts=LABEL),['p4481_source.py'],True,range(41),
       'Natural full positions at runtime; answer, selected token, noun end. Differential at each boundary; compact predictions.')
def prior():
    need(file_sha(src0.D/'index.json')==REF and file_sha(LAST/'verification.json')==src0.REF,'parent')
    b.prior(src0)
    for m in [sent,paths]:
        ix=read(m.D/'index.json')
        need(ix['state']=='completed','previous')
        for k,v in ix['files'].items():
            if k.startswith(('main_hs','qkv','main_base','main_address','roles')):need(file_sha(m.D/k)==v,k)
def device(t,rows):
    sel=read(src0.D/'rows.json')
    need(sel==src0.select(rows) and all(u['count']==1 for u in sel),'row')
    return [t.tensor([v[k] for v in sel],device='cuda') for k in ['row','peer','pad']]
def shift(t,net,keys):
    a,c,_=keys;E=net.net.model.embed_tokens.weight
    x=E[a].float();d=E[c].float()-x
    return d*(x.norm(dim=1,keepdim=True)/d.norm(dim=1,keepdim=True))
def dnorm(x,y,n):
    x=x.float()
    d=x.square().mean(-1,keepdim=True)+n.variance_epsilon
    return (y-x*(x*y).mean(-1,keepdim=True)/d)*d.rsqrt()*n.weight.float()
def capture(layer):
    vals={};hooks=[];att=layer.self_attn;mlp=layer.mlp
    def store(name,pre):
        def hook(module,args,result):vals[name]=args[0] if pre else result
        return hook
    for key,mod,pre in [('q',att.q_norm,True),('k',att.k_norm,True),('v',att.v_proj,False),('o',att.o_proj,True),
           ('mid',layer.post_attention_layernorm,True),('gate',mlp.gate_proj,False),('up',mlp.up_proj,False)]:
        hooks.append(mod.register_forward_hook(store(key,pre)))
    return vals,hooks
def pathway(t,net,l,layer,raw,mask,rot,a,dx,tail,region,spot):
    att=layer.self_attn;mlp=layer.mlp;B=raw.size(0)
    def mm(proj,d):return proj(d.bfloat16()).float()
    def qkv(d,end):
        shape=(*d.shape[:2],-1,128)
        ref=lambda x:x[:,-1:] if end else x
        dh=dnorm(ref(raw),d,layer.input_layernorm)
        q=dnorm(ref(a['q']),mm(att.q_proj,dh).view(shape),att.q_norm)
        k=dnorm(ref(a['k']),mm(att.k_proj,dh).view(shape),att.k_norm)
        ang=tuple(ref(x).float() for x in rot)
        dq,dk=net.rotate(q.transpose(1,2),k.transpose(1,2),*ang)
        dv=mm(att.v_proj,dh).view(shape).transpose(1,2)
        return dq,dk.repeat_interleave(5,1),dv.repeat_interleave(5,1)
    def finish(d,H,end):
        ref=lambda x:x[:,-1:] if end else x
        mid=d+mm(att.o_proj,H.transpose(1,2).flatten(2))
        dn=dnorm(ref(a['mid']),mid,layer.post_attention_layernorm)
        g=ref(a['gate']).float();u=ref(a['up']).float()
        p=g.sigmoid()
        dz=(p*(1+g*(1-p))*mm(mlp.gate_proj,dn))*u+(g*p)*mm(mlp.up_proj,dn)
        return mid+mm(mlp.down_proj,dz),dn
    # Hooks removed before auxiliary projections.
    Q,K=net.rotate(att.q_norm(a['q']).transpose(1,2),att.k_norm(a['k']).transpose(1,2),*rot)
    Q=Q.float();K=K.float().repeat_interleave(5,1)
    V=a['v'].reshape(B,64,8,128).transpose(1,2).float().repeat_interleave(5,1)
    dq,dk,dv=qkv(dx,False)
    P=((Q@K.transpose(-1,-2))*att.scaling).masked_fill(~mask,-t.inf).softmax(-1).nan_to_num(0.)
    def dw(y,p):return p*(y-(p*y).sum(-1,keepdim=True))
    dsq=dq@K.transpose(-1,-2)*att.scaling
    dsk=Q@dk.transpose(-1,-2)*att.scaling
    H=dw(dsq+dsk,P)@V+P@dv
    nxt,dn=finish(dx,H,False);trace={}
    if l>=28:
        tq,tk,tv=qkv(tail,True)
        prob=P[:,:,-1:];dlog=(tq@K.transpose(-1,-2))*att.scaling
        dlog[:,:,:,-1]+=(tk*Q[:,:,-1:]).sum(-1)*att.scaling
        HH=dw(dlog,prob)@V+prob[:,:,:,-1:]*tv
        if l in HEAD:
            h=HEAD[l];pr=prob[:,h,0];val=V[:,h];QA=dsq[:,h,-1];KA=dsk[:,h,-1];VA=dv[:,h]
            def key(x):return (dw(x,pr)[:,None]@val)[:,0]
            def value(s):return ((pr*s)[:,None]@VA)[:,0]
            name=region==2;site=t.arange(64,device='cuda')[None]==spot[:,None]
            parts=t.stack([key(QA),key(KA),value(1),key(KA*name),value(name),key(KA*site),value(site)],1)
            for j in range(4):HH[:,h,j]+=parts[:,j+3]
            HH[:,h,4]=H[:,h,-1]
            trace['part']=parts;trace['head']=H[:,h,-1]
            trace['native']=a['o'][:,-1,h*128:h*128+128].float()
            trace['continuous']=(pr[:,None]@val)[:,0]
        tail,tx=finish(tail,HH,True)
        if l==34:
            X=t.cat([dn[:,-1:],tx],1)
            G=a['gate'][:,-1:,9998].float();U=a['up'][:,-1:,9998].float();p=G.sigmoid()
            dg=X@mlp.gate_proj.weight[9998].float();du=X@mlp.up_proj.weight[9998].float()
            dz=G*p*du+p*(1+G*(1-p))*U*dg
            trace['unit']=t.stack([dg,du,dz],-1)
    return nxt,tail,trace
def expand(x):
    return np.concatenate([x,(x[:,1]+x[:,2])[:,None],(x[:,3]+x[:,4])[:,None],(x[:,0]-x[:,5])[:,None]],1)
def final(t,net,base0,dx,choices):
    nrm=net.net.model.norm;groups=[len(a) for a in choices]
    W=net.net.lm_head.weight[sum(choices,[])].float()
    score=nrm(base0).float()@W.T
    dy=dnorm(base0[:,None],dx,nrm)@W.T
    val=t.stack([(a[:,None].softmax(-1)*b).sum(-1) for a,b in zip(score.split(groups,1),dy.split(groups,2))],2)
    return val-val.mean(-1,keepdim=True)
def measure(t,dx,pos):
    return t.stack([v.norm(dim=1) for v in [dx[t.arange(len(dx),device='cuda'),pos],dx[:,-1]]],1)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=base.n.runner(D,3600,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];save(D/'questions.json',q);N=len(rows)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);need(net.G==5,'GQA')
        keys=device(t,rows);d=shift(t,net,keys);site=keys[2]
        y=[old.inputs(net,rows[i:i+8]) for i in range(0,N,8)]
        states=[v[0] for v in y];meta=[v[1:] for v in y];del y
        dx=t.zeros(N,64,5120,device='cuda')
        dx[t.arange(N,device='cuda'),site]=d
        region=t.from_numpy(paths.role(rows)).cuda()
        tail=t.zeros(N,len(CUTS),5120,device='cuda')
        out={'shift':d.cpu().numpy()};levels=[measure(t,dx,site)]
        def parity(l):
            a=t.cat([v[t.arange(8,device='cuda')[:,None],data[2]] for v,data in zip(states,meta)])
            need(np.array_equal(old.bits(a),np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')),'parity '+str(l))
        parity(0)
        for l in range(40):
            saved={}
            with net.block(l) as layer:
                for j,(mask,rot,pos) in enumerate(meta):
                    ix=slice(j*8,j*8+8);raw=states[j]
                    acts,hooks=capture(layer)
                    try:states[j]=old.apply(layer,raw,mask,rot)
                    finally:
                        for hook in hooks:hook.remove()
                    dd,ff,trace=pathway(t,net,l,layer,raw,mask,rot,acts,dx[ix],tail[ix],region[ix],site[ix])
                    dx[ix]=dd;tail[ix]=ff
                    for k,v in trace.items():saved.setdefault(k,[]).append(v.contiguous())
                    del acts,dd,ff
                for k,parts in saved.items():out[k+str(l)]=t.cat(parts).cpu().numpy()
            parity(l+1);levels.append(measure(t,dx,site))
            if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        terminal=t.cat([v[:,-1] for v in states])
        color=final(t,net,terminal,t.cat([dx[:,-1:],tail],1),q['design']['choices'])
        out['level']=t.stack(levels,1).cpu().numpy();out['color']=expand(color.cpu().numpy())
        out['unit']=expand(out.pop('unit34'))
        np.savez(D/'locked.npz',**out);log('locked',41,41)
def norm(a):return np.linalg.norm(a.astype(float))
def score(q,s,first):
    need(q==read(D/'questions.json'),'rows');arr=dict(np.load(D/'locked.npz'))
    need(all(np.isfinite(v).all() for v in arr.values()),'finite')
    audit={}
    for l in HEAD:
        h=arr['head'+str(l)];ref=arr['native'+str(l)]
        err=norm(ref-arr['continuous'+str(l)])/norm(ref)
        acc=norm(arr['part'+str(l)][:,:3].sum(1)-h)/norm(h)
        need(err<.01 and acc<1e-4 and np.array_equal(ref,f64(np.load(sent.D/f'main_{l}.npz')['head'][:,:128])),'head '+str(l))
        audit[str(l)]=[float(err),float(acc)]
    tab=[dict(id=v['case_id'],name=v['noun'],guz=arr['unit'][i,0].tolist(),colors=arr['color'][i,0].tolist()) for i,v in enumerate(q['cases'])]
    stats=[dict(layer=l,site=float(np.sqrt(np.mean(v[:,0]**2))),answer=float(np.sqrt(np.mean(v[:,1]**2)))) for l,v in enumerate(arr['level'].transpose(1,0,2))]
    return dict(lock=file_sha(D/'locked.npz'),audit=audit),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
