"""P4474. Signed contributions to within-colour cross-name alignment, native O and down projections."""
import p4473_late as late, p4473_unit as unit, p4473_bias as bias
from p4473_keys import (p,n,read,save,need,src,execute,file_sha,digest,validate_plan,lines,np,
    floats,threadpool_limits,identities,interval,groups,natural,check_write,HERE,HUES,b,parent)
from p4467_shared import logger
k=late.ky
BASE=k.BASE.parent/'p4474';ROOT=BASE/'native';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='ab55194cbc62b12df9c15df2e3efa056998fef9ff1317a16bed9253e8b61733d'
LS=list(range(12,33))
RULE=('Exposed natural strict Qwen3-14B prompts. Reuse original hs and P4473 four-way matching. '
 'Only missing full-prefix hs12 and last prompt token pre-O heads, gated products and both writes B12..32. '
 'Parity at every new layer on 4 boundaries, local FP32 reassembly RMS error <.01. Within dyad contrasts '
 'common A-B and scientific a-b. Decompose their final hs33 cosine by symmetric projection on the opposite '
 'contrast, normalized by product of norms, half credit on each side. Preserve initial state and signed '
 'BF16 residual. Compare attention and MLP in B12..24, B25..32; primary early A-M mean>.02 and dyad '
 'lower95>0 if attention-led, reverse if MLP-led. 4000 resamples seed4474. No held claim from decomposition. '
 'Disaggregate by W_O head and W_down unit for cross-fitting only. No causal inference. '
 '11GiB CUDA, 9GiB host, 5GiB disk, 1800s.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=LS,boundary='Native final-position attention and MLP'):
    files=['p4473_material.py','p4473_keys.py','p4473_knock.py','p4473_alias.py','p4473_late.py',
           'p4473_unit.py','p4473_bias.py']
    plan,_,_=p.make(entry,tag,title,hyp,method,rule,q,s,files+list(extra),gpu,layers,boundary)
    plan['dataset']['id']='p4474-'+tag
    plan['analysis']['method_version']='p4474-'+tag+'-v1'
    plan['principle']='固定同色、不同物种、不同名称，区分身份配对、原生写入和首步颜色作用。'
    plan['dataset']['exposure']='P4464/67/70 and P4473 exposed. No new biological truth or blind subjects.'
    validate_plan(plan)
    return plan,q,s
def design():
    q=k.data();ids=read(late.D/'selection.json')['ids']
    s=dict(parent=REF,ids=ids,seed=4440,bootstrap=4474)
    return make(__file__,'native','P4474 同色跨名称的中层注意力头与原生 MLP 写入',
      '同色物种的跨名对齐在中层主要经注意力写入。','按两种名称的物种差向量对称分解，核对已有端点。',RULE,q,s,
      [],True,list(range(12,34)),'Full hs12 plus query pre-O, pre-down and both actual writes through B32, 4-point parity.')
def prior():
    old=k.BASE;fin=read(old/'completion.json');mid=read(old/'verified_all.json');first=read(old/'verification.json')
    need(file_sha(old/'completion.json')==REF and fin['parent']==file_sha(old/'verified_all.json') and
         mid['previous']==file_sha(old/'verification.json'),'P4473 root')
    for mod,x in [(k.m,first['stages']['material']),(late,first['stages']['late']),(unit,mid['unit']),(bias,fin['bias'])]:
        need(file_sha(mod.D/'index.json')==x['index'] and src.inventory(mod.D)==read(mod.D/'index.json')['files'],'prior')
    need(late.design()[2]['ids']==read(late.D/'selection.json')['ids'],'dyads')
def ci(x):
    x=np.array(x,float).reshape(40,-1).mean(1)
    v=x[np.random.default_rng(4474).integers(40,size=(4000,40))].mean(1)
    return [float(x.mean()),*np.quantile(v,[.025,.975]).tolist()]
def delta(a):
    x=a.reshape(40,2,2,-1)
    return x[:,0]-x[:,1]
def dual(end):
    y=delta(end.astype(float))
    return y[:,::-1]/(2*np.prod(np.linalg.norm(y,axis=2),1)[:,None,None])
def project(x,u):return (delta(x.astype(float))*u).sum((1,2))
def run(q,s):
    t,old,log=n.runner(D,1800,11)
    t.backends.cuda.matmul.allow_tf32=False
    orig=q['cases'];size=len(orig);rows=orig+orig[:(-size)%8]
    need(len(orig)==876 and len(set(s['ids']))==160,'counts')
    save(D/'questions.json',q)
    sel=t.tensor(s['ids'],device='cuda')
    y=floats(natural(orig,33)[s['ids'],3])
    target=t.tensor(dual(y).copy(),dtype=t.float32,device='cuda')
    audit={}
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[x[0] for x in xs];meta=[x[1:] for x in xs];del xs
        idx=t.arange(8,device='cuda')[:,None]
        for l in range(33):
            if l%5==0:check_write(D,3*2**30)
            hs=[];pre=[[],[]];out=[[],[]]
            with net.block(l) as layer:
                def capture(j):
                    def hook(_,args,y):
                        pre[j].append(args[0][:,-1].clone());out[j].append(y[:,-1].clone())
                    return hook
                if l in LS:
                    mods=[layer.self_attn.o_proj,layer.mlp.down_proj]
                    hooks=[m.register_forward_hook(capture(j)) for j,m in enumerate(mods)]
                for j,(mask,rot,pos) in enumerate(meta):
                    fields[j]=old.apply(layer,fields[j],mask,rot)
                    hs.append(fields[j][idx,pos])
                if l==11:np.save(D/'prefix12.npy',old.bits(t.cat(fields)[:size]))
                if l>=11:need(np.array_equal(old.bits(t.cat(hs)[:size]),natural(orig,l+1)),'layer '+str(l))
                if l in LS:
                    for h in hooks:h.remove()
                    for j,name in enumerate(['A','M']):
                        x=t.cat(pre[j])[:size];y=t.cat(out[j])[:size]
                        w=mods[j].weight.float()
                        need(mods[j].bias is None,'bias')
                        err=float((x.float()@w.T-y.float()).norm()/y.float().norm())
                        need(err<.01,'projection parity')
                        wx=target@w
                        dx=x[sel].float().reshape(40,2,2,-1)
                        c=((dx[:,0]-dx[:,1])*wx).sum(1)
                        if not j:c=c.reshape(40,40,128).sum(-1)
                        label=f'{l}{name}'
                        np.savez(D/(label+'.npz'),x=old.bits(x),y=old.bits(y),c=c.cpu().numpy(),
                                 norm=w.norm(dim=0).cpu().numpy())
                        audit[label]=err
                        del w,wx
            log('B'+str(l),l+1,34)
    save(D/'audit.json',audit);log('parity',34,34)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];ids=s['ids'];r=[rows[i] for i in ids]
    need(read(D/'questions.json')==q,'q')
    x=np.load(D/'prefix12.npy',mmap_mode='r')
    need(np.array_equal(x[:,-1],natural(rows,12)[:,3]),'prefix')
    start=floats(x[ids,-1]);end=floats(natural(r,33)[:,3])
    u=dual(end)
    parts={'start':project(start,u),'total':project(end,u)}
    tab=[];stats=[];acc=np.zeros_like(start,dtype=float)
    for l in LS:
        for j in 'AM':
            label=f'{l}{j}';v=np.load(D/(label+'.npz'));c=v['c'].sum(1,dtype=float)
            y=floats(v['y'][ids])
            a=project(y,u);acc+=y
            need(np.isfinite(c).all() and np.isfinite(a).all(),'finite')
            parts[label]=a
            stats.append(dict(branch=label,mean=ci(a)[0],low=ci(a)[1],high=ci(a)[2],linear=float(c.mean()),
                              maxerror=float(abs(a-c).max())))
    for v,ls in [('middle',LS[:13]),('late',LS[13:])]:
        for j in 'AM':parts[v+j]=sum(parts[f'{l}{j}'] for l in ls)
        parts[v+'gap']=parts[v+'A']-parts[v+'M']
    parts['rounding']=project(end-start.astype(float)-acc,u)
    need(np.max(np.abs(sum(parts[k] for k in ['start','middleA','middleM','lateA','lateM','rounding'])-parts['total']))<1e-10,'sum')
    for i in range(40):
        tab.append(dict(pair=i,a=r[4*i]['taxon'],b=r[4*i+2]['taxon'],**{l:float(y[i]) for l,y in parts.items()}))
    rep={l:ci(y) for l,y in parts.items()}
    lo=rep['middlegap']
    rep.update(head_led=bool(lo[0]>.02 and lo[1]>0),mlp_led=bool(lo[0]<-.02 and lo[2]<0),
      max_rms=max(read(D/'audit.json').values()),n=len(rows),positive=int(sum(parts['total']>0)))
    return rep,tab,stats
if __name__=='__main__':
    check_write(BASE,5*2**30);BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,run,score,prior,True,5)
