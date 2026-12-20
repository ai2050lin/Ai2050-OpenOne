"""Exact BF16 native MLP recovery at aligned role tokens from the P4471 saved residual writes."""
import json,csv
import p4471_paths as ps,p4471_early as e,p4471_match as mt,p4471_audit as au
from p4471_early import (h,np,parent,src,b,execute,need,read,save,digest,file_sha,check_write,validate_plan,
    f64,threadpool_limits,HERE,HUES,Path,m)
BASE=e.BASE.parent/'p4472'
ROOT=BASE/'native';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f5c08164218616b7ffb5c8089ab68681987349553036eb5af96b00afa5103017'
LS=[5,9,11];DIM=17408
RULE=('P4471 already exposed 730 directions, 2992 aligned tokens. No new queries. Starting from role5 apply native BF16 '
 'residual A then M, require exact role8 and role13. At B5,9,11 recompute normalization, gate g, up u and '
 'z=SiLU(g)*u, Wdown z using actual Qwen weights, 512 rows per pack. Require all 3 M outputs bit identical. '
 'Float32 equations with TF32 off relative RMS <.01. Keep tokenwise inner products Wdown^T deltaM, column norms, '
 'and both branches. Evidence is local algebra only, no causal or generalization inference. '
 'CUDA 12GiB, 9GiB RAM, disk 5GiB, 1200s. Qwen3-14B frozen P4471. No logits recapture.')
def data():
    q=read(ps.D/'questions.json')
    need(q==e.data(),'prior material')
    return q
def layout(rows):
    msk=e.spanmap(rows);counts=msk.sum(1)
    token,slot=np.where(msk);starts=counts.cumsum()-counts
    mate=starts[token^1]+np.arange(len(token))-starts[token]
    need(np.array_equal(slot[mate],slot) and np.array_equal(mate[mate],np.arange(len(token))),'pairing')
    return token,slot,mate,starts,counts
def make(entry,tag,title,hyp,method,rule,q,s,extra,device='cuda',boundary='Native role-token MLP only',layers=LS):
    p=m.base_plan(entry,[HERE/x for x in ['p4472_native.py','p4471_paths.py','p4471_early.py','p4471_audit.py',
        'p4471_match.py','p4470_heads.py','p4466_run.py','p4469_cuda.py','p4466_address.py']+extra],title,
        '检验物名和部位的早层原生单元能否解释颜色差和同色保护。',hyp,method,
        '身份与颜色共变、筛选偏差、相关语序和别名、BF16 舍入、干预偏离自然分布。',rule,
        'p4472-'+tag,len(q['cases']),q,s,dict(layers=layers,readouts=['noun','part']+(['answer'] if len(layers)>3 else []),
        batch=8,pad=64,targets=['B28/H6','B34/U9998'] if len(layers)>3 else [],
        boundary=boundary),dict(ref=REF,settings=s))
    p['acquisition'].update(inputs_sha256=digest([r['ids'] for r in q['cases']]),
          precision='CUDA BF16, FP32 readouts' if device=='cuda' else 'CPU on native BF16, FP32 and FP64')
    p['family_ids']=['plant-4470-modal-flower','plant-alias-organ','plant-usda-flower-fruitseed-4464']
    p['dataset']['exposure']='All P4471 exposures maintained. Novel-family means relative to P4464+4467, not unseen in training. No blind claim.'
    if device=='cuda':p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def design():
    q=data();s=dict(seed=4440,ref=REF,raw=au.INDEX,blocks=LS)
    return make(__file__,'native','P4472 B5、9、11 原生门控乘积与下投影全单元复算',
         '角色区间的原生矩阵运算可逐位复原已存三层 MLP 输出。','只补未存分支，加回逐层已存注意和 MLP 写入。',RULE,q,s,[])
def prior():
    need(file_sha(e.BASE/'verification.json')==REF,'root digest')
    manifests=read(e.BASE/'verification.json')['stages']
    for mod in [ps,mt,au]:
        idx=read(mod.D/'index.json')
        need(manifests[mod.ROOT.name]['index']==file_sha(mod.D/'index.json') and idx['files']==src.inventory(mod.D),'stage')
    need(file_sha(ps.D/'index.json')==au.INDEX and read(ps.D/'index.json')['state']=='failed'
        and read(au.D/'parity.json')['hs40_exact']==730,'recovery')
def runner(d,seconds,required):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    from p4469_cuda import memory
    old.shared=memory;log=loggers(d,seconds);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=required*2**30,'quota')
    rt=read(d/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(d/'runtime.json',rt)
    return t,old,log
def run(q,s):
    t,old,log=runner(D,1200,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];token,slot,mate,starts,counts=layout(rows)
    need(len(rows)==730 and len(token)==2992 and np.array_equal(e.spanmap(rows),np.load(ps.D/'scope.npy')),'inputs')
    np.savez(D/'layout.npz',row=token,slot=slot,mate=mate,starts=starts,counts=counts)
    save(D/'questions.json',q)
    size=len(token);flip=t.tensor(mate,device='cuda')
    def previous(k):return t.from_numpy(np.load(ps.D/(k+'.npy'))).view(t.bfloat16).cuda()
    def pack(x):return t.nn.functional.pad(x,(0,0,0,(-len(x))%512)).view(-1,64,5120).split(8)
    def err(x,y):return float(((x-y.float()).norm()/y.float().norm()).item())
    stats={}
    with t.inference_mode():
        net=old.Stream(q['snapshot']);out=previous('role5')
        need(net.cfg.intermediate_size==DIM and net.cfg.hidden_act=='silu','model')
        for l in range(5,13):
            resid=out+previous(str(l)+'A');M=previous(str(l)+'M')
            if l in LS:
                check_write(D,2*2**30)
                with net.block(l) as layer:
                    m=layer.mlp
                    names=['x','g','u','z','m'];saved={k:[] for k in names}
                    for r in pack(resid):
                        x=layer.post_attention_layernorm(r);g=m.gate_proj(x);u=m.up_proj(x)
                        z=m.act_fn(g)*u;v=m.down_proj(z)
                        for k,val in zip(names,(x,g,u,z,v)):saved[k].append(val.flatten(0,1))
                    x,g,u,z,v=[t.cat(saved[k])[:size] for k in names]
                    need(t.equal(v,M),'native '+str(l))
                    for k,val in zip(names,(x,g,u,z)):np.save(D/f'{l}_{k}.npy',old.bits(val))
                    W=m.down_proj.weight.float()
                    errors=dict(g=err(x.float()@m.gate_proj.weight.float().T,g),u=err(x.float()@m.up_proj.weight.float().T,u),
                         product=err(t.nn.functional.silu(g.float())*u.float(),z),down=err(z.float()@W.T,M))
                    need(max(errors.values())<.01,'float32')
                    dM=v[flip].float()-v.float()
                    grad=dM@W
                    np.save(D/f'{l}_dot.npy',grad.cpu().numpy())
                    np.save(D/f'{l}_col.npy',W.norm(dim=0).cpu().numpy())
                    stats[str(l)]=dict(rms=errors,identical=int(v.numel()))
                    del saved,x,g,u,z,v,W,grad
            out=resid+M
            if l in (7,12):need(t.equal(out,previous('role'+str(l+1))),'boundary')
            log('B'+str(l),l-4,8)
    save(D/'checks.json',stats)
def bf(d,name):
    return np.load(d/(name+'.npy'),mmap_mode='r').view(np.uint16)
def floats(bits):
    return (np.asarray(bits,dtype=np.uint32)<<16).view(np.float32)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'rows')
    token,slot,flip,starts,counts=layout(q['cases'])
    report=read(D/'checks.json')
    rec=[dict(case_id=x['case_id'],panel=x['panel'],order=x['order'],pair=x['pair'],
              start=int(starts[i]),count=int(counts[i])) for i,x in enumerate(q['cases'])]
    stats=[]
    for l in LS:
        M=floats(bf(ps.D,str(l)+'M'));target=((M[flip]-M).astype(float)**2).sum(1)
        dots=np.load(D/f'{l}_dot.npy',mmap_mode='r');z=bf(D,str(l)+'_z')
        need(z.shape==dots.shape==(len(token),DIM),'shape')
        proj=np.zeros(len(token))
        for b0 in range(0,len(token),128):
            idx=np.arange(b0,min(len(token),b0+128))
            proj[idx]=((floats(z[flip[idx]])-floats(z[idx]))*dots[idx]).sum(1,dtype=np.float64)
        rel=float(np.linalg.norm(proj-target)/np.linalg.norm(target))
        need(rel<.01,'sum check')
        report[str(l)]['scalar_relative_rms']=rel
        stats.append(dict(layer=l,relative_rms=rel,total=target.sum(),dot=proj.sum()))
        for i,y in enumerate(rec):
            start=starts[i];stop=start+counts[i]
            y['energy'+str(l)]=float(target[start:stop].sum())
            y['inner'+str(l)]=float(proj[start:stop].sum())
    return report,rec,stats
if __name__=='__main__':
    check_write(BASE,5*2**30);BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,run,score,prior,True,5)
