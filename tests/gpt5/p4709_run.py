"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4709_predict import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'seal.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4709);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4709,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            s.init_scores()
            checkers={}
            run(doc,tag,checkers)
            write(s.out/'audit.json',checkers)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise


from p4703_run import step
def energy(x):return x.square().flatten(1).sum(-1)
def gradients(x):
    n=len(x);ii=ar(n)
    return x[ii^1]-x
def fork(h,points,ctrl,err):
    six=h[:,-10:-4];d=gradients(six)
    rn=d[:,:,t.randperm(s.H,device=h.device)]if ctrl else None
    out={}
    if ctrl:
        check(err,'h_equal',(energy(rn)-energy(d))/(1+energy(d)))
        check(err,'h_full',(six+d-six[ar(len(h))^1])/(1+six.abs()))
    for i,(a,b)in enumerate(points):out[i]=t.cat([six+a*d,h[:,-4:]],1)
    if ctrl:
        out['hNoise']=t.cat([six+rn,h[:,-4:]],1)
        out['vNoise']=h[:,-10:].clone()
        out['opposite']=t.cat([six[ar(len(h))^1],h[:,-4:]],1)
    return out
def propagate(block,kv,states,points,span,ii,coord,err,ctrl):
    v=kv[1][:,:,-11,:].unsqueeze(1)
    d=gradients(v)
    if ctrl:
        rd=d.flatten(2)[:,:,t.randperm(d.shape[-1]*d.shape[-2],device=d.device)].view_as(d)
        check(err,'v_equal',(energy(rd)-energy(d))/(1+energy(d)))
        check(err,'v_full',(v+d-v[ii^1])/(1+v.abs()))
    mixes={b:v+b*d for b in {p[1]for p in points}}
    for i,h in states.items():
        if i=='vNoise':value=v+rd
        elif i=='hNoise':value=v
        elif i=='opposite':value=v[ii^1]
        else:value=mixes[points[i][1]]
        step(block,kv,ii,h,span,(coord,coord),'none',value)
    return array(energy(d))
def outputs(paths,n):
    return np.stack([array(last_score(paths[i][:,-1]))for i in range(n)])
@t.no_grad()
def run(doc,tag,err):
    rows=doc['train']+doc['rows']+doc['oldverb']+doc['oldname']
    x,p=runner.inputs([r['ids']for r in rows])
    assert (p==s.W-1).all()and len(rows)==1920
    n=384;ii=ar(n);coord=(s.W-11+ar(1))[None].expand(n,-1)
    idx=(s.W-10+ar(10))[None].expand(n,-1)
    span=(idx,ar(s.W)[None,None,None,:]<=idx[:,None,:,None],tuple(v[0,idx]for v in s.rot))
    depth=len(s.net.model.layers)
    estimates={};vs=[]
    for stage,points in enumerate((anchor,hold)):
        if stage:
            assert (s.out/'surface.json').exists()
            x=entry
            states=fork(x,points,False,err)
        for k in range(14 if stage else 0,depth):
            if k%5==0:check_write(R,3<<30)
            if not stage and k in (0,8,14):
                estimates.update(initial(x,k,tag,s.out))
                if k==14:
                    estimates['mean']=np.broadcast_to(getlabels(tag).mean(0),(1344,11))
                    lock(s.out,'initial',estimates,list(s.out.glob('grams*.npz')))
                    s.log('initial_locked',11)
                    entry=x[576:960].clone()
                    states=fork(entry,points,True,err)
                    np.save(s.out/'six_energy.npy',array(energy(gradients(entry[:,-10:-4]))))
            with s.layers(k)as(block,):
                buf=[]
                for start in range(0,len(x),64):
                    part=x[start:start+64];c=Cache()
                    y=block(part,position_embeddings=s.rot,past_key_values=c,use_cache=False)
                    if k>=14 and (stage or 576<=start<960):buf.append(c.full)
                    part.copy_(y)
                if k>=14:
                    kv=tuple(t.cat(q)for q in zip(*buf))
                    assert len(kv[0])==n
                    mag=propagate(block,kv,states,points,span,ii,coord,err,not stage)
                    if not stage:vs.append(mag)
                    else:check(err,'Vrepeat',(mag-vs[k-14])/(1+vs[k-14]))
                    del kv
            progress=(12+40*(k-13)/(depth-14)) if not stage else (52+42*(k-13)/(depth-14))
            if k<14:progress=11*(k+1)/14
            s.log(('held'if stage else 'anchor')+' B'+str(k),int(progress))
        out=outputs(states,len(points))
        if not stage:
            natural=array(s.score(x,p))
            check(err,'natural',out[0]-natural[576:960])
            # All old training prompts are regenerated for the initial predictors.
            check(err,'old',center(natural[:576])-getlabels(tag))
            controls={key:array(last_score(states[key][:,-1]))for key in ('hNoise','vNoise','opposite')}
            check(err,'both',controls['opposite']-out[-1])
            np.savez(s.out/'anchors.npz',y=out,natural=natural,vnorm2=np.stack(vs),**controls)
            fitted,choice=curves(out)
            np.save(s.out/'choice.npy',choice)
            lock(s.out,'surface',fitted,[s.out/'choice.npy',s.out/'anchors.npz'])
            s.log('surface_locked',52)
        else:
            check(err,'natural2',array(s.score(x,p[:n]))-natural[576:960])
            assert np.isfinite(out).all()
            np.save(s.out/'held.npy',out)
        del x,states
    x,p=runner.inputs([r['ids']for r in doc['cal']])
    for k in range(depth):
        with s.layers(k)as(block,):x=block(x,position_embeddings=s.rot,use_cache=False)
        if k%6==0:s.log('cal B'+str(k),94+5*k//depth)
    np.save(s.out/'cal.npy',array(s.score(x,p)))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
