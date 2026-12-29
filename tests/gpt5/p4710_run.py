"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4710_predict import *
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
        t.manual_seed(4710);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4710,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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

@t.no_grad()
def run(doc,tag,err):
    rows=sum([doc[q]for q in ('train','rows','oldverb','oldlex','oldname')],[])
    cal,cp=runner.inputs([r['ids']for r in doc['cal']]);rot=s.rot
    x,p=runner.inputs([r['ids']for r in rows]);n=576
    assert len(rows)==1392 and (p==s.W-1).all()
    depth=len(s.net.model.layers)
    pred={}
    profiles,pars=shapes(tag)
    write(s.out/'shapes.json',pars)
    for k in range(depth):
        if k%6==0:check_write(R,3<<30)
        if k in (0,8,14):pred.update(predict(x,k,tag,s.out))
        if k==14:
            entry=x[384:960].clone()
            pred.update({'blind_'+a:b for a,b in project(pred['pair14'][:n],profiles).items()})
            lock(s.out,'initial',pred,list(s.out.glob('kernels*.npz'))+[s.out/'shapes.json'])
            s.log('initial_locked',18)
        with s.layers(k)as(block,):
            for start in range(0,len(x),64):
                part=x[start:start+64]
                part.copy_(block(part,position_embeddings=s.rot,use_cache=False))
            cal=block(cal,position_embeddings=rot,use_cache=False)
        s.log('natural B'+str(k),int(50*(k+1)/depth))
    y=array(s.score(x,p))
    check(err,'training',center(y[:384])-training(tag))
    np.savez(s.out/'raw.npz',natural=y[384:],cal=array(s.score(cal,cp)))
    lock(s.out,'condition',project(center(y[384:960]),profiles),[s.out/'raw.npz'])
    s.log('condition_locked',50)
    del x,cal
    x=entry
    ii=ar(n);coord=(s.W-11+ar(1))[None].expand(n,-1)
    idx=(s.W-10+ar(10))[None].expand(n,-1)
    span=(idx,ar(s.W)[None,None,None,:]<=idx[:,None,:,None],tuple(v[0,idx]for v in s.rot))
    six=x[:,-10:-4]
    d=gradients(six)
    r=d[:,:,t.randperm(s.H,device=x.device)]
    check(err,'sameH',(energy(d)-energy(r))/(1+energy(d)))
    def init(u):return t.cat([six+u,x[:,-4:]],1)
    paths={str(j):init(a*d) for j,(a,b)in enumerate(doses)}
    paths.update(zero=init(0),noiseH=init(r),noiseV=init(0),direct=t.cat([six[ii^1],x[:,-4:]],1))
    if tag=='glm':
        paths.update(otherH=init(d[ii^8]),otherV=init(0))
        for zone in ['front','names','cueK']:
            for label,scale in [('base',0),('H',1),('V',0)]:paths[zone+label]=init(scale*d)
        for j in range(4):
            paths['only'+str(j)]=init(0)
            paths['omit'+str(j)]=init(0)
    for k in range(14,depth):
        if k%5==0:check_write(R,3<<30)
        with s.layers(k)as(block,):
            buf=[]
            for start in range(0,n,64):
                part=x[start:start+64];c=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=c,use_cache=False))
                buf.append(c.full)
            kv=tuple(t.cat(q)for q in zip(*buf))
            v=kv[1][:,:,-11,:].unsqueeze(1)
            dv=gradients(v)
            rd=dv.flatten(2)[:,:,t.randperm(dv.shape[-1]*dv.shape[-2],device=x.device)].view_as(dv)
            check(err,'sameV',(energy(rd)-energy(dv))/(1+energy(dv)))
            def go(key,val,store=kv):
                step(block,store,ii,paths[key],span,(coord,coord),'none',val)
            for j,(a,b)in enumerate(doses):go(str(j),v+b*dv)
            go('zero',v);go('noiseH',v);go('noiseV',v+rd);go('direct',v[ii^1])
            if tag=='glm':
                go('otherH',v);go('otherV',v+dv[ii^8])
                for zone,sl in [('front',slice(-38,-30)),('names',slice(-30,-11)),('cueK',slice(-11,-10))]:
                    alt=tuple(h.clone()for h in kv)
                    for j in range(1 if zone=='cueK'else 2):
                        alt[j][:,:,sl]=kv[j][ii^8,:,sl]
                    for label in ['base','H','V']:go(zone+label,v[ii^1]if label=='V'else v,alt)
                    del alt
                for j,(start,end)in enumerate(windows):
                    on=start<=k<end
                    go('only'+str(j),v[ii^1]if on else v)
                    go('omit'+str(j),v if on else v[ii^1])
        s.log('factor B'+str(k),50+int(48*(k-13)/(depth-14)))
    z={name:array(last_score(h[:,-1]))for name,h in paths.items()}
    check(err,'zero',z['zero']-y[384:960])
    check(err,'direct',z['direct']-z['2'])
    check(err,'repeat',array(s.score(x,p[:n]))-y[384:960])
    assert all(np.isfinite(t0).all()for t0 in z.values())
    np.savez(s.out/'arms.npz',**z)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
