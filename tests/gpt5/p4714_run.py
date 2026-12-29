from p4712_run import *
from p4713_run import ordinary
from p4714_predict import *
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
        t.manual_seed(4714);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4714,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
def late(x,z8,err,offset):
    count=len(x)
    i=ar(count);alt=i^1;peer=i^8
    start=x[:,-10:].clone()
    paths={key:start.clone()for key in arms}
    paths['prior']=start[alt]
    paths['early']=z8.clone()
    rec=[];gain=[]
    depth=describe(s.tag)['blocks']
    for k in range(14,depth):
        if k%5==0:check_write(R,4<<30)
        with s.layers(k)as(b,):
            if k<=25:
                q=b.self_attn.q_proj(b.input_layernorm(x[:,-10:]))
            kv=natural(b,x)[0]
            if k<=25:
                # All coordinates before the last 10. The suffix cache is overwritten with its own K/V.
                sep=s.W-22
                clip=s.W-10
                assert clip-sep==12
                refq=q[alt]
                stat=[]
                for buf in kv:
                    for sl in [slice(0,sep),slice(sep,clip)]:
                        stat.append(rms(buf[alt,:,sl]-buf[:,:,sl]))
                stat.append(rms(refq-q));rec.append(array(t.stack(stat,-1)))
                for a in (0,1):
                    for p in (0,1):
                        prefix=tuple(t.cat([v[alt if a else i,:,:sep],v[alt if p else i,:,sep:]],2)for v in kv)
                        lab=f'{a}{p}'
                        for j in (0,1):
                            suffix(b,prefix,paths[lab+str(j)],i,freeze=refq if j else q)
                        if a or p:suffix(b,prefix,paths[{(1,0):'sFree',(0,1):'pFree',(1,1):'bothFree'}[a,p]],i)
                        if a==p==0:
                            suffix(b,prefix,paths['prior'],i)
                            suffix(b,prefix,paths['early'],i)
                        del prefix
                # Joint midpoint and matched rescue. j XOR 8 is an independent object pair under the same operation.
                for name in ('mid','back','peer','noise'):
                    def make(v):
                        d=v[alt]-v
                        u=.5*(v+v[alt])
                        if name=='mid':return u
                        if name=='peer':return u-.5*d[peer]
                        if name=='noise':
                            dim=v.shape[-1]
                            return u-.5*d.index_select(-1,t.randperm(dim,device=v.device))
                        return u-.5*d
                    value=tuple(make(v)for v in kv)
                    qp=make(q)
                    if name=='noise':
                        for oldv,newv in zip([q,*kv],[qp,*value]):
                            check(err,'randomLength',(rms(newv-.5*(oldv+oldv[alt]))-.5*rms(oldv-oldv[alt]))/(1+rms(oldv-oldv[alt])))
                    suffix(b,value,paths[name],i,freeze=qp)
                    del value,qp
                check(err,'naturalHS',(paths['000']-x[:,-10:])/(1+x[:,-10:].abs()))
                gain.append(array(t.stack([(paths[key]-paths['000']).flatten(1).norm(dim=1)for key in arms],1)))
            else:
                for v in paths.values():suffix(b,kv,v,i)
            del kv
        s.log(('train'if offset==0 else 'test')+' B'+str(k),20+offset+int(26*(k-13)/(depth-14)))
    out={j:array(last_score(v[:,-1]))for j,v in paths.items()}
    check(err,'back',out['back']-out['000'])
    check(err,'replay',out['000']-array(last_score(x[:,-1])))
    out.update(delta=np.stack(rec,1),traj=np.stack(gain,1))
    assert all(np.isfinite(v).all()for v in out.values())
    return out
@t.no_grad()
def run(doc,tag,err):
    main=doc['main'];ix=np.where(np.arange(len(main))%24<8)[0]
    x,p=runner.inputs([main[j]['ids']for j in ix])
    assert (p==s.W-1).all() and len(x)==8*(NF+NT)
    i=ar(len(x));maps={}
    for k in range(14):
        if k in (0,8):maps[str(k)]=maps14(x)
        if k==8:early=x[:,-10:].clone()
        with s.layers(k)as(b,):
            kv=natural(b,x)[0]
            if k>=8:suffix(b,kv,early,i^1)
            del kv
        s.log('early B'+str(k),int(19*(k+1)/14))
    maps['14']=maps14(x)
    train=late(x[:8*NF],early[:8*NF],err,0)
    np.savez(s.out/'train.npz',**train)
    seal14(maps,train,s.out)
    s.log('forecasts sealed',47)
    test=late(x[8*NF:],early[8*NF:],err,27)
    np.savez(s.out/'test.npz',**test)
    del x,early,train,maps
    idx=np.where(np.arange(NT*24)%24>=8)[0]
    ctrl=[main[NF*24+i]for i in idx]+doc['bridge']+doc['name']+doc['single']
    x,p=runner.inputs([r['ids']for r in ctrl])
    depth=describe(tag)['blocks']
    for k in range(depth):
        with s.layers(k)as(b,):ordinary(b,x)
        if k%3==0:s.log('controls B'+str(k),74+int(25*(k+1)/depth))
    L=len(idx)+len(doc['bridge']);stop=L+len(doc['name'])
    raw=array(s.score(x[:L],p[:L]))
    native=np.empty((NT*24,11),dtype=np.float32)
    native[idx]=raw[:len(idx)];native[np.arange(NT*24)%24<8]=test['000']
    order=np.concatenate([np.repeat(doc['first'],24,axis=0),np.repeat(doc['first'],24,axis=0)])
    names=s.net.model.norm(x[ar(stop-L)+L,p[L:stop]])
    take,gather=np.unique(order,return_inverse=True)
    scores=names@s.load('lm_head.weight',take.tolist()).T
    ans=dict(name=array(scores.gather(1,gpu(gather.reshape(-1,2)))),native=native,bridge=raw[len(idx):],
             single=array(s.score(x[stop:],p[stop:])))
    assert all(np.isfinite(v).all()for v in ans.values())
    np.savez(s.out/'control.npz',**ans)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
