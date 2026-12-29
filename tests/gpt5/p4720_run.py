from p4712_run import *
from p4713_run import ordinary
from p4715_cross import execute
from p4715_predict import kernels,fit,lock
from p4719_run import profiles
from p4717_predict import response
from p4686_retry import check
from p4720_panel import *
def start19(tag,kind,run):
    check_write(R,5<<30)
    seal=R/('seal.json' if kind=='basis' else 'plan2.json');old.verify(seal)
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/kind/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(parents=True)
        t.manual_seed(4720);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4719,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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


def plantkernel(x,pos,doc):
    rows=doc['donors'][::2];n=len(rows);ii=ar(2*n)
    names=t.stack([x[i*2,r['start']:r['start']+len(r['name'])].mean(0)for i,r in enumerate(rows)])
    def gram(v):
        a=v.reshape(2,n//2,-1).double()
        a=t.nn.functional.normalize(a-a.mean(1,keepdim=True),dim=-1)
        return array(a@a.transpose(1,2))
    # position based on true length, with and without query
    term=x[ii,pos[:2*n]];cue=x[ii,pos[:2*n]-1]
    return np.stack([gram(names),gram(cue[::2]-cue[1::2]),gram(term[::2]-term[1::2])])
def calc(tag):
    with np.load(p18/'cross'/tag[0]/'test.npz') as f:
        c,v,amp,total=profiles(f,tag)
    return [h[:,0].astype(np.float32)for h in c],v[1][1]/amp[1,:,:,None]*total/np.sqrt(12),total
def curves():
    # all profiles have the same across-layer sum of squares
    a=np.arange(12)
    w=np.stack([np.where(a<6,3.,1.),np.where(a>=6,3.,1.),np.where(a%2,1.,3.),1.5+np.sin((a+1)*1.7)])
    return w/np.linalg.norm(w,axis=1,keepdims=True)
def perturb(b,kv,x,z,origin,q,dyn,L,c,delta,extra,idx,err):
    # z = [mid,B,A, -/+common, -/+profiles] x 320 followed by plant swaps on 24 receivers
    buf=[];query=None;n=len(x)//2
    for j,v in enumerate([a[:,:,-2:-1] for a in kv]+([q] if q is not None else [])):
        mid=(v[::2]+v[1::2])*.5
        out=t.empty((len(z),*mid.shape[1:]),device=mid.device,dtype=mid.dtype)
        vals=out[:n*L].view(L,*mid.shape)
        vals[0]=mid;vals[1]=v[1::2];vals[2]=v[::2]
        tail=out[n*L:].view(-1,len(idx),*mid.shape[1:])
        if q is None:
            vals[3:]=mid;tail[:]=mid[idx]
        else:
            vec=gpu(c[j]).reshape(1,*mid.shape[1:])
            p=vec.repeat((L-3)//2,*([1]*(mid.ndim-1)))
            if j==1:p[1:]+=gpu(delta.astype(np.float32)).reshape_as(p[1:])
            t.add(mid,p[:,None],alpha=-.25,out=vals[3::2])
            t.add(mid,p[:,None],alpha=.25,out=vals[4::2])
            diff=vec+extra.reshape(-1,*mid.shape[1:]) if j==1 else vec.expand(len(tail)//2,*mid.shape[1:])
            t.add(mid[idx],diff[:,None],alpha=-.25,out=tail[::2])
            t.add(mid[idx],diff[:,None],alpha=.25,out=tail[1::2])
            check(err,'mid',(vals[3]+vals[4]-2*mid)/(1+mid.abs()))
        if j==2:query=out
        else:buf.append(out)
    execute(b,kv,z,origin,buf,query,dyn)

@t.no_grad()
def study(doc,tag,err):
    learn=s.out.parent.name=='basis'
    c,h,total=calc(tag)
    if learn:dist=np.eye(12)
    else:
        dist=curves()*np.sqrt(12)
        raw=np.load(R/'basis'/tag[0]/'test.npz')['raw']
    L=5+len(dist)*8
    x,pos=runner.inputs([r['ids']for r in doc['rows']])
    n=320;assert len(x)==2*n and (pos==s.W-1).all()
    main=s.W,s.rot
    d=len(doc['donors'])//2
    if learn:
        y,stop=runner.inputs([r['ids']for r in doc['donors']+doc['aux']])
        alt=s.W,s.rot;raw=[];F={}
    for k in range(15):
        if learn and k in (0,8,14):
            F['r'+str(k)]=kernels(x)
            F['d'+str(k)]=plantkernel(y,stop,doc)
        if k==14:break
        with s.layers(k)as(b,):
            s.W,s.rot=main;ordinary(b,x)
            if learn:s.W,s.rot=alt;ordinary(b,y)
        s.log('early B'+str(k),int(28*(k+1)/14))
    if learn:lock(s.out,'kernels',F,[s.out/'plan.json'])
    last=x[:,-1:];mid=(last[::2]+last[1::2])*.5
    idx=ar(24)+(0 if learn else 160)
    z=t.cat([mid.repeat(L,1,1),mid[idx].repeat(2*d,1,1)])
    z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=t.cat([(2*ar(n)).repeat(L),(2*idx).repeat(2*d)])
    dyn=gpu([False]).expand(len(z))
    depth=describe(tag)['blocks'];trace=[]
    for k in range(14,depth):
        if k%3==0:check_write(R,5<<30)
        with s.layers(k)as(b,):
            if learn:
                s.W,s.rot=alt
                if k<26:
                    vv=natural(b,y)[0][1]
                    v=vv[ar(2*d),:,stop[:2*d]-1,:].flatten(1)
                    raw.append(array(.5*(v[::2]-v[1::2])));del vv,v
                else:ordinary(b,y)
            s.W,s.rot=main
            delta=extra=cc=None
            if k<26:
                r=gpu(raw[k-14]).reshape(2,d//2,-1)
                extra=(r-r.mean(1,keepdim=True)).reshape(d,-1)
                delta=(dist[:,k-14,None,None]*h[k-14]).reshape(-1,h.shape[-1])
                cc=[a[k-14]for a in c]
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:])) if k<26 else None
            kv=natural(b,x)[0]
            perturb(b,kv,x,z,origin,q,dyn,L,cc,delta,extra,idx,err)
            for j in (0,1):
                ref=x[1-j::2,-1]
                check(err,'nativeHS',(z[n*(1+j):n*(2+j),0]-ref)/(1+ref.abs()))
            # Signed trajectory length averaged over recipients, separately by order and donor
            a=z[:n*L].view(L,160,2,-1)
            stats=[]
            for i in range(5,L,8):
                u=2*(a[i+1:i+8:2]-a[i:i+8:2]-(a[4]-a[3]))
                stats.append(array(u.norm(dim=-1).mean(1)))
            trace.append(np.stack(stats))
            del q,kv
        s.log('response B'+str(k),30+int((k-13)*68/(depth-14)))
    scores=np.concatenate([array(last_score(a[:,0]))for a in z.split(256)])
    grid=scores[:L*n].reshape(L,160,2,11)
    common=grid[3:5].transpose(1,2,0,3)
    natural0=array(last_score(x[:,-1])).reshape(160,2,2,11)
    check(err,'replay',natural0-grid[2:0:-1].transpose(1,2,0,3))
    with np.load(first/'cross'/tag[0]/'test.npz')as a:
        check(err,'oldCommon',common[:80]-a['common'][0]);check(err,'oldNatural',natural0[:80]-a['natural'][0])
    data=dict(natural=natural0,replay=grid[1:3],common=common,profile=grid[5:].reshape(-1,4,2,160,2,11).transpose(3,4,0,1,2,5),
       plant=scores[L*n:].reshape(2,d//2,2,12,2,11).transpose(3,4,0,1,2,5),trace=np.stack(trace),dist=dist,total=total)
    if learn:
        data.update(raw=np.stack(raw),behavior=np.concatenate([array(last_score(a))for a in y[ar(len(y)),stop].split(256)]))
    else:
        with np.load(R/'basis'/tag[0]/'test.npz')as a:check(err,'common',common-a['common'])
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(s.out/'test.npz',**data)

if __name__=='__main__':
    if len(sys.argv)==2:run_serial(Path(__file__).resolve(),sys.argv[1])
    else:start19(sys.argv[1],sys.argv[2],study)
