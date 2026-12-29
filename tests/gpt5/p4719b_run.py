from p4712_run import *
from p4713_run import ordinary
from p4719b_panel import *
def start19(tag,kind,run):
    check_write(R,5<<30)
    seal=R/'seal.json';old.verify(seal)
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/kind/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(parents=True)
        t.manual_seed(4719);t.set_float32_matmul_precision('highest')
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

from p4719b_predict import *
from p4715_cross import execute,nrm
from p4686_retry import check
@t.no_grad()
def study(doc,tag,err):
    d=len(doc['donors'])//2
    earlier=read(first/f'{tag}.json')
    oldrows=read(p17/f'{tag}.json')['rows'][320:344]
    base=read(p17/'groups.json')[-12:]
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for j,row in enumerate(oldrows):
        for offset,word in zip([-14,-9],base[j//2]):
            assert [row['ids'][offset]]==tok.encode(' '+word,add_special_tokens=False).ids
    x,pos=runner.inputs([r['ids']for r in doc['rows']])
    assert len(x)==320 and (pos==s.W-1).all()
    main=s.W,s.rot
    front=doc['donors']+oldrows+doc['aux'];cut=len(front)
    y,stop=runner.inputs([r['ids']for r in front+earlier['donors']+oldrows])
    alt=s.W,s.rot
    F={};F0={}
    for k in range(15):
        if k in (0,8,14):
            key={0:'embed',8:'h8',14:'h14'}[k]
            F[key]=mapping(y,stop,doc);F0[key]=mapping(y[cut:],stop[cut:],earlier)
            assert np.linalg.norm(F[key][:,12:])>0 and np.linalg.norm(F0[key][:,12:])>0
        if k==14:break
        with s.layers(k)as(b,):
            s.W,s.rot=main;ordinary(b,x)
            s.W,s.rot=alt;ordinary(b,y)
        s.log('early B'+str(k),int(28*(k+1)/14))
    predict(s.out,tag,F0,'repaired')
    predict(s.out,tag,F);s.log('forecast sealed',30)
    y=y[:cut].contiguous();stop=stop[:cut]
    n=160;L=5+2*d
    last=x[:,-1:];m=.5*(last[::2]+last[1::2])
    z=m.repeat(L,1,1);z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=(2*ar(n)).repeat(L);dyn=gpu([False]).expand(len(z))
    depth=describe(tag)['blocks'];raw=[]
    w=describe(tag);u=w['width']//w['heads']*w['kv_heads']
    with np.load(p18/'cross'/tag[0]/'test.npz')as a:
        c=np.split(a['offsets'].astype(float).mean(1),[u,2*u],-1)
    for k in range(14,depth):
        if k%3==0:check_write(R,3<<30)
        with s.layers(k)as(b,):
            s.W,s.rot=alt
            if k<=25:
                vv=natural(b,y)[0][1]
                v=vv[ar(2*d),:,stop[:2*d]-1,:].unsqueeze(2)
                diff=(v[::2]-v[1::2])*.5
                r=diff.view(2,d//2,-1)
                extra=(r-r.mean(1,keepdim=True)).view_as(diff)
                raw.append(array(diff.flatten(1)));del vv,v,diff,r
            else:ordinary(b,y)
            s.W,s.rot=main
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:]))if k<=25 else None
            kv=natural(b,x)[0];buf=[];query=None
            for j,v in enumerate([a[:,:,-2:-1]for a in kv]+([q] if k<=25 else [])):
                m=(v[::2]+v[1::2])*.5
                vals=m.repeat(L,*([1]*(m.ndim-1))).view(L,*m.shape)
                vals[1]=v[1::2];vals[2]=v[::2]
                if k<=25:
                    vec=gpu(c[j][k-14].astype(np.float32)).reshape(1,*m.shape[1:]).repeat(d+1,*([1]*(m.ndim-1)))
                    if j==1:vec[1:]+=extra
                    vals[3::2]-=.25*vec[:,None];vals[4::2]+=.25*vec[:,None]
                if j==2:query=vals.flatten(0,1)
                else:buf.append(vals.flatten(0,1))
            execute(b,kv,z,origin,buf,query,dyn)
            for j in (0,1):
                ref=x[1-j::2,-1]
                check(err,'nativeHS',(z[n*(j+1):n*(j+2),0]-ref)/(1+ref.abs()))
            del query,buf,kv
        s.log('cross B'+str(k),30+int((k-13)*69/(depth-14)))
    grid=np.concatenate([array(last_score(a[:,0]))for a in z.split(256)]).reshape(L,N,2,11)
    plant=grid[5:].reshape(2,d//2,2,N,2,11).transpose(3,4,0,1,2,5)
    common=grid[3:5].transpose(1,2,0,3)
    natural0=array(last_score(x[:,-1])).reshape(N,2,2,11)
    check(err,'replay',natural0-grid[2:0:-1].transpose(1,2,0,3))
    with np.load(first/'cross'/tag[0]/'test.npz')as a:
        check(err,'oldCommon',common-a['common'][0])
        check(err,'oldNatural',natural0-a['natural'][0])
    data=dict(natural=natural0,replay=grid[1:3],common=common[None],plant=plant,donorV=np.stack(raw),donorScores=array(last_score(y[ar(len(y)),stop])))
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/'test.npz',**data)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start19(sys.argv[1],'cross',study)
