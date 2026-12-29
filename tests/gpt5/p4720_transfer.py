from p4712_run import *
from p4713_run import ordinary
from p4715_cross import execute
from p4715_predict import kernels,fit,lock
from p4719_run import profiles
from p4717_predict import response
from p4686_retry import check
from p4720_extra import R as ext,primary
from p4720_score import *
R=primary/'transfer'
tag='llama'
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
        t.manual_seed(4720);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4720,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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


def spec():
    d=read(ext/'roster.json')
    idx=[i for i,z in enumerate(d['plants']) if z['genus']not in set(g)]
    more=[d['plants'][i] for i in idx]
    edges2=[e for e in d['edges'] if e['genus']not in set(g)]
    assert len(more)==396 and len(edges2)==514
    m=doc19(tag,[more])
    src=read(primary/'llama.json')
    m['rows']=src['rows'][92*4:104*4]
    m['train']=src['donors']
    return dict(plants=more,edges=edges2,idx=idx),m
def seal():
    check_write(R,3<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    roster,m=spec();write(R/'roster.json',roster);write(R/'llama.json',m)
    files=[R/'roster.json',R/'llama.json',R/'protocol.md',primary/'basis/l/test.npz',primary/'basis/l/kernels.npz',primary/'plan2.json',ext/'seal.json',Path(__file__),ROOT/'tests/gpt5/p4720_run.py',ROOT/'tests/gpt5/p4720_predict.py']
    write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
def crossgram(y,pos,doc):
    def block(rows,x,p):
        s=t.stack([x[i*2,r['start']:r['start']+len(r['name'])].mean(0)for i,r in enumerate(rows[::2])])
        j=ar(len(rows));c=x[j,p-1];v=x[j,p]
        a=t.stack([s,c[::2]-c[1::2],v[::2]-v[1::2]],0).double().reshape(3,2,-1,x.shape[-1])
        return t.nn.functional.normalize(a-a.mean(2,keepdim=True),dim=-1)
    n=len(doc['train'])
    a=block(doc['train'],y[:n],pos[:n]);b=block(doc['donors'],y[n:],pos[n:])
    return array(t.cat((a,b),2)@a.transpose(-1,-2))
def apply(DG,RG,train):
    test=np.zeros((12,2,2,396,11))
    for form in [0,1]:
        wd=ridge(DG[form],np.arange(D),D+np.arange(396),.25)
        for order in [0,1]:
            wr=ridge(RG[order].T,np.arange(12),92+np.arange(12),.08)
            test[:,order,form]=np.einsum('ri,dj,ijc->rdc',wr,wd,center(train[:,order,form]),optimize=True)
    return test
def model(doc,F,err):
    k=np.load(primary/'basis/l/kernels.npz')
    with np.load(primary/'basis/l/test.npz')as a:train=pruned(a,0)
    pred={}
    for h in (0,8,14):
        x=F['d'+str(h)]
        check(err,'oldK',x[:,:,:D]-k['d'+str(h)],.00005)
        pred['pred'+str(h)]=apply(x.mean(0) if h else x[0],k['r'+str(h)][int(h>0)],train)
    # Same hs14 receiver kernel. Only donor token count is allowed here.
    a,b=[np.array([len(z['name'])for z in doc[key][::2]]).reshape(2,-1)for key in ('train','donors')]
    lengths=np.concatenate([a,b],1)
    lk=np.exp(-.5*(lengths[:,:,None]-a[:,None,:])**2)
    pred['length']=apply(lk,k['r14'][1],train)
    lock(s.out,'forecast',dict(**pred,**F),[s.out/'plan.json'])
    s.log('frozen new pairing predictions',39)
@t.no_grad()
def execute_new(doc,tag,err):
    m=read(R/'roster.json');n=24;L=5;d=792
    c,h,total=calc(tag)
    x,pos=runner.inputs([r['ids']for r in doc['rows']]);main=s.W,s.rot
    assert (pos==s.W-1).all()
    y,stop=runner.inputs([r['ids']for r in doc['train']+doc['donors']]);alt=s.W,s.rot
    F={}
    for k in range(15):
        if k in (0,8,14):F['d'+str(k)]=crossgram(y,stop,doc)
        if k==14:break
        with s.layers(k)as(b,):
            s.W,s.rot=main;ordinary(b,x)
            s.W,s.rot=alt;ordinary(b,y)
        s.log('cross kernels B'+str(k),int(38*(k+1)/14))
    del y
    model(doc,F,err)
    # Open only the raw donor cache after the forecast has been written.
    path=ext/'test/l'
    assert sha(path/'test.npz')==read(path/'done.json')['test.npz']
    with np.load(path/'test.npz')as a:raw=a['raw'][:,:,m['idx']]
    last=x[:,-1:];mid=(last[::2]+last[1::2])*.5;idx=ar(n)
    z=mid.repeat(L+2*d,1,1);z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=(2*idx).repeat(L+2*d);dyn=gpu([False]).expand(len(z))
    for k in range(14,32):
        if k%3==0:check_write(R,2<<30)
        with s.layers(k)as(b,):
            s.W,s.rot=main
            delta=extra=cc=None
            if k<26:
                r=gpu(raw[k-14]);extra=(r-r.mean(1,keepdim=True)).reshape(d,-1)
                delta=np.empty((0,h.shape[-1]));cc=[a[k-14]for a in c]
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:]))if k<26 else None
            kv=natural(b,x)[0]
            perturb(b,kv,x,z,origin,q,dyn,L,cc,delta,extra,idx,err)
        s.log('new B'+str(k),40+int((k-13)*58/18))
    scores=np.concatenate([array(last_score(a[:,0]))for a in z.split(256)])
    grid=scores[:L*n].reshape(L,12,2,11)
    common=grid[3:5].transpose(1,2,0,3)
    natural0=array(last_score(x[:,-1])).reshape(12,2,2,11)
    check(err,'replay',natural0-grid[2:0:-1].transpose(1,2,0,3))
    with np.load(primary/'basis/l/test.npz')as a:check(err,'oldCommon',common-a['common'][92:104])
    np.savez(s.out/'test.npz',common=common,natural=natural0,replay=grid[1:3],
         plant=scores[L*n:].reshape(2,d//2,2,12,2,11).transpose(3,4,0,1,2,5))
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:
        assert sys.argv[1]=='llama'
        start19(tag,'test',execute_new)
