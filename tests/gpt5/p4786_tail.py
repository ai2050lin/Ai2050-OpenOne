"""Exploratory continuations. Re-evaluate complete prefix at each generated step."""
from p4786_main import *
from p4786_stats import check,novel,idx,second,task,rows
import psutil
@t.no_grad()
def work(doc):
    p,_,raw,top,ok,q,L=check(s.tag)
    cases=idx[novel&second&q&~ok[1+task,idx]]
    data=[dict(i=int(i),arm=int(a),prompt=rows[i]['text'],tokens=[],stop=None) for i in cases for a in [0,1+task[i],5,6,7,8] if a not in (7,8) or rows[i][arms[a]]>=0]
    tokenizer=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    m=len(data);r=ar(m);ii=np.array([x['i']for x in data]);aa=np.array([x['arm']for x in data])
    pids=gpu([len(doc['rows'][i]['ids'])-1 for i in ii])
    target=doc['model']['blocks']-4
    units=np.load(p/'units.npz');lock=np.load(p/'groups.npz')
    z=gpu(units['z']);lookup={u:i for i,u in enumerate(units['ids'])}
    ids=gpu(lock['groups'][task[ii]]);ct=gpu(lock['control'][task[ii]])
    d=np.load(p/'dose.npz')['norm'];e=0
    def piece(w,x,ix):
        return t.bmm(w.T[ix].transpose(1,2),x[:,:,None]).squeeze(-1)
    cache={};mem=psutil.virtual_memory().available;cap=min(7<<30,int(.50*mem));used=0
    for j,b in enumerate(s.net.model.layers):
        cache[j]={}
        for k in b.state_dict():
            name=f'model.layers.{j}.'+k
            with s.safe_open(s.folder/s.index[name],framework='pt',device='cpu')as f:v=f.get_tensor(name)
            if t.cuda.memory_allocated()<7.4*2**30:cache[j][k]=v.cuda()
            elif used<cap:
                cache[j][k]=v.clone();used+=v.nbytes
            else:cache[j][k]=name
        if j%8==7:s.log(f'cache B{j}',int((j+1)*19/doc['model']['blocks']))
    def pref(name):
        if isinstance(name,str):return s.load(name)
        return name.cuda().float()
    mapped=gpu([[lookup[int(u)]for u in group] for group in cpu(ids)])
    with s.safe_open(s.folder/s.index['lm_head.weight'],framework='pt',device='cpu')as f:
        head=f.get_tensor('lm_head.weight').cuda()
    for stepno in range(7):
        x,promptEnd=runner.inputs([doc['rows'][a['i']]['ids']+a['tokens']for a in data])
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:pref(v)for k,v in cache[j].items()},assign=True)
            if j==target:
                buf=[]
                handle=b.mlp.down_proj.register_forward_pre_hook(lambda mod,args:buf.append(args[0][r,pids]))
            x=b(x,position_embeddings=s.rot,use_cache=False)
            if j==target:
                handle.remove()
                a=buf[0];w=b.mlp.down_proj.weight
                own=piece(w,a[r[:,None],ids],ids)
                ctrl=piece(w,a[r[:,None],ct],ct)
                delta=t.zeros_like(own)
                for h,(i,mode)in enumerate(zip(ii,aa)):
                    if mode==0:continue
                    if mode==5:delta[h]=-ctrl[h]*own[h].norm()/ctrl[h].norm()
                    elif mode<=3:delta[h]=-own[h]
                    else:
                        u=i^1 if mode==6 else rows[i][arms[mode]]
                        delta[h]=w[:,ids[h]]@z[u,mapped[h]]-own[h]
                e=max(e,float(((delta.norm(dim=1)-gpu(d[aa,ii])).abs()/(1+gpu(d[aa,ii]))).max()))
                x[r,pids]+=delta
                del a,w,ctrl,own,delta,buf
            b.to_empty(device='meta')
        h=s.net.model.norm(x[r,promptEnd])
        val=t.cat([h@w.float().T for w in head.split(16384)],dim=1)
        scores,ids0=val.max(1)
        if not stepno:
            assert np.array_equal(cpu(ids0),top[aa,ii]),(cpu(ids0),top[aa,ii])
            gap=float(abs(cpu(scores)-raw['values'][aa,ii,0]).max())
            assert gap<.03,gap
        for h,token in enumerate(cpu(ids0)):
            if data[h]['stop']:continue
            data[h]['tokens'].append(int(token))
            data[h]['output']=tokenizer.decode(data[h]['tokens'],skip_special_tokens=False)
            eos=s.net.config.eos_token_id
            if token in (eos if isinstance(eos,list)else [eos]):data[h]['stop']='EOS'
            elif stepno==6:data[h]['stop']='limit'
        t.cuda.empty_cache()
        s.log('step '+str(stepno),20+(stepno+1)*11)
    assert e<.003,e
    write(s.out/'continuations.json',dict(data=data,peakLogit=gap,peakNorm=e,cacheCPU=used))
def go(tag):
    check_write(R,10<<30)
    for seal in ['seal.json','continuation.json','retry.json']:
        for f,h in read(R/seal).items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/('tail_'+tag)
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4786);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4786,seal=sha(R/'retry.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
