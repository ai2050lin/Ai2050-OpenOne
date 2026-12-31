"""Full-vocabulary greedy decoding, only prompt colon is modified."""
from p4762_run import s,t,runner,cpu,gpu,ar,step,last,platform,traceback
from p4759_run import Append
from p4766_sources import *
def legacy():
    rr=read(previous/'rows.json');d=read(previous/'llama.json')
    a=[json.loads(line)for line in (previous/'space/case_results.jsonl').read_text('utf8').splitlines()]
    old=[r['row']for r in a if r['arm']=='off']
    assert len(old)==120 and len(set(old))==120
    return [(i,rr[i],d['seq'][i])for i in old]
def run(fn,name):
    for seal in ['seal','llama_seal']:
        for f,h in read(R/(seal+'.json')).items():assert sha(ROOT/f)==h,f
    check_write(R,6<<30)
    s.tag='llama';s.folder=MODELS[s.tag];s.out=R/name
    doc=read(R/'llama.json');assert describe(s.tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease(),t.no_grad():
        s.out.mkdir(exist_ok=False)
        s.start=time.time();t.manual_seed(4766);t.set_float32_matmul_precision('highest')
        write(s.out/'plan.json',dict(model=s.tag,when=time.strftime('%F %T'),seed=4766,seal=sha(R/'llama_seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            fn(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
def generate(d):
    tk=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    data=[dict(origin='old',row=i,arm=a,seq=seq,text=r['text'],answer=r['answer'],other=r['other'],order=r['order'],ids=[])for i,r,seq in legacy()for a in ('clean','off','ctrl')]
    for i,r in enumerate(read(R/'llama_rows.json')):
        if 28<=r['word']<60 and r['frame']==r['role']==0 and r['order']==r['word']%2:
            for a in ('clean','off','ctrl'):
                data.append(dict(origin='new',row=i,arm=a,seq=d['seq'][i],text=r['text'],answer=r['answer'],other=r['syn'],order=r['order'],numbers=r['numbers'],ids=[]))
    assert len(data)==552
    x,p=runner.inputs([r['seq']for r in data])
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    pos=rope(x,ar(s.W+49)[None]);kv={};cache={}
    def get(k):
        with s.safe_open(s.folder/s.index[k],framework='pt',device='cpu')as f:return f.get_tensor(k)
    for j,b in enumerate(s.net.model.layers):
        cache[j]={}
        for k in b.state_dict():
            v=get(f'model.layers.{j}.'+k)
            cache[j][k]=v.cuda() if j<17 else v.clone()
        if j%8==7:s.log(f'cache B{j}',(j+1)//2)
    w=s.load('lm_head.weight')
    active=np.arange(len(data));prior=np.load(previous/'llama/scores.npz')['ids']
    for h in range(48):
        if h:
            x=s.load('model.embed_tokens.weight',t.tensor([data[i]['ids'][-1]for i in active]))[:,None]
            mask=t.cat([ar(s.W)[None]<=p[:,None],t.ones(len(p),h,dtype=t.bool,device='cuda')],1)[:,None,None]
            rot=tuple(r[0,p+h,None,:]for r in pos)
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:v.cuda().float()for k,v in cache[j].items()},assign=True)
            if not h:
                def patch(m,args):
                    v=args[0].clone()
                    for arm,key in [('off','target'),('ctrl','ctrl')]:
                        row=gpu(np.array([a for a in range(len(v))if data[a+start]['arm']==arm],dtype=np.int64))
                        v[row[:,None],p[start+row,None],gpu(d[key][str(j)])[None]]=0
                    return (v,)
                buf=[]
                for start in range(0,len(p),48):
                    hook=b.mlp.down_proj.register_forward_pre_hook(patch)if j>=30 else None
                    try:buf.append(step(b,x[start:start+48],s.rot,s.W))
                    finally:
                        if hook:hook.remove()
                kv[j]=tuple(t.cat(z).cpu() for z in zip(*buf));del buf
            else:
                past=Append(tuple(a[idx].cuda() for a in kv.pop(j)),0)
                x=b(x,position_embeddings=rot,past_key_values=past,attention_mask=mask,use_cache=False)
                kv[j]=tuple(v.cpu() for v in past.full);del past
            b.to_empty(device='meta')
        y=x[:,0]if h else x[ar(len(p)),p]
        ids=cpu(t.cat([(s.net.model.norm(a)@w.T).argmax(-1)for a in y.split(48)]))
        keep=[]
        for a,i in enumerate(active):
            r=data[i];r['ids'].append(int(ids[a]))
            r['output']=z=tk.decode(r['ids'],skip_special_tokens=False)
            if h==0 and r['origin']=='old':assert ids[a]==prior[r['row'],d['arms'].index(r['arm']),0],r
            if h==1 and r['origin']=='old'and r['arm']=='off':assert r['ids']==[220,16],r
            if ids[a]==s.net.config.eos_token_id:r['stop']='EOS'
            elif '\n' in z.lstrip(' \t\n'):r['stop']='line'
            elif h==47:r['stop']='limit'
            else:keep.append(a)
        idx=np.array(keep,dtype=np.int64);active=active[idx];p=p[idx]
        s.log(f'token {h+1}/48 remain {len(p)}',16+int((h+1)*83/48))
        if not len(p):break
    write(s.out/'full.json',data)
if __name__=='__main__':run(generate,'generation')
