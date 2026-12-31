"""Exploratory follow-up: test the intersection of the two discovery protocols and a single large writer."""
from p4788_stats import *
from p4667_run import s,t,runner,ar,gpu,cpu
from p4787_retry import logits
from research_models import run_serial
import platform,traceback
B=R/'bridge'
conditions=['raw','new','sameNorm','old','shared','novel','peak','other63','sharedNorm','peakNorm','couch','bench','poppy']
def prepare():
    assert not (B/'lock.json').exists()
    assert all((R/k/'done.json').exists()for k in MODELS)
    check_write(B,4<<30);po=[]
    facts=[i for i in test if rows[i]['value']=='furniture']+[i for i in test if rows[i]['task']==1 and rows[i]['value']=='flower']
    for i in facts:
        stem=rows[i]['texts']
        for f,s0 in enumerate([*stem,'In everyday English, '+rows[i]['det']+' is a type','In general, '+rows[i]['det']+' is a kind']):
            po.append(dict(i=i,f=f,prompt=s0+' of'))
    write(B/'cases.json',po)
    for tag,folder in MODELS.items():
        tk=Tokenizer.from_file(str(folder/'tokenizer.json'))
        seq=[tk.encode(r['prompt']).ids for r in po]
        d=data(tag);g=table(d);m=np.load(R/tag/'lock.npz');u=m['groups'][1];v=m['old'][1]
        tr=np.load(R/tag/'trace.npz');j=dict(zip(*tr['index1']))[g[273]['natural']['case']]
        ix={k:l for l,k in enumerate(tr['keep'])}
        peak=int(u[np.argmax(abs(tr['z1'][2,j,[ix[h]for h in u]])*m['norm'][u])])
        ctrl=m['ctrl'][1];shared=np.isin(u,v);high=u==peak
        masks=[[],u,ctrl,v,u[shared],u[~shared],u[high],u[~high],ctrl[shared],ctrl[high]]
        assert shared.any() and not shared.all()
        words={x:tk.encode(' '+x,add_special_tokens=False).ids for x in ['furniture','data','flower','plant']}
        assert all(len(x)==1 for x in words.values())
        match=[r['f']<2 and q==tk.encode(rows[r['i']]['texts'][r['f']]).ids+g[r['i']]['natural'if r['f']else'donor']['tokens'][:1]for q,r in zip(seq,po)]
        print(tag,len(seq),peak,len(u[shared]),sum(match))
        write(B/(tag+'.json'),dict(model=describe(tag),seq=seq,match=match,read={k:y[0]for k,y in words.items()},
              groups=[list(map(int,x))for x in masks],peak=peak,raw=sha(R/tag/'done.json')))
    write(B/'lock.json',{str(f.relative_to(ROOT)):sha(f) for f in [*B.glob('*.json'),B/'plan.md',src/'p4788_bridge.py',src/'p4788_stats.py',R/'seal.json']})
@t.no_grad()
def work(tag):
    p=B/tag;doc=read(B/(tag+'.json'));cases=read(B/'cases.json');n=len(cases)
    assert describe(tag)==doc['model'] and sha(R/tag/'done.json')==doc['raw']
    for f,h in read(B/'lock.json').items():assert sha(ROOT/f)==h
    s.tag=tag;s.folder=MODELS[tag];s.out=p;s.index=read(s.folder/'model.safetensors.index.json')['weight_map'];s.cols=[[0]]
    with s.GpuLease():
        p.mkdir();s.start=time.time()
        write(p/'run.json',dict(lock=sha(B/'lock.json'),time=time.strftime('%F %T'),torch=t.__version__,gpu=t.cuda.get_device_name(),seed=4788))
        t.manual_seed(4788);t.set_float32_matmul_precision('highest');s.log('init',0)
        cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
        with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
        s.H=cfg.hidden_size;s.init_scores()
        x,pos=runner.inputs(doc['seq']);target=cfg.num_hidden_layers-4;orig=pos.clone()
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:s.load(f'model.layers.{j}.'+k) for k in b.state_dict()},assign=True)
            z=[]
            for st in range(0,len(x),32):
                h=x[st:st+32];pp=pos[st:st+32]
                if j==target:
                    hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,args:z.append(args[0][ar(len(h)),pp]))
                try:h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
                finally:
                    if j==target:hook.remove()
            if j==target:
                u=t.cat(z);w=b.mlp.down_proj.weight
                def part(v):return u[:,v]@w[:,v].T
                gs=doc['groups']
                paths=[t.zeros_like(x[:,0])]+[-part(v)for v in gs[1:]]
                for k,y in [(2,1),(8,4),(9,6)]:
                    paths[k]=t.nn.functional.normalize(paths[k],dim=1)*paths[y].norm(dim=1,keepdim=True)
                    assert float(((paths[k].norm(dim=1)-paths[y].norm(dim=1)).abs()/(1+paths[y].norm(dim=1))).max())<.0001
                for name in conditions[10:]:
                    donor={r['f']:k for k,r in enumerate(cases)if rows[r['i']]['name']==name}
                    paths.append(paths[4]-paths[4][gpu([donor[r['f']]for r in cases])])
                np.savez(p/'native.npz',z=cpu(u[:,gs[1]]),dose=cpu(t.stack(paths).norm(dim=2)))
                x=x.repeat(len(paths),1,1);pos=orig.repeat(len(paths))
                x[ar(len(x)),pos]+=t.cat(paths)
            b.to_empty(device='meta')
            if j%8==7:s.log(f'B{j}',int(95*(j+1)/cfg.num_hidden_layers))
        h=x[ar(len(x)),pos]
        head=s.load('lm_head.weight',list(doc['read'].values()))
        specific=s.net.model.norm(h)@head.T
        val,ids,logZ=logits(h)
        np.savez(p/'end.npz',ids=ids.reshape(-1,n,2),top=val.reshape(-1,n,2),scores=cpu(specific).reshape(-1,n,4),logZ=logZ.reshape(-1,n))
        s.log('complete',100)
        write(p/'done.json',{x.name:sha(x) for x in p.iterdir()if x.is_file()})
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='serial':run_serial(__file__)
    else:work(sys.argv[1])
