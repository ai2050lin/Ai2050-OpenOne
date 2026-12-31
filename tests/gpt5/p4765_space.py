"""P4765 follow-up, prompted step only. Forward complete prefixes including all post-ablation KV effects."""
from p4765_score import *
from p4762_run import s,t,runner,cpu,gpu,ar,step,platform,traceback
D=R/'space'
def setup():
    x=Atlas('llama');rows=[]
    for i in np.flatnonzero(x.frame==0):
        r=x.rows[i];seq=x.doc['seq'][i];tok=x.tk.encode(r['answer'],add_special_tokens=False).ids
        assert len(seq)==16 and x.token(220)==' 'and x.tk.decode([220]+tok)==' '+r['answer']
        rows.append(dict(row=int(i),prompt=r['text'],correct=r['answer'],seq=seq+[220]+tok[:-1],bare=tok))
    assert len(rows)==776 and max(len(r['bare'])for r in rows)==3 and not (D/'seal.json').exists()
    write(D/'rows.json',rows)
    fs=[D/'rows.json',D/'protocol.md',Path(__file__),R/'seal.json',R/'llama.json',R/'llama/scores.npz',src/'p4765_score.py']
    write(D/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
def verify():
    for f in [R/'seal.json',D/'seal.json']:
        for a,h in read(f).items():assert sha(ROOT/a)==h,a
@t.no_grad()
def run():
    verify();check_write(D,2<<30)
    s.tag='llama';s.folder=MODELS[s.tag];s.out=D
    doc=read(R/'llama.json');assert describe(s.tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        assert not(D/'plan.json').exists()
        s.start=time.time();t.manual_seed(4765);t.set_float32_matmul_precision('highest')
        write(D/'plan.json',dict(model=s.tag,when=time.strftime('%F %T'),seed=4765,seal=sha(D/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,offline=True))
        s.log('init',0)
        cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
        with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
        s.H=cfg.hidden_size;s.init_scores()
        rows=read(D/'rows.json')
        x,p=runner.inputs([r['seq'] for r in rows])
        for j in range(32):
            with s.layers(j)as(b,):
                if j<30:step(b,x,s.rot)
                else:
                    if j==30:x=x[None].repeat(6,1,1,1)
                    for a,arm in enumerate(doc['arms']):
                        ids=doc['ctrl'][str(j)] if arm=='ctrl'else doc['target'][str(j)] if arm in ['off','early'if j==30 else'late']else []
                        def patch(m,args):
                            v=args[0].clone();v[:,15,ids]=0;return (v,)
                        h=b.mlp.down_proj.register_forward_pre_hook(patch)
                        try:step(b,x[a],s.rot)
                        finally:h.remove()
            s.log('block '+str(j),int(90*(j+1)/32))
        w=s.load('lm_head.weight')
        z=x[:,:,15:19].reshape(-1,s.H)
        picks=t.cat([(s.net.model.norm(v)@w.T).argmax(-1)for v in z.split(64)])
        picks=cpu(picks).reshape(6,len(rows),4).transpose(1,0,2)
        np.save(D/'picks.npy',picks)
        assert np.array_equal(picks[:,:,0],np.load(R/'llama/scores.npz')['ids'][[r['row']for r in rows],:,0])
        s.log('complete',100)
def summarize():
    verify()
    x=Atlas('llama');rows=read(D/'rows.json')
    y=np.load(D/'picks.npy');u=np.asarray([r['row']for r in rows])
    assert np.array_equal(y[:,:,0],x.win[u])
    result={};cases=[]
    for a,k in enumerate(x.arms):
        hit=x.hit[u,a];space=y[:,a,0]==220;restored=np.zeros(len(u),bool)
        for j,r in enumerate(rows):
            b=r['bare'];v=y[j,a,1:len(b)+1].tolist()
            if space[j]:
                restored[j]=v==b
                n=next((i+1 for i,(w,z)in enumerate(zip(v,b))if w!=z),len(b))
                cases.append(dict(arm=k,row=r['row'],text=r['prompt'],ref=b,greedyUntilFirstMiss=[220]+v[:n],decoded=x.tk.decode([220]+v[:n]),hit=bool(restored[j])))
        both=hit|restored
        info=dict(both=int((both[::2]&both[1::2]).sum()))
        for role in ('Copy','Synonym'):
            mask=x.role[u]==role
            info[role]=dict(n=int(mask.sum()),initial=int(hit[mask].sum()),space=int(space[mask].sum()),restored=int(restored[mask].sum()),total=int(both[mask].sum()))
        result[k]=info
    write(D/'conclusion.json',result)
    with (D/'case_results.jsonl').open('w',encoding='utf8')as o:
        for c in cases:o.write(json.dumps(c,ensure_ascii=False)+'\n')
    for a in ('clean','off','ctrl'):print(a,result[a])
if __name__=='__main__':
    if 'build'in sys.argv:setup()
    if 'run'in sys.argv:run()
    if 'score'in sys.argv:summarize()
