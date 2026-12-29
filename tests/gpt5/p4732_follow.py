"""Exploratory Qwen-only post-hoc follow-up. Last-token branch removal and transfer."""
from p4732_run import *
A=R/'follow'
def material():
    A.mkdir(exist_ok=True)
    doc=read(R/'qwen.json')
    tok=Tokenizer.from_file(str(MODELS['qwen']/'tokenizer.json'))
    hist=doc['rows'][632:636]
    rr=hist[:]
    for j,name in enumerate(['Granny Smith apple']+[r['name'] for r in doc['rows'][256:632:8]]):
        for frame,(prefix,suffix) in enumerate([('In a food guide, list the color for the specified part.\nItem: ','\nOne color: "'),('What is the usual color of this food part?\nFood: ','\nAnswer with one word: "')]):
            for part in ['skin','flesh','outer surface','edible interior']:
                text=prefix+name+'\nPart: '+part+suffix
                assert text not in [r['text'] for r in doc['rows']]
                rr.append(dict(name=name,obj=j,frame=frame+10,part=part,text=text,ids=tok.encode(text).ids))
    doc['rows']=rr;write(A/'panel.json',doc)
    write(A/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [A/'panel.json',A/'prereg.md',src/'p4732_follow.py',R/'seal.json',R/'qwen/done.json']})
@t.no_grad()
def go(doc):
    rr=doc['rows'];x,p=runner.inputs([r['ids']for r in rr]);j=ar(len(rr))
    for k in range(40):
        with s.layers(k)as(b,):
            if k<34:
                for v in x.split(32):v.copy_(b(v,position_embeddings=s.rot,use_cache=False))
            elif k==34:
                z,a,_=natural(b,x,p,j>=0,False)
                h=x[j,p]
                off=h-z[:,9998,None]*b.mlp.down_proj.weight[:,9998]
                states={'base':h,'off':off}
            else:
                z,a,mem=natural(b,x,p,j>=0,True)
                # Replay previously altered rows. For new local controls use the same incoming disabled state.
                pre=states['off']
                y=t.stack(list(states.values()))
                att=[]
                def cap(m,args,out):att.append(out[:,0])
                hook=b.self_attn.o_proj.register_forward_hook(cap)
                try:step(b,mem,y[:2],p)
                finally:hook.remove()
                if len(y)>2:
                    for v in y[2:].split(8):step(b,mem,v,p)
                states=dict(zip(states,y.unbind()))
                v=t.cat([q.reshape(2,-1,s.H)[1]for q in att])
                u=states['off']-pre-v
                for key,m in [('A',v),('M',u)]:
                    states[str(k)+key+'cut']=states['off']-m
                    states[str(k)+key+'swap']=states['off']-m+m[j^2]
                # also remove the same branch with 9998 intact
                states[str(k)+'Mon']=states['base']-z@b.mlp.down_proj.weight.T
                states[str(k)+'Aon']=states['base']-a
        s.log('B'+str(k),int(95*(k+1)/40))
    write(A/'arms.json',list(states))
    y=t.stack(list(states.values()))
    assert (last_score(y[0])-last_score(x[j,p])).abs().max()<.005
    full(y)
    L=np.load(A/'scores.npz')['logits']
    l=np.load(R/'qwen/scores.npz')['logits']
    e=float(abs(L[:2,:4]-l[[0,5],376:380]).max())
    write(A/'audit.json',{'replicate':e})
    assert e<.005
if __name__=='__main__':
    if sys.argv[1]=='prepare':material();sys.exit()
    for f,h in read(A/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    check_write(A,2<<30)
    doc=read(A/'panel.json')
    s.tag='qwen';s.out=A;s.folder=MODELS['qwen']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        t.manual_seed(4732);t.set_float32_matmul_precision('highest')
        s.start=time.time();s.log('followup',0)
        cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
        with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
        s.H=cfg.hidden_size;s.init_scores()
        go(doc);s.log('complete',100)
        write(A/'done.json',{f.name:sha(f) for f in A.iterdir() if f.is_file()})
