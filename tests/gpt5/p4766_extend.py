"""Bounded continuation of all 48-step censored cases; use identical position zero intervention."""
from p4766_generate import *
def generate(d):
    tk=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    for k,hsh in read(R/'extend_seal.json').items():assert sha(ROOT/k)==hsh
    data=[q for q in read(R/'generation/full.json')if q['stop']=='limit']
    assert len(data)==70
    replay=[r['ids'].pop()for r in data]
    for r in data:r['stop']=None
    x,p=runner.inputs([r['seq']+r['ids']for r in data])
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    pos=rope(x,ar(s.W+82)[None]);kv={};cache={}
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
    for h in range(81):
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
                        v[row[:,None],p[start+row,None]-47,gpu(d[key][str(j)])[None]]=0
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
            if h==0:assert ids[a]==replay[i]
            if ids[a]==s.net.config.eos_token_id:r['stop']='EOS'
            elif '\n' in z.lstrip(' \t\n'):r['stop']='line'
            elif h==80:r['stop']='limit'
            else:keep.append(a)
        idx=np.array(keep,dtype=np.int64);active=active[idx];p=p[idx]
        s.log(f'token {h+48}/128 remain {len(p)}',16+int((h+1)*83/81))
        if not len(p):break
    write(s.out/'full.json',data)
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not(R/'extend_seal.json').exists()
        write(R/'extend_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),R/'generation/full.json',R/'extend_protocol.md']})
    else:run(generate,'extension')
