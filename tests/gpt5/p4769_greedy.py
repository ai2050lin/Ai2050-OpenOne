from p4769_run import *
def prepare():
    files=[R/'decode_seal0.json',src/'p4769_decode.py',Path(__file__),R/'seal.json',R/'decode_protocol.md',*[R/'main'/k for k in ['lock.json','scores.npz','audit.json','source.npz','done.json']]]
    assert not (R/'decode_seal.json').exists()
    write(R/'decode_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
def greedy(d):
    tk=Tokenizer.from_file(str(s.folder/'tokenizer.json'));seq=d['seq']
    rows=read(R/'rows.json');m=R/'main';audit=read(m/'audit.json')
    obs=np.load(m/'scores.npz');unit=obs['units'].tolist();ids0=read(m/'lock.json')['groups'][8]
    col=[unit.index(u)for u in ids0];z0=gpu(obs['z'][0]);src0=gpu(np.load(m/'source.npz')['v'][:,2])
    groups=read(m/'lock.json')['groups']
    extra=[[12529],[7122],[10439],[289]]+groups[:8]
    def single(y,z,subset,down):
        keep=[]
        for i in subset.split(64):
            data=[y[i]]+[y[i]-z[i][:,[unit.index(u) for u in g]]@down[:,g].T for g in extra]
            con=t.stack(data,1)
            lg=s.net.model.norm(con.flatten(0,1))@w.T
            val,ix=lg.max(1);lk=lg.logsumexp(1)
            own=ix.reshape(len(i),-1)[:,0].repeat_interleave(len(data))
            lp=lg[ar(len(lg)),own]-lk
            keep.extend(cpu(t.stack((ix.float(),lp),1).reshape(len(i),-1,2)).tolist())
        return keep
    trials=[dict(pos=i,arm=a,ids=[],z=[],local=[])for i,r in enumerate(rows)if not r['train']and (r['frame']or r['mode']!='pair') for a in (['clean','list','via']if r['frame']else ['clean'])]
    num=len(trials)
    def update(b,j,x,p,chunk):
        hooks=[];ptr=[0]
        def patch(m,args):
            a=args[0].clone();l=len(a);k=ptr[0];ptr[0]+=l
            for i in range(l):
                r=chunk[i+k];q=(r['pos']-416)*4;h=p[i+k]
                if j==14 and r['arm']!='clean':a[i,h,1536:1664]-=src0[q]
                if j==31:
                    if r['arm']=='via':a[i,h,ids0]=z0[q,col]
                    capture.append(a[i,h,unit])
            return (a,)
        if j in [14,31]:hooks.append((b.self_attn.o_proj if j==14 else b.mlp.down_proj).register_forward_pre_hook(patch))
        try:return step(b,x,s.rot,s.W)
        finally:
            for h in hooks:h.remove()
    cache={};num=len(trials)
    for j,b in enumerate(s.net.model.layers):
        cache[j]={}
        for k in b.state_dict():
            name=f'model.layers.{j}.'+k
            with s.safe_open(s.folder/s.index[name],framework='pt',device='cpu')as f:
                v=f.get_tensor(name)
                cache[j][k]=v.cuda() if j<17 else v.clone()
        if j%8==7:s.log(f'cache B{j}',(j+1)//4)
    w=s.load('lm_head.weight')
    already=0
    for stage in ['held']:
        data=trials
        for a in range(0,len(data),240):
            chunk=data[a:a+240];x,p=runner.inputs([seq[r['pos']]for r in chunk])
            rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
            pos=rope(x,ar(s.W+9)[None])
            kv={};active=np.arange(len(chunk))
            for h in range(6):
                capture=[]
                if h:
                    x=s.load('model.embed_tokens.weight',t.tensor([chunk[i]['ids'][-1]for i in active]))[:,None]
                    mask=t.cat([ar(s.W)[None]<=p[:,None],t.ones(len(p),h,dtype=t.bool,device='cuda')],1)[:,None,None]
                    rot=tuple(r[0,p+h,None,:]for r in pos)
                for j,b in enumerate(s.net.model.layers):
                    b.load_state_dict({k:v.cuda().float()for k,v in cache[j].items()},assign=True)
                    if h==0:kv[j]=tuple(v.cpu()for v in update(b,j,x,p,chunk))
                    else:
                        past=Append(tuple(v[subset].cuda()for v in kv.pop(j)),0)
                        if j==31:hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,u:capture.append(u[0][:,0,unit]))
                        x=b(x,position_embeddings=rot,past_key_values=past,attention_mask=mask,use_cache=False)
                        if j==31:hook.remove()
                        kv[j]=tuple(v.cpu()for v in past.full);del past
                    if j==31:down=b.mlp.down_proj.weight
                    b.to_empty(device='meta')
                y=x[:,0]if h else x[ar(len(p)),p]
                ids=cpu(t.cat([(s.net.model.norm(a)@w.T).argmax(-1)for a in y.split(48)]))
                gate=t.stack(capture)if not h else capture[0]
                test=[i for i,bx in enumerate(active)if chunk[bx]['arm']=='clean']
                if test:
                    for ix0,ab in zip(test,single(y,gate,gpu(test),down)):chunk[active[ix0]]['local'].append(ab)
                activity=cpu(gate);keep=[];del down
                for i,bx in enumerate(active):
                    r=chunk[bx];r["z"].append(activity[i].tolist())
                    if not h:
                        r['natural']=int(ids[i])
                        r['ids']=[int(ids[i])]
                    else:r['ids'].append(int(ids[i]))
                    r['text']=tk.decode(r['ids'],skip_special_tokens=False)
                    if r['ids'][-1]!=s.net.config.eos_token_id:keep.append(i)
                subset=np.asarray(keep,np.int64);p=p[subset];active=active[subset]
                s.log(f'{stage} {a}+{len(chunk)}/{len(data)} at {h+1}/6',8+int(90*(already+len(chunk)*(h+1)/6)/num))
                if not len(p):break
            del kv
            already+=len(chunk)
        write(s.out/(stage+'.json'),data)
    mismatches=[];count=0
    for r in data:
        for h,i in enumerate(r['ids'][:4]):
            if h and (r['arm']!='clean'or r['ids'][:h]!=[220,16,13][:h]):break
            count+=1
            if int(obs['top'][(r['pos']-416)*4+h,audit['arms'].index(r['arm']),0])!=i:mismatches.append([r['pos'],r['arm'],h])
    write(s.out/'check.json',dict(count=count,errors=mismatches,units=unit,extra=extra))
    assert len(mismatches)<.01*count
if __name__=='__main__':
    if 'seal'in sys.argv:prepare()
    else:run(greedy,'decode')
