from p4768_path import *
def prepare():
    rows=read(R/'rows.json')[N:];main=R/'main'
    f=np.load(main/'scores.npz');idx=arms.index
    near=np.load(main/'prediction.npz')['near']
    assert sha(main/'prediction.npz')==read(main/'forecast.json')['sha']
    hold=[j for j,r in enumerate(rows)if r['frame']==1 and r['task']==(r['obj']+r['lang'])%3]
    assert len(hold)==384
    choices=sorted(set(near[:,hold].ravel().tolist()))
    p=R/'decode_input.json';tr=np.load(main/'train.npz')['ids']
    targets=[dict(pos=k,tid=int(tr[k,0]),arms=['train']) for k in choices]
    plans=[dict(pos=N+i,tid=int(f['ids'][i,idx(a),0]),arms=[a])for i in hold for a in ['clean','cutBoth','allBack','ctrlBack']]
    print('train',len(targets),'held branches',len(plans))
    write(p,dict(training=targets,held=plans,heldRows=hold,near=near[:,hold].tolist()))
    fs=[Path(__file__),p,R/'seal.json',R/'decode_protocol.md',*[main/x for x in ['lock.json','train.npz','scores.npz','prediction.npz','audit.json']]]
    assert not (R/'decode_seal.json').exists()
    write(R/'decode_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
def visit(b,j,x,p,chunk,rank,refs):
    if chunk[0]['arms']==['train'] or j not in [rank['object'][0],rank['format'][0],rank['layer']]:
        return step(b,x,s.rot,s.W)
    ptr=[0]
    def patch(m,args):
        a=args[0].clone();batch=len(a);start=ptr[0];ptr[0]+=batch
        for i in range(batch):
            r=chunk[start+i];k=r['arms'][0];pos=p[start+i];q=r['pos']-N
            if k=='clean':continue
            if j==rank['layer']:
                if k=='cutBoth':continue
                ids=rank['ctrl'] if k=='ctrlBack'else rank['objects']+rank['formats']
                part=slice(16,32)if k=='ctrlBack'else slice(0,16)
                a[i,pos,ids]=refs['raw'][q,0,part]
            else:
                for key,col in [('object',0),('format',2)]:
                    layer,h,_=rank[key]
                    if j==layer:a[i,pos,h*128:h*128+128]-=refs[key][q,col]
        return (a,)
    m=b.mlp.down_proj if j==rank['layer']else b.self_attn.o_proj
    hook=m.register_forward_pre_hook(patch)
    try:return step(b,x,s.rot,s.W)
    finally:hook.remove()
def greedy(d):
    plan=read(R/'decode_input.json')
    tk=Tokenizer.from_file(str(s.folder/'tokenizer.json'));seq=d['seq']
    rank=read(R/'main/lock.json')['selection'];srcf=np.load(R/'main/scores.npz')
    refs={k:gpu(srcf[k])for k in ['object','format','raw']}
    cache={};num=sum(len(plan[t])for t in ('training','held'))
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
    for stage in ['training','held']:
        data=plan[stage]
        for a in range(0,len(data),320):
            chunk=data[a:a+320];x,p=runner.inputs([seq[r['pos']]for r in chunk])
            rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
            pos=rope(x,ar(s.W+9)[None])
            kv={};active=np.arange(len(chunk))
            for h in range(8):
                if h:
                    x=s.load('model.embed_tokens.weight',t.tensor([chunk[i]['ids'][-1]for i in active]))[:,None]
                    mask=t.cat([ar(s.W)[None]<=p[:,None],t.ones(len(p),h,dtype=t.bool,device='cuda')],1)[:,None,None]
                    rot=tuple(r[0,p+h,None,:]for r in pos)
                for j,b in enumerate(s.net.model.layers):
                    b.load_state_dict({k:v.cuda().float()for k,v in cache[j].items()},assign=True)
                    if h==0:kv[j]=tuple(v.cpu()for v in visit(b,j,x,p,chunk,rank,refs))
                    else:
                        past=Append(tuple(v[subset].cuda()for v in kv.pop(j)),0)
                        x=b(x,position_embeddings=rot,past_key_values=past,attention_mask=mask,use_cache=False)
                        kv[j]=tuple(v.cpu()for v in past.full);del past
                    b.to_empty(device='meta')
                y=x[:,0]if h else x[ar(len(p)),p]
                ids=cpu(t.cat([(s.net.model.norm(a)@w.T).argmax(-1)for a in y.split(48)]))
                keep=[]
                for i,bx in enumerate(active):
                    r=chunk[bx]
                    if not h:
                        r['natural']=int(ids[i])
                        r['ids']=[int(ids[i])]
                    else:r['ids'].append(int(ids[i]))
                    r['text']=tk.decode(r['ids'],skip_special_tokens=False)
                    if r['ids'][-1]!=s.net.config.eos_token_id:keep.append(i)
                subset=np.asarray(keep,np.int64);p=p[subset];active=active[subset]
                s.log(f'{stage} {a}+{len(chunk)}/{len(data)} at {h+1}/8',8+int(90*(already+len(chunk)*(h+1)/8)/num))
                if not len(p):break
            del kv
            already+=len(chunk)
        write(s.out/(stage+'.json'),data)
        mismatches=[r['pos']for r in data if r['natural']!=r['tid']]
        write(s.out/(stage+'_audit.json'),mismatches)
        assert not mismatches,mismatches
        if stage=='training':
            by={r['pos']:r['ids']for r in data}
            write(s.out/'forecast.json',dict(when=time.strftime('%F %T'),predictions=[[by[i]for i in group]for group in plan['near']],heldRows=plan['heldRows']))
if __name__=='__main__':
    if 'seal'in sys.argv:prepare()
    else:run(greedy,'decode')
