from p4769_retry import *
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    data=read(R/'llama.json')
    items=read(R/'rows.json');examples=[];ss=[];regs=[]
    for block in range(64):
        for inv in range(2):
            demos=[]
            for x,(word,q,ans) in enumerate([('piano','instrument or furniture','instrument'),('desk','instrument or furniture','furniture')]):
                first=(block//2)%2
                task=x^inv
                hdr=''.join(F[0][int(task!=v)]+': '+S[v]+'\n'for v in [first,1-first])
                demos.append(f'Item: {word}\nChoose the category: {q}.\n{hdr}Answer: '+('1. 'if x else '')+ans+'\n\n')
            demo=''.join(demos[::1 if block%2==0 else -1])
            for j in range(8):
                idx=416+block*21+j
                item=items[idx]
                text=demo+item['text'];seq=tk.encode(text).ids
                tail=data['seq'][idx][1:]
                assert seq[-len(tail):]==tail
                examples.append(dict(item,text=text,inv=inv,original=idx))
                ss.append(seq);regs.append([0]*(len(seq)-len(tail))+data['reg'][idx][1:])
        assert len(set(tuple(sorted(x))for x in ss[-16:]))==1
    print(len(examples),max(map(len,ss)))
    write(R/'calib_input.json',dict(rows=examples,seq=ss,reg=regs))
    files=[Path(__file__),R/'calib_input.json',R/'calib_protocol.md',R/'seal.json',R/'main/lock.json',R/'stats.json']
    assert not (R/'calib_seal.json').exists()
    write(R/'calib_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
def experiment(d,train,groups=None):
    sl=slice(None);rows=d['rows'];n=len(rows)
    x,lastpos=runner.inputs([r+[220,16,13]for r in d['seq'][sl]])
    ids=ar(n);qid=ids.repeat_interleave(4)
    p=(lastpos[:,None]+ar(4)[None]-3).flatten()
    reg=gpu([a+[0]*(s.W-len(a))for a in d['reg'][sl]])
    labels=gpu([r['target']+r['wrong']for r in rows])[qid]
    width=16
    links=[[(i//width)*width+((i%width)^m)for m in (2,3)]if r['mode']=='pair'else[i,i]for i,r in enumerate(rows)]
    for i,r in enumerate(rows):
        if r['mode']=='pair':
            for m,k in enumerate(links[i]):
                a=rows[k]
                assert a['mode']=='pair' and all(a[g]==r[g]for g in ['inv','frame','order','obj']) and a['far']!=r['far'] and a['active']==(r['active']^m)
    donor=gpu(links)[qid]*4+(ar(len(p))%4)[:,None]
    logs=[];stages=[]
    if not train:units=sorted(set(sum(groups,[])))
    for j in range(32):
        if j==14:
            v=x[qid,p].clone()
            if not train:y=v[None].repeat(len(heads),1,1)
        with s.layers(j)as(b,):
            buf=[];ptr=[0]
            def probe(m,u):
                a=u[0];l=len(a);k=ptr[0];ptr[0]+=l
                h=a[ar(l)[:,None],p.view(n,4)[k:k+l]].reshape(4*l,-1)
                buf.append(h[:,26*128:27*128].clone()if j==14 else h)
            hooks=[]
            if j==14:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(probe))
            if j==31 and train:hooks.append(b.mlp.down_proj.register_forward_pre_hook(probe))
            try:kv=step(b,x,s.rot,s.W)
            finally:
                for hook in hooks:hook.remove()
            if j==14:
                vec,mass,A=partition(b,v,kv,p,reg,qid)
                ctrl,scale=headplan(b,vec,t.cat(buf),donor)
                np.savez(s.out/('sourceTrain.npz'if train else 'source.npz'),v=cpu(vec),mass=cpu(mass),attention=cpu(A),ctrl=cpu(ctrl),scale=cpu(scale),donor=cpu(donor))
            if j>=14 and not train:changed(b,j,y,kv,p,qid,vec,ctrl,units,logs)
            if j==31:down=b.mlp.down_proj.weight.clone()
            del kv
        if j%2==1:s.log(('discovery'if train else 'held')+f' B{j}',int((j+1)*.65)if train else int((j+1)*2.65))
    real=x[qid,p];del x
    w=s.load('lm_head.weight');ref=score(real,w,labels)
    if train:
        z=t.cat(buf)
        np.savez(s.out/'train.npz',**ref,z=cpu(z))
        return discover(real,z,w,down,labels,gpu([r['mode']=='pair'for r in rows]))
    z=t.cat(logs,1);qwidth=z.shape[1]
    data=collections.defaultdict(list)
    def push(yi):
        for k,v in score(yi,w,labels).items():data[k].append(v)
    for yy in y:push(yy)
    def diff(g,refarm=0,tozero=True):
        c=[units.index(u)for u in g];zz=z[0][:,c]
        if not tozero:zz=zz-z[refarm][:,c]
        return zz@down[:,g].T
    for j,g in enumerate(groups[:10]):
        push(y[0]-diff(g))
        if j%3==0:s.log('MLP '+str(j),87+j)
    acts=t.stack([diff(g)for g in groups[:4]])
    push(y[0]-diff(groups[8])+acts[ar(qwidth)%4,ar(qwidth)])
    for g in groups[8:10]:push(y[2]+diff(g,2,False))
    push(y[0]-diff(UNITS))
    a={k:np.stack(v,1)for k,v in data.items()}
    assert a['top'].shape==(n*4,len(arms),3)
    np.savez(s.out/'scores.npz',**a,z=cpu(z),units=units)
    np.savez(s.out/'natural.npz',**ref)
    bad=np.flatnonzero(ref['top'][:,0]!=a['top'][:,0,0])
    err=abs(ref['lp']-a['lp'][:,0]).max()
    write(s.out/'audit.json',dict(arms=arms,bad=bad.tolist(),maxerr=float(err)))
    assert len(bad)<len(p)*.01 and err<.03 and np.array_equal(a['top'][:,0],a['top'][:,1])

if __name__=='__main__':
    if 'seal'in sys.argv:prepare()
    else:run(lambda _:experiment(read(R/'calib_input.json'),False,read(R/'main/lock.json')['groups']),'calib')
