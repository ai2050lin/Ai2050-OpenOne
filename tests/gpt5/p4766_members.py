from p4766_generate import *
def panel(d):
    rows=read(R/'llama_rows.json')
    q=read(previous/'llama.json')
    for i,r,seq in legacy():
        assert r['role']=='Copy'
        d['seq'].append(seq);d['ref'].append(q['ref'][i]);d['literal'].append(q['literal'][i])
        rows.append(dict(text=r['text'],name=r['answer'],answer=r['answer'],syn=r['other'],word=i,split='old',numbers=0,order=r['order'],role=0,frame=0))
    return rows
def decompose(d):
    rows=panel(d)
    x,p=runner.inputs(d['seq'])
    with t.no_grad():
        for j in range(30):
            with s.layers(j)as(b,):step(b,x,s.rot)
            s.log('natural B'+str(j),j+1)
        h=x[ar(len(p)),p].clone();w=s.load('lm_head.weight')
        with s.layers(30,2)as blocks:
            bank=[step(b,x,s.rot,s.W)for b in blocks]
            clean=x[ar(len(p)),p].clone();del x
            arms=d['arms'];assert len(arms)==44
            refs=gpu(d['ref']);other=gpu(d['literal'])
            pool=np.arange(32);groups={}
            for stage,lo,hi,C in [('discovery',0,448,38),('held_old',448,len(p),44)]:
                if lo:
                    groups=read(s.out/'selection.json')['groups']
                logs=collections.defaultdict(list)
                for a in range(lo,hi,16):
                    z=slice(a,min(a+16,hi));n=len(p[z]);ix=ar(n).repeat(C)
                    y=h[z][ix]
                    for l,b in enumerate(blocks):
                        j=str(30+l);ids=d['target'][j];peer=d['ctrl'][j];start=2 if l else 0
                        actions=[]
                        for c,key in enumerate(arms[:C]):
                            perm=key=='ctrl'or key.endswith('Ctrl')
                            if key in ('off',('late'if l else'early'),'ctrl'):units=pool
                            elif key.startswith('single'):units=[c-6]
                            elif c>=38:
                                sub=groups['format'if key.startswith('format')else'content']
                                units=np.setdiff1d(pool,sub)if key.endswith('Keep')else sub
                            else:continue
                            actions.extend((c,(peer if perm else ids)[u-start])for u in units if start<=u<start+len(ids))
                        def hook(m,args):
                            v=args[0].reshape(C,n,-1);out=v.clone()
                            ai,aj=zip(*actions);out[list(ai),:,list(aj)]=0
                            logs['raw'+j].append(cpu(v[:,:,ids].transpose(0,1)))
                            logs['applied'+j].append(cpu(out[:,:,ids].transpose(0,1)))
                            return (out.reshape_as(args[0]),)
                        hh=b.mlp.down_proj.register_forward_pre_hook(hook)
                        try:y=last(b,y,tuple(v[z][ix]for v in bank[l]),p[z][ix])
                        finally:hh.remove()
                    assert float((y[:n]-clean[z]).abs().max())<.25
                    vocab=s.net.model.norm(y)@w.T
                    val,win=vocab.max(1);base=vocab.logsumexp(1);k=ar(len(ix))
                    for name,v in dict(ids=win,lp=val-base,copy=vocab[k,refs[z][ix]]-base,syn=vocab[k,other[z][ix]]-base,space=vocab[:,220]-base,one=vocab[:,16]-base,klBase=base).items():
                        logs[name].append(cpu(v.reshape(C,n).T))
                    del vocab
                    if (a-lo)%160==0:s.log(stage+f' {a}/{len(p)}',30+int(68*a/len(p)))
                r={k:np.concatenate(v) for k,v in logs.items()}
                assert np.array_equal(r['ids'][:,0],r['ids'][:,1]) and abs(r['lp'][:,0]-r['lp'][:,1]).max()<1e-4
                for j in ('30','31'):assert not np.any(r['applied'+j][:,2])
                np.savez(s.out/(stage+'.npz'),**r)
                if not lo:
                    F=np.logaddexp(r['copy'],r['syn'])-r['space'];M=r['copy']-r['syn']
                    f=(F[::16,6:38]-F[::16,:1]).mean(0)
                    q=M[:,6:38]-M[:,:1];c=(q[::2]-q[1::2]).mean(0)
                    form=np.argsort(-abs(f),kind='stable')[:4].tolist()
                    content=[int(i)for i in np.argsort(-abs(c),kind='stable')if i not in form][:4]
                    write(s.out/'selection.json',dict(groups=dict(format=form,content=content),signedF=f.tolist(),signedC=c.tolist(),sha=sha(s.out/'discovery.npz'),when=time.strftime('%F %T')))
                else:
                    old=np.load(previous/'llama/scores.npz')['ids'][[i for i,r,q in legacy()],:,0]
                    assert np.array_equal(old,r['ids'][-120:,:6])
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[src/('p4766_'+x+'.py')for x in ['llama_panel','members','generate']]+[R/'llama.json',R/'llama_rows.json',R/'llama_protocol.md',previous/'llama/scores.npz',previous/'space/case_results.jsonl',previous/'rows.json',previous/'llama.json']
        assert not(R/'llama_seal.json').exists()
        write(R/'llama_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:run(decompose,'llama')
