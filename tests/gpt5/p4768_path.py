from p4768_discover import *
arms=['clean','replay','objCut','fmtCut','objCtl','fmtCtl','objWrong','fmtWrong','cutBoth','objBack','fmtBack','allBack','ctrlBack','objGroup','fmtGroup','groupBoth','groupCtrl','objHead','fmtHead','terminalOff','terminalBack','head14Off']
def run_causal(b,j,kv,y,P,plan,bank,logs):
    C=len(arms);ix=arms.index
    for sl in P.i.split(16):
        n=len(sl);r=sl.repeat(C);handles=[]
        def edit(m,args):
            a=args[0].reshape(C,n,32,128).clone()
            if j==31:
                logs['h14'].append(cpu(a[:,:,14].transpose(0,1)))
                a[ix('head14Off'),:,14]=0
            for role,key in enumerate(['object','format']):
                layer,head,peer=plan[key]
                if j!=layer:continue
                vec=bank[key][sl];region=role*2
                part=vec[:,region]
                def mag(x,h):return (x@m.weight[:,128*h:128*(h+1)].T).norm(dim=-1)
                err=(vec.sum(1)-a[0,:,head]).abs().max().item()
                assert err<.002,(key,err)
                target=mag(part,head)
                ctrl=a[0,:,peer];same=ctrl*(target/mag(ctrl,peer).clamp_min(1e-8))[:,None]
                other=vec[:,2-region];wrong=other*(target/mag(other,head).clamp_min(1e-8))[:,None]
                norms=t.stack((target,mag(same,peer),mag(wrong,head)),1)
                logs[key+'Norm'].append(cpu(norms));assert t.allclose(norms,norms[:,:1],atol=.001,rtol=.001)
                prefix='fmt'if role else 'obj'
                a[ix(prefix+'Ctl'),:,peer]-=same
                a[ix(prefix+'Wrong'),:,head]-=wrong
                a[ix(prefix+'Head'),:,head]=0
                a[[ix(k)for k in [prefix+'Cut','cutBoth','objBack','fmtBack','allBack','ctrlBack','terminalBack']],:,head]-=part
            return (a.reshape_as(args[0]),)
        def unit(m,args):
            z=args[0].reshape(C,n,-1);a=z.clone()
            if j==31:
                logs['terminal'].append(cpu(z[:,:,UNITS].transpose(0,1)))
                a[ix('terminalOff'),:,UNITS]=0
                a[ix('terminalBack')][:,UNITS]=z[0,:,UNITS]
            else:
                o=plan['objects'];f=plan['formats'];ctrl=plan['ctrl']
                logs['raw'].append(cpu(z[:,:,o+f+ctrl].transpose(0,1)))
                for k,q in [('objBack',o),('fmtBack',f),('allBack',o+f),('ctrlBack',ctrl)]:a[ix(k)][:,q]=z[0,:,q]
                for k,q in [('objGroup',o),('fmtGroup',f),('groupBoth',o+f),('groupCtrl',ctrl)]:a[ix(k),:,q]=0
                logs['applied'].append(cpu(a[:,:,o+f+ctrl].transpose(0,1)))
            return (a.reshape_as(args[0]),)
        if j in (plan['object'][0],plan['format'][0],31):handles.append(b.self_attn.o_proj.register_forward_pre_hook(edit))
        if j in (plan['layer'],31):handles.append(b.mlp.down_proj.register_forward_pre_hook(unit))
        try:y[:,sl]=last(b,y[:,sl].reshape(-1,s.H),tuple(a[r]for a in kv),P.p[r]).reshape(C,n,-1)
        finally:
            for h in handles:h.remove()
def held(d,design,results,targets,plan):
    P=Panel(d,False);pairs=diff_index(P);bank={};logs=collections.defaultdict(list);C=len(arms)
    start=min(plan['object'][0],plan['format'][0])
    for j in range(32):
        if j in [0,8,14]:P.state()
        if j==14:
            forecast(P,design,results,targets)
            np.savez(s.out/'inputs.npz',**{'x'+str(k):np.concatenate((a,b),axis=1)for k,(a,b)in enumerate(zip(design,P.features))})
        if j==start:y=P.g()[None].repeat(C,1,1)
        with s.layers(j)as(b,):
            v,kv,_=normal(b,P)
            if j in (plan['object'][0],plan['format'][0]):
                z,A=source(b,v,kv,P)
                for k in ('object','format'):
                    layer,head,_=plan[k]
                    if j==layer:
                        bank[k]=z[:,head].clone()
                        logs[k+'Attention'].append(cpu(A[:,head]))
                del z,A
            if j>=start:run_causal(b,j,kv,y,P,plan,bank,logs)
            del kv
        s.log('hold B'+str(j),27+int(64*(j+1)/32))
    gap=(P.g()-y[0]).abs().max().item()
    w=s.load('lm_head.weight')
    true=score(P.g(),w);out={k:np.concatenate(v)for k,v in logs.items()}
    for k,v in score(y.transpose(0,1).reshape(-1,s.H),w).items():out[k]=v.reshape(P.n,C,*v.shape[1:])
    # conditional comparison: original winning piece vs equal length alternate object's winning piece
    peer=P.i.clone();peer[pairs[0]]=gpu(pairs[1]);peer[pairs[1]]=gpu(pairs[0])
    pool=gpu(out['ids'][:,0,0]);partner=pool[peer]
    for k,who in [('partner',partner),('otherStyle',pool[P.i^1]),('otherTask',pool[P.i//6*6+(P.i%6+2)%6])]:
        col=w[pool]-w[who];out[k+'Id']=cpu(who)
        out[k+'Gap']=cpu(t.cat([(s.net.model.norm(y[:,z])*col[z]).sum(-1)for z in P.i.split(128)],1).T)
    np.savez(s.out/'scores.npz',**out,pairs=pairs,**{k:cpu(z)for k,z in bank.items()})
    np.savez(s.out/'clean.npz',**true)
    bad=np.flatnonzero(out['ids'][:,0,0]!=true['ids'][:,0]);err=float(abs(out['sp'][:,0]-true['sp']).max())
    write(s.out/'audit.json',dict(arms=arms,peak=gap,changed=bad.tolist(),err=err))
    assert len(bad)<P.n*.01 and err<.03
    assert np.array_equal(out['ids'][:,0],out['ids'][:,1])
    assert np.allclose(out['sp'][:,0],out['sp'][:,1],atol=1e-4)
def work(d):held(d,*discover(d))
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[src/f'p4768_{x}.py'for x in ('run','panel','path','discover')]+[R/f for f in ('llama.json','rows.json','verified.json','protocol.md')]+[ROOT/k for k in read(prior67/'seal.json') if k.endswith('.py')]+[src/f'p4767_{x}.py'for x in ('path','panel','run','predict')]
        assert not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:run(work,'main')
