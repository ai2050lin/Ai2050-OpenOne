"""Supplement: hold the *observed* generated prefix constant to test persistence after the first choice."""
from p4766_generate import *
def history(d):
    for k,h in read(R/'history_seal.json').items():assert sha(ROOT/k)==h
    z=[r for r in read(R/'generation/full.json')if r['origin']=='old'and r['arm']=='off']
    assert len(z)==120 and all(len(r['seq'])==16 and r['ids'][:2]==[220,16]for r in z)
    x,p=runner.inputs([r['seq']+r['ids'][:-1]for r in z])
    mask=ar(s.W)[None]<=p[:,None];mask[:,:15]=False
    arms=['clean','late','early','off','ctrl']
    for j in range(32):
        with s.layers(j)as(b,):
            if j<30:step(b,x,s.rot)
            else:
                if j==30:x=x[None].repeat(len(arms),1,1,1)
                for a,arm in enumerate(arms):
                    ids=d['ctrl'][str(j)]if arm=='ctrl'else d['target'][str(j)]if arm in ('off','early'if j==30 else 'late')else []
                    def cut(m,args):
                        v=args[0].clone();v[:,15,ids]=0;return (v,)
                    hook=b.mlp.down_proj.register_forward_pre_hook(cut)
                    try:step(b,x[a],s.rot)
                    finally:hook.remove()
        s.log(f'common history B{j}',int(87*(j+1)/32))
    w=s.load('lm_head.weight');a=cpu(mask.nonzero())
    words=gpu([tok for r in z for tok in r['ids']])
    vals=x[:,mask].transpose(0,1)
    store=collections.defaultdict(list)
    for sl in ar(len(a)).split(24):
        lg=s.net.model.norm(vals[sl])@w.T;lp=lg.log_softmax(-1)
        top,ids=lp.topk(3)
        for key,q in dict(top=top,ids=ids,observed=lp.gather(2,words[sl,None,None].expand(-1,len(arms),1)).squeeze(2)).items():store[key].append(cpu(q))
    f={k:np.concatenate(v)for k,v in store.items()}
    np.savez(s.out/'replay.npz',**f,positions=a,observedIds=cpu(words))
    ids=f['ids'][:,:,0];ok=(ids==cpu(words)[:,None])
    assert np.all(ok[:,3])
    assert np.array_equal(ids[a[:,1]>15,0],ids[a[:,1]>15,1])and np.array_equal(ids[a[:,1]>15,2],ids[a[:,1]>15,3])
    rec={}
    for j,arm in enumerate(arms):
        eq=ok[:,j]
        rec[arm]=dict(afterSpace=int(eq[a[:,1]==16].sum()),afterOne=int(eq[a[:,1]==17].sum()),nAfterOne=int((a[:,1]==17).sum()),
          completeAfterOne=sum(int(eq[(a[:,0]==i)&(a[:,1]>=17)].all())for i in range(120)if len(z[i]['ids'])>=3),
          completeAfterSpace=sum(int(eq[(a[:,0]==i)&(a[:,1]>=16)].all())for i in range(120)),
          seenPositions=int((a[:,1]>=17).sum()),different=int((~eq&(a[:,1]>=17)).sum()),
          maxDelta=float(abs(f['observed'][a[:,1]>=16,j]-f['observed'][a[:,1]>=16,3]).max()))
    write(s.out/'report.json',rec);print(rec)
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not(R/'history_seal.json').exists()
        fs=[Path(__file__),R/'history_protocol.md',R/'generation/full.json',R/'llama_seal.json']
        write(R/'history_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:run(history,'history')
