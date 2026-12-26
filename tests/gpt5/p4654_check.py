"""Second numerical checks from raw scores, including scalar external offsets (no rerun)."""
from p4654_audit import *
check_write(B,32<<20)
out={};both=[]
for t in tags:
    q,idx,y,z,st,blocks=load(t)
    correct=(y.argmax(-1)==np.array([o['gold']for o in q['items']])[:,None,None]).all((1,2))
    both.append(correct)
    old=np.load(O53/(t[0]+'1/h8.npy'))[:-2,0].astype(float).reshape(139,3,2,-1)
    new=np.load(B/(t[0]+'1/h8.npy'))[:834,0].astype(float).reshape(139,3,2,-1)
    h=np.stack([old[:,:,0],new[:,:,0],new[:,:,1],old[:,:,1]],axis=2)
    tr=np.array([not v['heldout']for v in q['items']])
    a=h-h[tr].mean(0)
    a/=np.sqrt(np.sum(a*a,axis=-1,keepdims=True))
    s=np.einsum('nijkd,nd->nijk',a[idx],a[idx[:,0],0,0])
    cells=list(csv.DictReader((B/(t+'_interval.csv')).open(encoding='utf-8-sig')))
    assert len(cells)==304
    for v in cells:
        i=int(v['direction'])
        if not st[i]:continue
        l=float(v['dose']);base=y[idx[i]]
        test=base.copy()
        test[:,:,:,1]+=s[i]*l
        goal=base.argmax(-1);goal[0]=1
        hit=test.argmax(-1)==goal
        assert int(hit[:,:,1:3].all())==int(v['passNew'])
        assert int(hit.all())==int(v['passAll'])
    Y=np.load(B/(t[0]+'3/scores.npy')).astype(float)
    gain=blue(Y[1,:,:4])-blue(Y[0,:,:4])
    delta=axes(gain)
    obs=np.abs(delta['tail'])-np.abs(delta['prefix'])
    out[t]=dict(strictDiff=bootstrap(obs[st],blocks[st]),allDiff=bootstrap(obs,blocks),
        strictCount=int(st.sum()),checked=sum(int(row['strict'])for row in cells))
    assert max(abs(np.array(out[t]['allDiff'])-read(B/(t+'_audit.json'))['contrast']['gain']['tailAdv']))<.001
    print(t,out[t])
clean=np.array([v['clean']for v in q['items']])
out['joint']=int(sum(both[0]&both[1]));out['clean']=int(sum(both[0]&both[1]&clean))
write(B/'checks.json',out)
