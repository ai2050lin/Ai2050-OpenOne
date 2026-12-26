from p4634_score import *
def forecast():
    assert not (F/'test1/y.npy').exists()and not (F/'statepred.npz').exists()
    check_write(F,1<<30)
    rr=read(F/'design.json')['rows']
    tr=read(F/'lock.json')['train'];zz=read(F/'fit1/audit.json')['ix']
    test=[i for i,o in enumerate(rr)if not o['frame']and not o['form']and not o['tf']and o['kind']=='main' and (o['tag']=='test'or (o['tag']=='local'and o['id']!='ACFI'))]
    X=np.load(F/'fit1/gr.npy')[[zz.index(i)for i in tr]].reshape(len(tr),-1).astype(float)
    assert len(test)==145
    a=np.load(F/'early1/features.npz')['z'].transpose(1,0,2,3).reshape(len(rr),-1).astype(float)
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    w=a@a[tr].T
    w=(w+w*w)*.5
    u=X.mean(0)
    pred=u+w[test]@np.linalg.solve(w[tr]+.1*np.eye(len(tr)),X-u)
    np.savez(F/'statepred.npz',mean=u.reshape(14,-1).astype('f'),pred=pred.reshape(len(test),14,-1).astype('f'),test=test)
    import time
    (F/'statelock.json').write_text(json.dumps(dict(time=time.strftime('%F %T'),state=sha(F/'statepred.npz'),protocol=sha(F/'transfer.md'))),'utf8')
    print((F/'statelock.json').read_text())
@t.no_grad()
def run(rr):
    lock=read(F/'statelock.json');assert lock['state']==sha(F/'statepred.npz') and lock['protocol']==sha(F/'transfer.md')
    p=np.load(F/'statepred.npz');ix=p['test'];u=p['mean'];pred=p['pred']
    a=valid('test1');order=read(a/'audit.json')['ix'];sel=[order.index(i)for i in ix]
    x,last,start,stop=inputs([rr[i]for i in ix]);del x
    hs=np.load(valid('early1')/'hs14.npy',mmap_mode='r')[2*ix];last=last[::2]
    v=np.load(a/'gr.npy')[sel]
    rms=lambda x:np.linalg.norm(x,axis=-1,keepdims=True)
    scaled=u*rms(v)/rms(u).clip(1e-10)
    arr=[0,u,pred,v,v-u,scaled]+[np.roll(v,j,axis=-1)for j in [17,509,1729]]
    z=t.from_numpy(hs).cuda().repeat(len(arr),1,1,1)
    for k,w in enumerate(arr[1:],1):
        z[k,:,:14].add_(t.from_numpy(w).cuda())
    for i in range(14,40):
        s.fwd(z.flatten(0,1),i,40);s.log('transfer B'+str(i),5+int(3.6*(i-13)))
    y=t.stack([s.score(b,last)[:,:11]for b in z]).cpu().numpy()
    e=float(abs(y[[0,3]]-np.load(a/'y.npy')[[0,3]][:,sel]).max())
    print('replay',e);assert e<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    Y=y[:,:,10].astype(float)-y[:,:,9];d=Y-Y[0]
    h=d[3]-d[1]-d[4]
    f=np.array([rr[j]['group']for j in ix[:138]])
    summary=dict(error=e,items=['base','mu','pred','actual','residual','scaled','roll17','roll509','roll1729'],means=d[:,:138].mean(1).tolist(),std=d[:,:138].std(1).tolist(),rms=np.sqrt(np.mean(d[:,:138]**2,1)).tolist(),nonlinear=ci34(f,h[:138]),nonlinearRms=float(np.sqrt(np.mean(h[:138]**2))),local=d[:,138:].T.tolist(),state_gain=relative(f,((v-pred)**2).sum((1,2))[:138],((v-u)**2).sum((1,2))[:138]),vsMean=relative(f,(d[3]-d[2])[:138]**2,(d[3]-d[1])[:138]**2),vsRoll=ci34(f,(abs(d[3])-abs(d[6:]).mean(0))[:138]),vsMeanY=relative(f,(d[3]-d[2])[:138]**2,(d[3][:138]-read(F/'lock.json')['mean'][2])**2))
    write(s.out/'summary.json',summary)
if __name__=='__main__':
    if len(sys.argv)==1:forecast()
    else:launch34(run)
