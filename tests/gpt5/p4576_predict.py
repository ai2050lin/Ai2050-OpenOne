"""Frozen trained predictors, no test pulses used in fitting. Save direction forecasts before scoring."""
from p4576_analyze import *
models=['mean','length','emb','h8','h12']
def design(x):
    # Two sites, separately centered on training cases then row-normalized.
    x=x.reshape(len(x),-1,5120)
    x=norm(x-x[:1336].mean(0))
    return x.reshape(len(x),-1)/np.sqrt(x.shape[1])
def predict():
    check_write(A76,200*2**20)
    y=[]
    for tag in ['native1','float1']:
        s=np.load(ROOT75/tag/'local/score.npy')[:1336].astype('f8')
        y.append(center((s[:,11::2]-s[:,12::2])*2))
    y=np.stack(y,1).reshape(1336,-1)
    z=np.r_[lens[:1336],length]
    name=np.concatenate([pool(field('state',0,0))[:1336],(load76('name0')*(np.arange(11)[None,:]<length[:,None])[...,None]).sum(1)])
    forecasts=[np.tile(y.mean(0),(n,1))]
    for x in [np.eye(12)[z],design(name),design(load76('up8')),design(load76('up12'))]:
        a=x[:1336].astype('f8');v=x[1336:]
        alpha=la.solve(a@a.T+np.eye(1336),y-y.mean(0),assume_a='pos')
        forecasts.append((v@a.T)@alpha+y.mean(0))
    preds=np.stack(forecasts,1).reshape(n,5,2,2,11)
    np.save(A76/'prediction.npy',preds)
    save(A76/'prediction.json',dict(time=clock(),code=sha(Path(__file__)),pred=sha(A76/'prediction.npy'),models=models))
    print('forecast',sha(A76/'prediction.npy'))
def analyze():
    check_write(R,200*2**20)
    check(Path(__file__),jsonread(A76/'prediction.json')['code'])
    check(A76/'prediction.npy',jsonread(A76/'prediction.json')['pred'])
    z=np.load(D76/'site.npz')['z']
    cols=[np.sqrt(np.load(A76/'edges.npz')['data']).reshape(n,-1),np.load(A76/'mse.npy')[:,:,0],z.reshape(n,4)]
    report={}
    gold=np.repeat([p['gold']for p in plants],4)
    pred=np.load(A76/'prediction.npy')
    for t,tag in enumerate(['bf','fp']):
        raw=np.load(D76/(tag+'.npz'))
        s=raw['score'].astype('f8')
        y=center(s-s[:,:1])
        need(np.array_equal(y[:,9],y[:,11])and np.isfinite(y).all(),'self')
        slopes=(y[:,1:5:2]-y[:,2:5:2])*2
        pp=pred[:,:,t]
        cols.extend([y.reshape(n,-1),pp.reshape(n,-1)])
        def diff(a):return a[::2]-a[1::2]
        results={}
        for name,g in zip(['zero']+models,[0*slopes]+list(pp.transpose(1,0,2,3))):
            base=mse(slopes);loss=mse(slopes-g)
            results[name]=dict(mse=loss.mean(0).tolist(),pooled=(1-loss.mean(0)/base.mean(0)).tolist(),
             gain=gain(base,loss),adv=bs(loss-mse(slopes-pp[:,-1])),
             focus=gain(mse(diff(slopes)),mse(diff(slopes-g))))
        total=mse(y[:,9])
        def val(i):return mse(y[:,i]-y[:,9])if i<9 else mse(y[:,i])
        def stat(x):
            return dict(pooled=float(1-x.mean()/total.mean()),ci=gain(total,x),mean=float(x.mean()))
        effects={}
        for i in [5,6,7,8,10,12,13,14]:
            arm=doc['design']['arms'][i]
            ctrl=5 if i<9 else 10
            effects[arm]={**stat(val(i)),'vsRoll':bs(val(ctrl)-val(i)),
                'flips':int((s[:,i].argmax(1)!=s[:,0 if i<9 else 9].argmax(1)).sum()),
                'dose':float(raw['dose'][:,i].mean())}
        pick=s.argmax(2)
        report[tag]=dict(total=total.mean(),pred=results,clamp=effects,baseFlips=int((pick[:,0]!=pick[:,9]).sum()),
            correct=int((pick[:,0]==gold).sum()),byCell=(pick[:,0]==gold).reshape(N,4).sum(0).tolist(),
            majority=int(np.bincount(gold).max()),freq=np.bincount(pick[:,0],minlength=11).tolist(),
            norm=mse(slopes).mean(0).tolist(),zshift=mse((z[:,0]-z[:,1]).T).tolist())
        print(tag,'early MSE',total.mean(),'prediction',[results[k]['pooled']for k in models],
              'paths',[(k,v['pooled'])for k,v in effects.items()],flush=True)
    report['kernel']=jsonread(A76/'kernel.json')
    report['edges']=jsonread(A76/'edges.json')
    save(A76/'report.json',report)
    data=np.column_stack(cols).astype('<f4')
    need(data.shape==(1752,623)and np.isfinite(data).all(),'tile')
    atlas=R/'atlas';atlas.mkdir(exist_ok=True)
    data.tofile(atlas/'tiles.bin')
    edge=np.load(A76/'edges.npz')
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for i,p in enumerate(plants):
        p.update(match=bool(edge['match'][i]),strict=bool(edge['strict'][i]),pieces=[[tok.decode([x])for x in v]for v in p['token']])
    board=dict(schema='clamp.v1',snapshot=doc['snapshot']['model_snapshot'],frames=sel['frames'],suffix=sel['suffix'],
               plants=plants,summary=report,arms=doc['design']['arms'],hashes=[hashlib.sha256(row).hexdigest()for row in data])
    save(atlas/'board.json',board)
    print('board',sha(atlas/'board.json'))
if __name__=='__main__':
    with threadpool_limits(limits=4):
        if sys.argv[-1]=='predict':predict()
        elif sys.argv[-1]=='score':analyze()
