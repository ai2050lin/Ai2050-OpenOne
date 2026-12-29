"""Within-template diagnostics, not extra primary tests."""
from p4735_score import *
def trace(tag):
    d=R/tag;doc=read(R/f'{tag}.json')
    u=np.load(d/'map.npz');T=u['T'].astype(float);g=u['gu'].astype(float)
    H=u['H'].astype(float);M=u['M'].astype(float);f=np.load(d/'forecast.npz')
    index=read(R/f'{tag}_balance.json');result={}
    def center(x):
        y=x[:1280].reshape((320,4)+x.shape[1:])
        return (y-y.mean(0,keepdims=True)).reshape((1280,)+x.shape[1:])
    for j in range(3):
        sel=index[str(j)];dest=g[0,:,j+3]
        target=center(dest)
        rms=u['rms'][0,:,0]
        history=[]
        def pct(v):return float(center(v/rms)@target/(target@target))
        for k in range(len(H)):
            h=u['chosen'][k,0];att=H[k,:,:,3+j]
            history.append(dict(block=k,head=int(h),all_heads=pct(att.sum(1)),selected=pct(att[:,h]),mlp=pct(M[k,:,3+j])if k<len(M) else 0.))
        v=u['emb'][:,j+3]
        total=pct(v)+sum(h['all_heads']+h['mlp']for h in history)
        assert abs(total-1)<.001
        rec=dict(history=history,embedding=pct(v))
        if sel:
            p=f['C'][sel,32+j]+f['D14'][sel,32+j]
            x=dest[sel];dd=abs(x)
            mask=np.argsort(dd)
            def acc(keep):return float(np.mean(x[keep]*p[keep]>0))
            rec['near']=acc(mask[:len(mask)//4]);rec['far']=acc(mask[-(len(mask)//4):])
            rec['positive']=acc(x>0);rec['negative']=acc(x<0)
            ori=g[0,sel,j+3];cut=g[1,sel,j+3]
            both=g[5,sel,j+3];flip=ori*cut<0;save=flip&(ori*both>0)
            rec['reversal']=[]
            for i in np.array(sel)[save]:
                changes=(T[:,:,1,i,3+j]-T[:,:,0,i,3+j])/u['rms'][1,i,0]
                scale=dest[i]*(u['rms'][0,i,0]/u['rms'][1,i,0]-1)
                assert abs(changes.sum()+scale+dest[i]-g[1,i,3+j])<.001
                rec['reversal'].append(dict(i=int(i),name=doc['rows'][i]['name'],U=g[:,i,3+j].tolist(),NRatt=float(changes[:,0].sum()),NRmlp=float(changes[:,1].sum()),rms=float(scale),selected_heads=u['chosen'][-6:-2,0].tolist()))
        result[str(doc['units'][j])]=rec
    write(R/f'{tag}_trace.json',result)
    print(tag,'selected heads',u['chosen'][-6:-2,0])
    for key,x in result.items():
        print(key,'MLP',np.round([v['mlp'] for v in x['history'][-6:-2]],3),'heads',np.round([v['selected'] for v in x['history'][-6:-2]],3),'acc',np.round([x.get(v,-1) for v in ['positive','negative','near','far']],3))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:trace(tag)
