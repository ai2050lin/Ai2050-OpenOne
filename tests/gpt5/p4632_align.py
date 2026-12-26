from p4632_facts import *
def align(y,alpha=.05):
    # pairs x name forms x two sides x flattened features
    if len(y)==0:return {'n':0}
    u=y.reshape(len(y),2,2,-1).astype(float)
    u=u/np.linalg.norm(u,axis=-1,keepdims=True).clip(1e-10)
    m=(u[:,0]*u[:,1]).sum(-1).mean(1)
    n=(u[:,0]*u[:,1,::-1]).sum(-1).mean(1)
    return dict(n=len(y),matched=float(m.mean()),wrong=float(n.mean()),gap=ci(m-n,alpha),wins=int((m>n).sum()),diff=(m-n).tolist())
def old():
    d=read(B/'design.json');r=read(B/'test1/audit.json')['ix']
    y=np.load(B/'test1/y.npy').transpose(1,0,2).astype(float)
    out={}
    for panel in ['dual','protect']:
        ix=[i for i,j in enumerate(r) if d['pairs'][d['rows'][j]['pair']]['panel']==panel and d['rows'][j]['k']==0]
        z=y[ix,:,:11].reshape(-1,2,2,2,8,11)
        leng=np.array([len(d['rows'][r[i]]['ids'])-17 for i in ix]).reshape(-1,2,2,2,1)
        assert np.all(leng[:,:,:,0]==leng[:,:,:,1])
        natural=z[:,:,:,:,:1,:]
        delta=z[:,:,:,:,1:]-natural
        add=lambda t:t-t.mean(-1,keepdims=True)
        result={}
        for label,h in [('centered',add(delta)),('raw',delta),('natural',add(natural)),('length',leng)]:
            for a in [0,1]:
                cross=np.stack([h[:,0,a],h[:,1,1-a]],1)
                result[label+str(a)]=align(cross,.05/3)
        dif=(np.array(result['centered0']['diff'])+result['centered1']['diff'])/2
        result['mean']=ci(dif,.05/3)
        print(panel,result['mean'],result['centered0']['gap'],result['centered1']['gap'])
        out[panel]=result
    write(D/'alignment.json',out)
def fresh():
    data=read(D/'pool.json')
    y=collect('confirm1',data);oldy=collect('screen1',data)
    out={}
    for tag in ['010','011']:
        grp=read(D/'freeze.json')['sets'][tag]['groups']
        for qual in [0,1]:
            ab=[x['qualified'][0]for x in grp.values() if x['qualified']] if qual else [x['control']for x in grp.values()]
            if not ab:continue
            # compare new-question contrasts, and align discovery name to other form on new frames
            z=np.array([[y[j]for j in pair]for pair in ab]).transpose(0,3,1,2,4)
            t0=np.array([[oldy[j]for j in pair]for pair in ab]).transpose(0,3,1,2,4)
            z=z-z.mean(-1,keepdims=True);t0=t0-t0.mean(-1,keepdims=True)
            u=dict(new=align(z),change=align(z[:,:,:,1]-z[:,:,:,0]))
            for k in range(2):
                u['cross'+str(k)]=align(np.stack([t0[:,k],z[:,1-k]],1))
            out[tag+str(qual)]=u
            print(tag,qual,len(ab),*(a['gap']for a in u.values()))
    write(D/'functional.json',out)
if __name__=='__main__':
    check_write(D,1<<30)
    if len(sys.argv)==1:old()
    else:fresh()
