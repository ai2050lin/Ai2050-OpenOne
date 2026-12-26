from p4641_score import *
def main():
    check_write(Z,1<<25)
    rows,ix,d=truth();u=valid41('opposite1')
    sig=read(Z/'sign.json')
    assert sig['time']<read(u/'plan.json')['start'] and sig['sha']==sha(Z/'sign.npz')and sig['code']==sha(Z.parent.parent/'p4641_conjugate.py')
    y=np.load(u/'y.npy').astype(float)
    y-=y.mean(-1,keepdims=True)
    f=np.array([o['group']for o in rows[1::2]])
    t=np.array([o['form']for o in rows[1::2]])
    D=d[1::2];b=D[:,0]
    pred=np.load(Z/'sign.npz');pp=np.asarray(read(Z/'external.json')['pairs'])
    actual=(y[1]-y[2])/2
    y0,y1=y[0].argmax(1),y[1:].argmax(2)
    evt=y0!=y1
    def cosine(a,b):return (flat(a)*flat(b)).sum(1)
    def loss0(a):return loss(a-actual)
    m0=pred['local'];g=cosine(m0[::2],m0[1::2])
    cosC=cosine(m0,pred['sameC'])
    out=dict(crossSign=int(sum(g<0)),crossCos=ci34(f[::2],g),sameSign=int(sum(cosC<0)),sameCos=ci34(f,cosC))
    for key,v in pred.items():
        temp=(b+np.array([1,-1])[:,None,None]*v).argmax(2)
        er=loss0(v)
        info=dict(rms=cluster(f,er).mean().item()**.5,hit=((temp==y1)&evt).sum(1).tolist(),fp=((temp!=y0)&~evt).sum(1).tolist(),byForm=[float(cluster(f[t==j],er[t==j]).mean()**.5)for j in [0,1]])
        info['gainOverFormMean']=interval(cluster(f,loss0(pred['formMean'])-er),cluster(f,loss0(pred['formMean'])))
        out[key]=info
    out['reverseGainWrong']=ci34(f[pp[:,0]],(loss0(pred['wrongReverse'])-loss0(pred['reverse']))[pp].mean(1))
    # Per-question breakdown of an old, pre-named case. Yellow vs white, no exclusion of competitors.
    case=[]
    for j,id0 in enumerate(ix[1::2]):
        if rows[2*j+1]['id']!='VACO8':continue
        a=np.concatenate([b[j:j+1],b[j]+D[j,1:],y[1:,j],b[j]+np.stack([m0[j],-m0[j]])])
        case.append(dict(name=rows[2*j+1]['name'],order=['start','whole','last','rest','opposite','reverse','forecast+','forecast-'],gap=(a[:,10]-a[:,9]).tolist(),top=a.argmax(1).tolist()))
    out['example']=case
    write(Z/'signscore.json',out)
    print(out['crossSign'],out['crossCos'],out['sameCos'])
if __name__=='__main__':main()
