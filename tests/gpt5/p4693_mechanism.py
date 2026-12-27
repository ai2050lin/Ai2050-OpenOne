"""Within-quartet structure and path-matched causal diagnostics."""
from p4693_score import *
def structure(v):
    # Exclude the diagonal from every fit. Average both orders of adding factors.
    receiver,donor=np.where(~np.eye(4,dtype=bool))
    r=np.eye(4)[receiver]
    d=np.eye(4)[donor]
    x=v.reshape(-1,2,12,11)
    x=x-x.mean(2,keepdims=True)
    def fitted(design):
        return (design@np.linalg.pinv(design))@x
    def power(a):
        return (a*a).sum((2,3))
    def compare(a):
        return ci((unit(a[:,0].reshape(len(x),-1))*unit(a[:,1].reshape(len(x),-1))).sum(1))
    rd=fitted(np.hstack([r,d]))
    pr,pd,both=power(fitted(r)),power(fitted(d)),power(rd)
    donor_part=.5*(pd+both-pr)
    receiver_part=.5*(pr+both-pd)
    interaction=power(x-rd)
    parts=np.stack([donor_part,receiver_part,interaction],2)
    assert np.allclose(parts.sum(2),power(x))
    norm=parts/power(x)[:,:,None]
    return dict(equalQuartet=[ci(w.mean(1))for w in norm.transpose(2,0,1)],
                pooled=(parts.sum((0,1))/power(x).sum()).tolist(),
                repeat=compare(x),repeatResidual=compare(x-rd),
                repeatDonor=compare(fitted(d)),repeatReceiver=compare(fitted(r)))
def analyze(tag):
    path,doc,z,p=load_data(tag)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    raw=center(z['dynamic'])
    info=dict(full=structure(raw),epsilon=structure(raw-y[j]))
    print(tag,'structure')
    for key in info:print(key,np.round(info[key]['equalQuartet'],4),np.round(info[key]['repeatResidual'],4))
    frame=z['focus']
    a,b=i[frame],j[frame]
    assert np.all(a%8<4)
    g=a//8
    distinct=win(y[a])!=win(y[b])
    output=dict(dynamic=raw[frame])
    for key in ['fixed','input','equal','other','near']:output[key]=center(z[key])
    for key,val in output.items():
        diff=error(val,y[b])
        follow=win(val)==win(y[b])
        summary=dict(behavior=competition(win(y[a]),win(y[b]),win(val)),mae=ci(diff,g),
                     gapToEqual=ci(diff-error(output['equal'],y[b]),g),
                     followToEqual=ci(((win(output['equal'])==win(y[b])).astype(float)-follow)[distinct],g[distinct]),
                     gapToDynamic=ci(diff-error(output['dynamic'],y[b]),g),
                     drift=ci(error(val,output['dynamic']),g),
                     switches=int((win(val)!=win(output['dynamic'])).sum()))
        info[key]=summary
        print(key,np.round(summary['mae'],3),summary['behavior']['follow'],summary['behavior']['unequal'],np.round(summary['gapToEqual'],4),summary['switches'])
    traces=np.load(path/'writes.npy').astype(float)
    assert np.allclose(traces[:,:,1]/traces[:,:,0],traces[:,:,2],rtol=1e-5)
    # Swap the same two names in reverse. Their raw V difference is identical up to sign.
    index={(r,s):k for k,(r,s)in enumerate(zip(a,b))}
    inverse=[index[s,r] for r,s in zip(a,b)]
    assert np.allclose(traces[:,:,0],traces[:,inverse,0],rtol=1e-5)
    assert np.allclose(traces[:,:,3],traces[:,inverse,1],rtol=1e-5,atol=1e-5)
    ratio=traces[:,:,1]/traces[:,:,3]
    stretch=np.maximum(ratio,1/ratio)
    info['trace']=dict(medianRatio=np.median(stretch,axis=1).tolist(),medianCos=np.median(traces[:,:,6],axis=1).tolist(),
        nearCos=np.median(traces[:,:,7],axis=1).tolist(),ratio=np.quantile(stretch,[.5,.9,.99]).tolist(),
        cosine=np.quantile(traces[:,:,6],[.1,.5,.9]).tolist())
    print('ratio',info['trace']['ratio'],'cos',info['trace']['cosine'])
    # Pre-selected group: moss, ocean, snow, soil.
    focus=next(k for k,r in enumerate(doc['rows'])if r['word']=='moss')
    subset=np.flatnonzero((a>=focus)&(a<focus+4))
    info['example']=dict(rows=doc['rows'][focus:focus+4],natural=y[focus:focus+4].tolist(),
       prediction=p['natural'][focus:focus+4].tolist(),values={k:v[subset].tolist() for k,v in output.items()},
       epsilon=p['epsilon'][frame[subset]].tolist(),joint=p['joint'][frame[subset]].tolist())
    write(B/f'{tag}_effects.json',info)
if __name__=='__main__':analyze(sys.argv[1])
