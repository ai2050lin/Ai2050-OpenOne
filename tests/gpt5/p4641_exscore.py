from p4641_score import *
def main():
    check_write(Z,1<<26);u=valid41('opposite1');rows,ix,d=truth()
    assert read(u/'audit.json')['ix']==ix[1::2].tolist()
    lock=read(Z/'external.json');pp=np.array(lock['pairs'])
    r=rows[1::2];f=np.array([a['group']for a in r])
    truth0=np.load(u/'y.npy').transpose(1,0,2).astype(float);truth0-=truth0.mean(-1,keepdims=True)
    y=truth0.argmax(2);flip=y[:,1:]!=y[:,:1]
    assert np.array_equal(y[:,0],d[1::2,0].argmax(1))
    top=np.argsort(-truth0[:,0],axis=1);rank=1+np.argmax(y[:,1:,None]==top[:,None],2)
    def cnt(x):return x.sum(0).tolist()
    good=(y[:,0]==np.array([a['gold']for a in r]))
    out=dict(n=len(y),flips=cnt(flip),third=cnt(rank>2),correctFlips=cnt(flip[good]),models={},compare={})
    models=dict(np.load(Z/'external.npz'))
    for key,v in models.items():
        labels=v.argmax(2);event=labels[:,1:]!=labels[:,:1]
        hit=(labels[:,1:]==y[:,1:])&(labels[:,:1]==y[:,:1])&flip
        fp=event&~flip
        rec=dict(both=cnt(hit),detect=cnt(event&flip),fp=cnt(fp),sensitivity=(hit.sum(0)/flip.sum(0)).tolist(),fpr=(fp.sum(0)/(~flip).sum(0)).tolist(),correctHits=cnt(hit[good]))
        rec['intervals']=[interval(cluster(f,a),cluster(f,b))for a,b in zip(hit.T,flip.T)]
        rec['pass']=bool(min(rec['sensitivity'])>=.9 and max(rec['fpr'])<=.05)
        if not key.startswith('top'):
            err=cluster(f,loss((v[:,1:]-v[:,:1])-(truth0[:,1:]-truth0[:,:1])))
            rec['effectRMS']=np.sqrt(err.mean(0)).tolist()
        out['models'][key]=rec
    for key in ['aliasD','sameC','aliasC','local','wrong','mean']:
        a=models[key];er=loss(a[:,1:]-truth0[:,1:])
        pred=a.argmax(2)
        out['compare'][key]=dict(rms=np.sqrt(er[pp].mean((0,1))).tolist(),correct=cnt((pred[:,1:]==y[:,1:])[pp.ravel()]))
    def err(k):return loss(models[k][:,1:]-truth0[:,1:])[pp].mean((1,2))
    out['aliasGain']=ci34(f[pp[:,0]],err('wrong')-err('aliasD'))
    # radius of a perturbation guaranteed to preserve the predicted winner
    ea=models['local'][:,1:]-truth0[:,1:]
    diameter=np.ptp(ea,axis=2)
    gap=np.diff(np.sort(models['local'][:,1:],axis=2)[:,:,-2:],axis=2).squeeze(2)
    certified=gap>diameter
    assert (y[:,1:]==models['local'][:,1:].argmax(2))[certified].all()
    out['verifiedPostHoc']=cnt(certified)
    write(Z/'exscore.json',out)
    print(out['flips'],out['models']['local'],out['models']['sameC'])
if __name__=='__main__':main()
