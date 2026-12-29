"""Exploratory after first model readout. Keep the confirmatory test separate."""
from p4707_score import *
def assess(tag):
    doc=read(R/f'{tag}.json')
    groups=read(R/'groups.json')
    names=[n for g in groups for n in g['names']]
    assert len(set(names))==96
    assert not any(' '+n+'.' in row['text']for n in names for k in ['train','tr3','dyn']for row in doc[k])
    root=R/tag[0]
    data=np.load(root/'endpoints.npz')
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    unique=np.array([len(set(g))==3 for g in cal])
    used=cal.min(1)!=cal.max(1)
    out={}
    for mode in ['exact','near','null','letters']:
        pairs=[(256+i,r)for i,r in enumerate(doc['three'])if r['mode']==mode]
        f=len(pairs)//96
        ids=np.array([i for i,r in pairs]).reshape(32,f,3)
        cues=np.array([r['cue']for i,r in pairs]).reshape(32,f,3)
        targets=np.array([cal[r['g'],r['order'][r['slot']]]for i,r in pairs]).reshape(32,f,3)
        assert (np.sort(cues)==np.arange(3)).all()
        def adjust(x):
            # Remove cue-specific 11-colour response estimated on other objects.
            ordered=np.take_along_axis(x,np.argsort(cues,2)[...,None],axis=2)
            loo=(ordered.sum(0)-ordered)/31
            return x-np.take_along_axis(loo,cues[...,None],axis=2)
        def margin(x):
            col=np.take_along_axis(x,targets[...,None,:],axis=-1)
            return ((np.trace(col,axis1=2,axis2=3)-col.sum((2,3))/3)/2).mean(1)
        info=out[mode]=dict(nDistinct=int(unique.sum())*f)
        def success(k):
            pred=data[k][ids].argmax(-1)
            return int((pred[unique]==targets[unique]).all(-1).sum())
        info['complete']={k:success(k)for k in data.files}
        winners=data['base'][ids].argmax(-1)
        info['constant']=int((winners[unique].min(-1)==winners[unique].max(-1)).sum())
        for l in ['8','14']:
            x=info[l]={}
            for k,u,v in [('net','noise','drop'),('reverse','twice','flip'),('rescue','rescue','wrong')]:
                e=(data[l+u][ids].astype(float)-data[l+v][ids].astype(float))
                old=margin(e)
                after=margin(adjust(e))
                x[k]=dict(raw=float(old[used].mean()),adjusted=float(after[used].mean()),
                          distinct=float(old[unique].mean())if unique.any()else None)
                assert abs(x[k]['raw']-read(R/f'{tag}_stats.json')[l]['True'][mode]['margin']['specific' if k=='rescue' else k][0])<.00001
        print(tag,mode,info['nDistinct'],info['complete']['base'],info['constant'],np.round(list(info['14']['net'].values()),4))
    write(R/f'{tag}_specific.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:assess(tag)
