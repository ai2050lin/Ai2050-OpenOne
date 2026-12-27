"""Secondary context analysis. Magnitudes compare the same interventions with and without name V."""
from p4691_score import *
def study(tag):
    tr=B/(tag[0]+'t')
    te=B/tag[0]
    aux=B/(tag[0]+'m')
    for d in [tr,te,aux]:
        for f,h in read(d/'done.json').items(): assert sha(d/f)==h
    natural=np.load(te/'arms.npz')
    extra=np.load(aux/'cross.npz')
    observed=read(B/f'{tag}_cross.json')
    out={}
    def shift(code):
        def arm(mode):
            raw=[(natural if mode=='open'else extra)[(''if mode=='open'else mode)+f'14_{r}_{code}']for r in range(3)]
            return center(extra[mode])-center(np.stack(raw))
        a,b=arm('open'),arm('off')
        def summarize(x):
            v=x.mean(0).reshape(96,2).mean(1)
            return dict(objects=ci(v),classes=ci(v,test_labels))
        norms=lambda x:(x*x).mean(-1)
        assert abs(norms(b).mean()-observed['off'][code]['risk']['value'][0])<1e-7
        return dict(delta=summarize(norms(b)-norms(a)),direction=summarize((unit(a)*unit(b)).sum(-1)),
            difference=summarize(norms(b-a)))
    for code in ['noC','noD','neither','ownC','ownD']:
        out[code]=shift(code)
        print(tag,code,*[np.round(out[code][k]['objects'],4) for k in ['delta','direction']])
    # Fixed alternate question test object and its same-length counterfactual donor.
    a,b=[np.load(d/'f14.npy')[:,2:].reshape(n,2,-1)for n,d in [(72,tr),(96,te)]]
    scores=[]
    for bank in a.reshape(3,24,2,-1):
        mu=bank.mean(0,dtype=float)
        scores.append(unit(b[:,1]-mu[1])@unit(unit(bank[:,0]-mu[0]).reshape(8,3,-1).mean(1)).T)
    assert abs(hit(np.mean(scores,0)).mean()-read(B/f'{tag}_geometry.json')['suffix14']['probe']['vote'][0])<1e-8
    out['cherry']=dict(alternateClassScores=np.stack(scores)[:,12].tolist(),
        cherry=extra['off'][24].tolist(),open=extra['open'][24].tolist(),donor=read(B/f'{tag}_test.json')[73],
        joint=[extra[f'off14_{r}_neither'][24].tolist()for r in range(3)])
    print(tag,'cherry',np.argmax(np.stack(scores)[:,12],1),np.round(extra['off'][24],3),np.argmax(out['cherry']['joint'],axis=1))
    write(B/f'{tag}_interaction.json',out)
if __name__=='__main__':
    for tag in models:study(tag)
