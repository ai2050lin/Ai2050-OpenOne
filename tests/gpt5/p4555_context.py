"""Does changing a prefix at fixed name modulate the contrast through the selected read window?"""
from p4555_base import *
def run(d,store):
    rec=panel();i,n,_=rec['idx'];old=rec['recs'][i:i+n]
    new=read(D/'balanced/local/input.json')['items'];metrics=[]
    def contrast(items,task,method,y,k):
        # y[pair,context,owner,arm,score]. Only one cue form in both contexts.
        ab=center(y[:,:,0]-y[:,:,1])
        shift=ab[:,1]-ab[:,0];I=shift[:,0]
        main=ab[:,:,0].mean(1)
        remaining=shift[:,k]
        meanShift=center((y[:,1,:,0]-y[:,0,:,0]).mean(1))
        same=np.array([v['same']for v in items])
        for group0,m in [('all',np.ones_like(same)),('same',same),('diff',~same)]:
            vs=[x for j,x in enumerate(items)if m[j]];agg=group49(vs)
            row=dict(context=task,method=method,group=group0,**meta49(vs))
            den=sq(I[m]);move=I[m]-remaining[m]
            metrics.append(add(row,agg,dict(sim=dot(unit(ab[m,0,0]),unit(ab[m,1,0]))),dict(
                contextEnergy=(den,sq(main[m])),differential=(den,den+4*sq(meanShift[m])),
                lostProjection=(dot(I[m],move),den),remaining=(sq(remaining[m]),den),
                distortion=(sq(move),den),independent=(sq(ab[m,:,0]-ab[m,:,k]).mean(1),sq(ab[m,:,0]).mean(1)))))
    for key,labels in [('windows',[(1,'B0-11'),(4,'B12-19'),(9,'B20-27'),(12,'B28-35')]),('components',[(1,'B12-35')])]:
        v=field(key)['score'][:n,:,:,:,:, :,:11].astype(float)
        for k,label in labels:
            contrast(old,'listCommon',label,v[:,:,:,0].mean(2),k)
            for r in range(2):contrast(old,'orderCommon'+str(r),label,v[:,r,:,0],k)
    y=field('dose')['score'][2*n:,:,:,:,:,:11].astype(float)
    for j,name in enumerate(['soloCommon','soloScientific']):contrast(new,name,'B12-35',y[:,:,j],1)
    check41(d,'interactions.csv',metrics,store)
if __name__=='__main__':
    spec=dict(SPEC,additional="Exploratory. Keep cue literally fixed. Vary list names (average orders), order at each list, or solo prefix. x=owner A-B, I=x(1)-x(0). For M intervention evaluate R=<I,I-Icut>/||I||^2 and remaining ||Icut||^2/||I||^2, relative context energy and differential fraction of all context shifts. Equal genus ratios. Signs unbounded. Measures intervention-dependent context sensitivity only. Prefix wording and lengths can covary. Order-only comparison fixes read position. No threshold selection or additive mediation claim.")
    calc(protocol('context',spec,['context'],['components','windows','dose','balanced']),run)
