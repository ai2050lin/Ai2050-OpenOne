"""Direct edge vs other routes for identical name-terminal initialization. Distinguish total donor, reference, and W targets."""
from p4545_base import *
from p4545_baseline import protocol45
from p4545_bypass import PLAN,ARMS2
from p4545_effects import blocks,fixtures
from p4545_cross import folds
def run(d,store):
    raw,base,m,match=fixtures()
    z=np.load(D/'bypass/local/final.npz');same=raw['same']
    require(np.array_equal(raw['ids'],z['ids']) and np.array_equal(raw['ix'],z['ix']),'axes')
    gold=m['gold'];peer=np.arange(5808)^1
    scores=[];transfer=[];examples=[];tests=[]
    for mode in ['native','read']:
        L=center(z[mode][:,:,:11].astype(float))
        require(np.allclose(L[:,:2],base[mode][:,:2],atol=1.e-4,rtol=0),'endpoints')
        F=L[:,0];Y=L-F[:,None]
        full=Y[:,5];natural=F[peer]-F
        for rec,ab,agg in blocks(m,same):
            correct=win(F)[ab]==gold[ab];both=correct.all(1)
            err0=sq(full)[ab].mean(1)
            E0=sq(natural)[ab].mean(1)
            fullE=sq(Y[:,15])[ab].mean(1)
            sameChoice=(win(L[peer,0])[ab]!=win(F)[ab])&(win(L[peer,0])[ab]>=0)
            for i,name in enumerate(ARMS2):
                y=Y[:,i];err=sq(full-y)[ab].mean(1)
                changed=win(L[:,i])[ab];lost=correct&(changed!=gold[ab])
                row=dict(**rec,mode=mode,arm=name,right=int(correct.sum()),lost=int(lost.sum()),both=int(both.sum()),pairLoss=int((both&lost.any(1)).sum()),
                    different=int(sameChoice.sum()),reproduced=int((sameChoice&(changed==win(L[peer,0])[ab])).sum()),flips=int((changed!=win(F)[ab]).sum()))
                ratios(row,agg,KV=(err0-err,err0),donor=(E0-sq(natural-y)[ab].mean(1),E0),
                    projection=(dot(y,natural)[ab].mean(1),E0),energy=(sq(y)[ab].mean(1),E0),
                    prefix=(fullE-sq(Y[:,15]-y)[ab].mean(1),fullE))
                if rec['pool']=='primary':
                    a=np.arange(len(y));inc=(y[a,gold[peer]]-y[a,gold])[ab]
                    ratios(row,agg,margin=(inc.mean(1),np.ones(len(ab))))
                    row.update(bothToward=int((inc>0).all(1).sum()),bothTurn=int((both&(changed==gold[ab][:,::-1]).all(1)).sum()))
                else:row.update(margin='',marginLo='',marginHi='',bothToward='',bothTurn='')
                scores.append(row)
            for i,j in [(5,1),(5,6),(3,4),(11,10),(13,12),(14,13),(15,14),(15,5)]:
                r=dict(**rec,mode=mode,arm=ARMS2[i],control=ARMS2[j])
                ratios(r,agg,donorGain=((sq(natural-Y[:,j])-sq(natural-Y[:,i]))[ab].mean(1),E0),KVG=((sq(full-Y[:,j])-sq(full-Y[:,i]))[ab].mean(1),err0))
                tests.append(r)
        panel=np.arange(len(F)).reshape(-1,2,2,2)
        for pool,p in [('primary',panel[:413]),('same',panel[413:])]:
            for reg in [0,1]:
                for order in [0,1]:
                    for tag,take in [('all',np.ones(len(p),bool)),('bothEnd',same[p[:,0,0,0]]&same[p[:,1,0,0]])]:
                        a,b=p[take,reg,order].T
                        agg,fit,nf,ng=folds(m,a)
                        for name,delta in zip(ARMS2[1:]+['natural'],[*[Y[:,j]for j in range(1,len(ARMS2))],natural]):
                            y=(delta[a]-delta[b])/2
                            x=(delta[a^4]-delta[b^4])/2
                            xx,yy,xy=sq(x),sq(y),dot(x,y)
                            slope=fit(xx,xy)
                            power,scale,proj,loss=agg([xx,yy,xy,sq(y-slope[:,None]*x)]).T
                            if not (power*scale>0).all():continue
                            r=dict(pool=pool,reg=reg,order=order,mode=mode,subset=tag,n=len(a),genera=ng,families=nf,arm=name)
                            bounds(r,'cos',proj/np.sqrt(power*scale));bounds(r,'R',1-loss/scale)
                            bounds(r,'raw',(2*proj-power)/scale)
                            transfer.append(r)
        for r in np.flatnonzero((m['qid']==1010)&(m['qid'][peer]==4458)):
            for n in [r,r^1,r^2,r^3,r^4,r^5,r^6,r^7]:
                for i,name in enumerate(ARMS2):
                    examples.append(dict(qid=m['qid'][n],mode=mode,arm=name,whiteGreen=L[n,i,9]-L[n,i,4],donorGap=F[n^1,9]-F[n^1,4]))
    for k,v in [('scores',scores),('transfer',transfer),('effects',tests),('example',examples)]:check41(d,k+'.csv',v,store)
    print(len(scores),len(transfer),len(tests))
if __name__=='__main__':
    calc(protocol45('tail',dict(SCOPE45,source=PLAN),['baseline','bypass','cross','effects','tail'],['baseline','bypass','contrast']),run)
