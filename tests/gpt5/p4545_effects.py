"""Measure paths, attachment to references and risks on the original and extended cohorts."""
from p4545_base import *
from p4545_route import NAMES,SPEC
from p4545_baseline import protocol45
def fixtures():
    X,ix,u,j,ids,start,end,tok,before,same=roster45()
    z=np.load(D/'route/local/path.npz')
    root=D/'match/local';match=dict(np.load(root/'match.npz'))
    require(np.array_equal(ix,z['ix']) and np.array_equal(same,z['same'])and np.array_equal(ids,z['ids']),'axes')
    m={n:v[ix] for n,v in X['meta'].items()}
    L={key:center(z[key][...,:11].astype(float))for key in ['native','read']}
    return z,L,m,match
def blocks(m,same):
    panel=np.arange(5808).reshape(726,2,2,2)
    for pool,ids in [('primary',panel[:413]),('same',panel[413:])]:
        for reg in [1,0]:
            for order in [0,1]:
                both=ids[:,reg,order]
                for tag,keep in [('aligned',same[both[:,0]]),('all',np.ones(len(ids),bool)),('distinct',~same[both[:,0]])]:
                    ab=both[keep];a,b=ab.T
                    require(np.array_equal(a^1,b),'orientation')
                    f=m['family'][a];g=m['genus'][a]
                    yield dict(pool=pool,reg=reg,order=order,subset=tag,n=len(ab),families=len(set(f)),genera=len(set(g))),ab,group(f,g)
def run(d,store):
    z,L,m,match=fixtures();gold=m['gold'];peer=np.arange(len(gold))^1
    obs={k:measure(y)for k,y in L.items()}
    for k in ['V28','V30']:obs[k]=measure(unpack(z[k]))
    T=z['trace'].astype(float)
    for l in range(8):
        for i,k in enumerate(['attn','mlp','hs']):
            obs[k+str(l+(5 if i==2 else 4))]=T[l,:,i]
    measures=[];comp=[];answers=[];examples=[]
    tests=[(8,9),(8,10),(8,11),(13,12),(15,14),(2,3),(19,20),(19,21),(19,22),(23,19),(1,16),(7,9)]
    for rec,ab,agg in blocks(m,z['same']):
        full=rec['subset']=='aligned' and rec['reg']==1 and rec['pool']=='primary'
        for mode,values in obs.items():
            if not full and mode not in ['native','read','hs12','V28','V30']:continue
            err,eng,pr=values[ab].mean(1).transpose(2,1,0)
            if not (agg([err[0]])>0).all():continue
            # All arms on identical family draws.
            M=agg(list(err)+list(eng)+list(pr))
            E,A,B=np.split(M,3,axis=1);E=E.T;A=A.T;B=B.T
            for i,k in enumerate(NAMES):
                if k=='wrongV':continue
                row=dict(**rec,mode=mode,arm=k)
                bounds(row,'R',1-E[i]/E[0])
                bounds(row,'power',A[i]/E[0]);bounds(row,'projection',B[i]/E[0])
                if (E[18]>0).all():bounds(row,'relay',1-E[i]/E[18])
                else:row.update(relay='',relayLo='',relayHi='')
                measures.append(row)
            for a,b in tests:
                row=dict(**rec,mode=mode,arm=NAMES[a],control=NAMES[b])
                bounds(row,'gain',(E[b]-E[a])/E[0])
                if (E[18]>0).all():bounds(row,'relayGain',(E[b]-E[a])/E[18])
                else:row.update(relayGain='',relayGainLo='',relayGainHi='')
                comp.append(row)
        for mode,y in L.items():
            labels=win(y)[ab];truth=gold[ab];correct=labels[:,:,0]==truth;both=correct.all(1)
            change=labels[:,:,1]!=labels[:,:,0]
            for i,k in enumerate(NAMES):
                if k=='wrongV':continue
                new=labels[:,:,i];lost=correct&(new!=truth);flips=labels[:,:,0]!=new
                row=dict(**rec,mode=mode,arm=k,right=int(correct.sum()),lost=int(lost.sum()),both=int(both.sum()),
                    lostPairs=int((both&lost.any(1)).sum()),ties=int((new<0).sum()),flips=int(flips.sum()),Wflips=int(change.sum()),
                    reproduced=int(((new==labels[:,:,1])&change).sum()),extra=int((flips&~change).sum()))
                if rec['pool']=='primary':
                    g=y[:,i]-y[:,0];a=np.arange(len(g))
                    inc=(g[a,gold[peer]]-g[a,gold])[ab]
                    ratios(row,agg,margin=(inc.mean(1),np.ones(len(ab))))
                    row.update(bothToward=int((inc>0).all(1).sum()),bothTurn=int((both&(new==truth[:,::-1]).all(1)).sum()))
                else:row.update(margin='',marginLo='',marginHi='',bothToward='',bothTurn='')
                answers.append(row)
    for j in np.flatnonzero((m['qid']==1010)&(m['qid'][peer]==4458)):
        for r in [j,j^1,j^2,j^3,j^4,j^5,j^6,j^7]:
            for i,k in enumerate(NAMES):
                examples.append(dict(row=r,qid=m['qid'][r],name=m['name'][r],peer=m['name'][r^1],arm=k,
                    gap=L['native'][r,i,9]-L['native'][r,i,4],readGap=L['read'][r,i,9]-L['read'][r,i,4],valid=int(i!=17 or match['strict'][r])))
    require(len(examples)==192,'sedge')
    for k,v in [('effects',measures),('gain',comp),('answers',answers),('example',examples)]:check41(d,k+'.csv',v,store)
    print('checked',len(measures),len(comp),len(answers))
if __name__=='__main__':
    calc(protocol45('effects',dict(SCOPE45,inputs=SPEC),['baseline','effects'],['baseline']),run)
