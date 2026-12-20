"""Match head-set causal responses with actual signed write contributions."""
from p4543_effects import measure,cohorts
from p4543_heads import *
from p4543_resume import protocol
ARMS=NAMES
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/sys.argv[1]/'local'
    z=np.load(root/'intervene.npz');nat=z['native'];a0=np.arange(len(ids));gold=m['gold'][ix]
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'roster')
    LL={k:center(z[k][...,:11].astype(float))for k in ['native','read']}
    measures={k:measure(v)for k,v in LL.items()}
    for l in HEAD:measures['V'+str(l)]=measure(unpack(z['V'+str(l)]))
    h=np.load(root/'hs12.npy',mmap_mode='r')
    measures['hs12']=np.concatenate([measure(unpack(x)) for x in np.array_split(h,75)])
    t=z['traces'].astype(float)
    for l in [1,4,8,11]:
        measures['diff'+str(l)]=t[l-1,:,0]
        measures['all'+str(l)]=t[l-1].sum(1)
    rows=[];checks=[];vs=[];pairs=[];examples=[]
    for record,ab,agg in cohorts(m,ix,raw):
        for mode,v in measures.items():
            err,eng,proj=v[ab].mean(1).transpose(2,1,0);e=err[0];base=dict(**record,mode=mode)
            for a,k in enumerate(ARMS):
                row=dict(**base,arm=k)
                ratios(row,agg,R=(e-err[a],e),vsP=(err[2]-err[a],err[2]),signed=(proj[a],e),energy=(eng[a],e))
                rows.append(row)
            for a,c in [(4,5),(4,6),(4,7),(4,8),(9,8),(10,11),(10,12),(10,13),(10,14),(10,15)]:
                row=dict(**base,first=ARMS[a],control=ARMS[c]);ratios(row,agg,gain=(err[c]-err[a],e))
                vs.append(row)
        for mode,L in LL.items():
            actions=win(L);choices=actions[ab];right=gold[ab];start=choices[:,:,0];target=choices[:,:,1]
            correct=start==right;sel=target!=start;both=correct.all(1)
            for a,k in enumerate(ARMS):
                new=choices[:,:,a];lost=correct&(start!=new)
                row=dict(**record,mode=mode,arm=k,right=int(correct.sum()),lost=int(lost.sum()),targetChanges=int(sel.sum()),
                    matched=int((sel&(new==target)).sum()),extra=int((~sel&(new!=start)).sum()),ties=int((new<0).sum()),
                    both=int(both.sum()),lostPairs=int((both&lost.any(1)).sum()),flips=int((start!=new).sum()))
                if record['pool']=='primary':
                    y=L[:,a]-L[:,0];inc=(y[a0,gold[a0^1]]-y[a0,gold])[ab]
                    ratios(row,agg,margin=(inc.mean(1),np.ones(len(ab))))
                    row['bothToward']=int((inc>0).all(1).sum())
                else:row.update(margin='',marginLo='',marginHi='',bothToward='')
                checks.append(row)
            if mode=='native':
                for b,(s,t0)in enumerate(ab):
                    pairs.append(dict(**record,idA=ids[s],idB=ids[t0],A=right[b,0],B=right[b,1],changed=int(diff[s].sum()),
                         **{k+str(x):choices[b,x,a] for a,k in enumerate(ARMS) for x in [0,1]}))
    for n in np.flatnonzero((ids==1010)&(ids[a0^1]==4458)):
        for s in [n,n^1,n^2,n^3]:
            for i,k in enumerate(ARMS):
                y=nat[s,i]
                examples.append(dict(qid=ids[s],name=m['name'][ix[s]],gold=gold[s],arm=k,choice=win(y[:11]),
                    margin=float(y[9]-y[4]),read=float(LL['read'][s,i,9]-LL['read'][s,i,4])))
    require(len(pairs)==1498 and len(examples)==len(ARMS)*4,'coverage')
    for name,z in [('effects',rows),('vs',vs),('answers',checks),('pairs',pairs),('example',examples)]:
        check41(d,name+'.csv',z,store)
    print({v['arm']:round(v['R'],3)for v in rows if v['reg']==1 and v['mode']=='native'and v['order']==0 and v['pool']=='primary'})
    scores=[];s=np.load(root/'units.npz')
    amt=s['amount'].astype(float);e=s['energy'].astype(float)
    require(np.allclose(amt.sum(1),e,atol=1e-5,rtol=1.e-4),'O')
    bank=s['groups'][0];require((bank==s['groups']).all(),'stable sets')
    require(np.array_equal(bank.sum(1),[8,32,8,8]),'width')
    src=s['row'];pos=s['pos'];flag=diff[src,pos]
    require(np.array_equal(np.stack([src,pos]),np.where(diff|same)),'input')
    alpha=np.load(D/'rank/local/fixed.npz')['alpha']
    def gather(x,valid):
        a=np.zeros((len(raw),*x.shape[1:]),float)
        np.add.at(a,src[valid],x[valid]);return a
    for area,valid in [('all',np.ones_like(flag)),('first',diff.argmax(1)[src]==pos),('changed',flag)]:
        val=gather(np.column_stack([amt,amt@bank.T,s['selfpart'].sum(1),e]),valid)
        for record,ab,agg in cohorts(m,ix,raw):
            t0=val[ab].mean(1)
            for i,tag in enumerate([*map(str,range(40)),'top8','rest32','rand8','norm8','map40']):
                row=dict(**record,area=area,head=tag,devAlpha=float(alpha[i])if i<40 else '',groups=','.join(np.array(['top8','rest32','rand8','norm8'])[bank[:,i].astype(bool)])if i<40 else '')
                ratios(row,agg,projection=(t0[:,i],t0[:,-1]))
                scores.append(row)
    check41(d,'heads.csv',scores,store)
if __name__=='__main__':
    calc(protocol('operator',SPEC,['effects','heads','intervene','replay','operator'],[sys.argv[1]]),run)
