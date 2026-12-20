"""Compare only the same old 52 species pairs with both registers observed, holding pair membership fixed."""
from p4543_resume import *
SPEC=dict(scope='Added after verifying occupancy of the primary roster. Previously exposed, no threshold changes. Paired comparison of nomenclature within the identical 52 different-reference species pairs, no tuning, not a cross-name forecast or random assignment of names. Descriptive genus equal R with family resampling.')
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    lookup={k:i for i,k in enumerate(raw[:-4])}
    q=np.array([s for s in range(413)if 8*s in lookup and 8*s+4 in lookup])
    ids=np.array([lookup[i]for i in (8*q[:,None]+np.arange(8)).ravel()]).reshape(-1,2,2,2)
    species=m['subject'][ix[ids]]
    require(len(ids)==52 and (species==species[:,:1,:1]).all(),'same species')
    geo=m['genus'][ix[ids[:,0,0,0]]];f=m['family'][ix[ids[:,0,0,0]]];agg=group(f,geo)
    results=[];data=read(D/'final.json')
    for n,ops in [('heads',['static40','top8']),('frame',['frame256','frameState']),('replay',['oracle256','self','pred256'])]:
        require(verify(n)==data['success'][n],'receipt')
        keys=read(D/n/'offline_plan.json')['design']['arms']
        z=np.load(D/n/'local/intervene.npz')
        for mode in ['native','read']:
            scores=center(z[mode][...,:11].astype(float))
            for o in range(2):
                l=scores[ids[:,:,o]]
                e=sq(l[:,:,:,1]-l[:,:,:,0]).mean(2)
                for k in ops:
                    gain=e-sq(l[:,:,:,1]-l[:,:,:,keys.index(k)]).mean(2)
                    item=dict(arm=k,mode=mode,order=o,n=52,families=len(set(f)),genera=len(set(geo)))
                    a,b,c,v=agg([gain[:,0],e[:,0],gain[:,1],e[:,1]]).T
                    bounds(item,'alias',c/v);bounds(item,'scientific',a/b);bounds(item,'gap',c/v-a/b)
                    results.append(item)
    check41(d,'matched.csv',results,store)
    print([r for r in results if r['mode']=='native' and r['arm']=='static40'])
if __name__=='__main__':
    p=protocol('matched',SPEC,[],['heads','frame','replay'])
    p['code']['p4543/matched.py']=sha(HERE/'p4543/matched.py')
    p['audit']=sha(D/'final.json')
    calc(p,run)
