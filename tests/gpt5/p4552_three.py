"""Three distinct source-record names per species, independent no-list measurements and blinded donor matching."""
from p4552_base import *
from p4550_identity import evaluate
import itertools,re
def records():
    _,docs,pool=meta()
    ids=np.arange(164);u=pool['U']
    ind=np.stack((u[:164,0],2*ids[:,None]+[0,1],u[:164,1]),1)
    codes=[docs[k]['code']for k in ind[:,0,0]]
    require(all(docs[k]['code']==c for row,c in zip(ind,codes)for k in row.ravel()),'ids')
    tokens=[[docs[k]['ids'][docs[k]['start']:docs[k]['pos'][0]+1] for k in row[:,0]]for row in ind]
    names=[[docs[k]['name'] for k in row[:,0]]for row in ind]
    require(all(len(set(row))==3 for row in names) and not pool['cue'][:164].any(),'three forms')
    require(not any(re.search(r'\b(blue|red|white|black|yellow|brown|green|purple|pink|gray|orange|grey|violet|scarlet|golden)\b',v[1],re.I)for v in names),'visible color')
    pairs=[]
    for a,b in pool['pair']:
        if max(a,b)>=164:continue
        sets=[set(tokens[a][i]+tokens[b][i])for i in range(3)]
        eq=[len(tokens[a][i])==len(tokens[b][i])for i in range(3)]
        pairs.append(dict(subj=[int(a),int(b)],code=[codes[a],codes[b]],names=[names[a],names[b]],gold=pool['gold'][[a,b]].tolist(),
            family=str(pool['family'][a]),genus=str(pool['gen'][a]),dev=bool(pool['dev'][a]),equal=eq,
            distinct=not bool((sets[0]|sets[1])&sets[2]),allClear=not any(u&v for u,v in itertools.combinations(sets,2))))
    return docs,pool,ind,pairs
def run(d,store):
    start=time.monotonic()
    docs,pool,ind,pairs=records()
    g=pool['gen'][:164];f=pool['family'][:164];gold=pool['gold'][:164]
    group0=g[:,None]==g
    same=group0&(gold[:,None]==gold)
    sel=[v for v in pairs if v['distinct']and all(v['equal'][:2])]
    require(len(pairs)==262 and len(sel)==24,'material')
    print('counts',len(pairs),sum(v['distinct']for v in pairs),sum(v['allClear']for v in pairs),meta49(sel),sum(v['dev']for v in sel))
    cut=np.cumsum([0]+[v['pos'][0]-v['start']+1 for v in docs])
    packed={'ids':ind};rows=[];check=[];detail=[]
    for l in (0,12,20):
        f0=ROOT31/f'span{l}.npy'
        require(sha(f0)==read(ROOT31/'index.json')['files'][f0.name],'span')
        x=np.memmap(f0,mode='r',offset=128,dtype='<u2',shape=(cut[-1],5120))
        h=np.empty((164,3,2,2,5120),float)
        for i,j,k in np.ndindex(ind.shape):
            s=ind[i,j,k];v=unpack(x[cut[s]:cut[s+1]])
            h[i,j,k,0]=v.mean(0);h[i,j,k,1]=v[-1]
        for q,part in enumerate(['mean','end']):
            z=unit(h[:,:,:,q]);out=defaultdict(list)
            for a,b in [(0,1),(0,2),(1,2)]:
                sim=np.stack([z[:,a,i]@z[:,b,j].T for i,j in itertools.product(range(2),repeat=2)],-1)
                for key,m in [('all',group0),('same',same)]:
                    out[key].append(np.stack([evaluate(t,m)for t in (sim,sim.transpose(1,0,2))],1))
            for key,m in [('all',group0),('same',same)]:
                v=np.stack(out[key],1);code=key+part+str(l);packed[code]=v
                # All ordered name pairs and every combination of two prompt frames.
                passed=v[:,:,:,1].all(2);stable=passed.all(1)
                for name,inc in [('2+',m.sum(1)>=2),('4+',m.sum(1)>=4),('eval',(m.sum(1)>=2)&~pool['dev'][:164])]:
                    agg=group(f[inc],g[inc])
                    baseline=packed[key+part+'0'][:,:,:,1].all((1,2))
                    vals=dict(strict=stable,vs0=stable*1.-baseline,rank1=v[:,:,:,0].mean((1,2)),chance=1/m.sum(1),scientific=passed[:,0],common=passed[:,1],historicCommon=passed[:,2])
                    entry=dict(group=key,scope=name,part=part,layer=l,n=int(inc.sum()),families=len(set(f[inc])),genera=len(set(g[inc])),exact=int(stable[inc].sum()))
                    rows.append(summary49(entry,agg,{k:a[inc]for k,a in vals.items()}))
                if key=='all'and part=='mean':
                    for i in np.flatnonzero(m.sum(1)>=2):
                        detail.append(dict(subject=i,code=docs[ind[i,0,0]]['code'],layer=l,n=int(m[i].sum()),names=[docs[k]['name']for k in ind[i,:,0]],flags=passed[i].tolist(),passed=bool(stable[i])))
        print(now(),l,'elapsed',round(time.monotonic()-start,1))
    for key,mask in [('all',group0),('same',same)]:
        ok=mask.sum(1)>=2
        sets0={l:packed[key+'mean'+str(l)][:,:,:,1].all((1,2))&ok for l in (0,12,20)}
        survivors=sets0[12]&sets0[20]
        check.append(dict(key=key,n=int(ok.sum()),both=np.flatnonzero(survivors).tolist(),alsoInput=np.flatnonzero(survivors&sets0[0]).tolist()))
    check41(d,'retrieval.csv',rows,store);check41(d,'species.csv',detail,store)
    pack(d,'items.npz',packed,store)
    rec=dict(selected=sel,all=pairs,stable=check)
    if store:save(d/'roster.json',rec)
    else:require(read(d/'roster.json')==rec,'roster')
if __name__=='__main__':
    spec=dict(SPEC,three='Separate exposed historical P4531 target panel 164 species with current scientific, historical name and common name; no protected families or fabricated aliases. Independent one-name cosine retrieval, all ordered name pairs x four question combinations, unique rank 1 joint, same color subgroup and 4+ species. Whole mean vs terminal hs0,12,20 raw. No test-fitted centering. Freeze supplemental recipient list using tokens and IDs only, no outcomes: common names disjoint from both scientific forms, pairwise equal-length within each scientific form. Small diagnostic only. Two historical labels may share morphology.')
    calc(protocol('three',spec,['three']),run)
