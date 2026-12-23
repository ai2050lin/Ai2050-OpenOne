"""Primary prior 4/4 success panel and separate 12/12 history; no post-test selection of treatments."""
from p4559_retest import *
from p4549_solo import group49,meta49,score49
from itertools import combinations
def loadpanel():
    bank=read(D/'roster/local/bank.json');r=bank['rows'];sub=bank['subjects']
    p=read(D/'retest/offline_plan.json');m=field('retest');x=m['score']
    z=center(x[:,:,:11].astype(float));y=classify(x[:,:,:11])
    full=np.full(x.shape[:2],-1)
    for j,t in enumerate(p['choices']):full[np.isin(x[...,11],t)&(x[...,13]>x[...,14])]=j
    return sub,r,z,y,full
def panels(s):
    for title,k,t in [('prior4','source',2),('prior12','third',3)]:
        a=[v for v in s if (v[k]!=-1 if k=='source' else v[k])]
        i=np.array([v['start']for v in a])[:,None,None]+np.arange(t*2).reshape(1,t,2)
        yield title,a,i,np.array([v['gold']for v in a])
def bygroup(entries,mask):
    ids=np.flatnonzero(mask)
    if len(ids):
        items=[entries[h]for h in ids];m=meta49(items)
        yield m,ids,group49(items)if m['families']>=5 else None
def report(d,store):
    s,r,z,y,full=loadpanel()
    lines=[];behavior=[];focus=[];cases=[];diff=[];ident=[]
    for title,a,idx,truth in panels(s):
        eq=np.array([v['equal']for v in r])[idx][:,:2,0].all(1)
        elig=np.array([v['eligible']for v in r])[idx][:,:2,0].all(1)
        gold=truth[:,None,None,None];ok=y[idx]==gold;raw=full[idx]==gold
        pairs=[(i,j)for i,j in combinations(range(len(a)),2)if a[i]['genus']==a[j]['genus']]
        u,v=np.array(pairs).T;same=truth[u]==truth[v]
        if title=='prior4':require((int(same.sum()),int((~same).sum()))==(1060,4),'counts')
        for i,j in zip(u[~same],v[~same]):
            diff.append(dict(panel=title,a=a[i]['code'],b=a[j]['code'],goldA=truth[i],goldB=truth[j],both=int(ok[[i,j],...,0].all()),
                free=int(raw[[i,j],...,0].all()),total=int(ok[[i,j],...,0].sum()),answers=y[idx[[i,j]],0].tolist()))
        for i,h in enumerate(a):
            cases.append(dict(panel=title,code=h['code'],gold=truth[i],names=h['names'][:idx.shape[1]],top=y[idx[i],0].tolist(),
                 native=full[idx[i],0].tolist(),passed=int(ok[i,...,0].all()),early=y[idx[i],1].tolist(),mlp=y[idx[i],3].tolist(),
                 attn=y[idx[i],2].tolist(),equated=y[idx[i],5].tolist(),context=y[idx[i],6].tolist()))
        for k,arm in enumerate(ARMS):
            if k>=8:continue
            for label,w in [('palette',ok),('first',raw)]:
                hit=w[...,k];perfect=hit.all((1,2));base=w[...,0];cut=w[...,1];pair=perfect[u]&perfect[v]
                behavior.append(dict(panel=title,arm=arm,score=label,n=len(a),prompts=hit.size,correct=int(hit.sum()),allNames=int(perfect.sum()),
                    lost=int((base&~hit).sum()),regain=int((base&~cut&hit).sum()),newLoss=int((base&cut&~hit).sum()),
                    same=int(same.sum()),sameOK=int((pair&same).sum()),diff=int((~same).sum()),diffOK=int((pair&~same).sum()),
                    nonwhiteAll=int((perfect&(truth!=9)).sum())))
            for j in range(idx.shape[1]):
                for h,frame in enumerate(['flowers','leaves']):
                    b=ok[:,j,h,k]
                    focus.append(dict(panel=title,arm=arm,form=j,frame=frame,correct=int(b.sum()),changed=int((y[idx[:,j,h],k]!=y[idx[:,j,1-h],k]).sum()),n=len(b)))
        if title!='prior4':continue
        u=u[same];v=v[same]
        def sp(i,f):return set(r[int(idx[i,f,0])]['ids'][18:-7])
        def plain(i,j):
            return all(not (sp(h,0)&sp(k,1)or tri(a[h]['names'][0])&tri(a[k]['names'][1]))for h in (i,j)for k in (i,j))
        clear=np.array([plain(i,j)for i,j in zip(u,v)])
        pairmask=dict(all=elig[u]&elig[v],equal=eq[u]&eq[v],plain=clear)
        # "all" = all same-color pairs. Owner metrics restrict alias/sham to eligible owners.
        require(pairmask['all'].all(),'pair control')
        for kind,owners,zz,masks in [('owner',a,z[idx],dict(all=np.ones(len(a),bool),eligible=elig,equal=eq)),
                ('contrast',[a[i]for i in u],z[idx[u]]-z[idx[v]],pairmask)]:
            for label,mask in masks.items():
                for meta,i,agg in bygroup(owners,mask):
                    for form,sl in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                        for mode,h in [('score',zz),('focus',zz[:,:,0:1]-zz[:,:,1:2])]:
                            x=h[i,sl];e=sq(x-x[:,:,:,0:1]).mean((1,2)).T
                            for k,arm in enumerate(ARMS):
                                if kind=='owner'and label=='all'and k>=8:continue
                                row=add(dict(**meta,kind=kind,sample=label,form=form,mode=mode,arm=arm),agg,dict(error=e[k]),
                                    dict(G=(e[1]-e[k],e[1]),clamp=(e[2]-e[3],e[1]),MvsA=(e[4]-e[5],e[1]),ctx=(e[6]-e[5],e[1]),
                                        shift=(e[7]-e[5],e[1]),alias=(e[10]-e[9],e[1]),name=(e[9]-e[8],e[1])))
                                if kind=='owner'and label=='all':
                                    for col in ('alias','name'):
                                        for end in ('','Lo','Hi'):row[col+end]=''
                                lines.append(row)
        for i in range(len(a)):
            h=idx[i].ravel();owners=[r[j]['sham'] for j in h]
            ident.append(dict(id=i,code=a[i]['code'],gold=a[i]['gold'],eligible=bool(elig[i]),equal=bool(eq[i]),
                wrongTaxSource=s[r[owners[0]]['owner']]['code'],wrongAliasSource=s[r[owners[2]]['owner']]['code']))
        pack(d,'pairs.npz',dict(idx=idx,u=u,v=v,plain=clear,eligible=elig,equal=eq,top=y,free=full),store)
    for k,b in [('behavior',behavior),('focus',focus),('recovery',lines),('cases',cases),('different',diff),('controls',ident)]:
        check41(d,k+'.csv',b,store)
if __name__=='__main__':
    spec=dict(SPEC,scope='retest. 334 prior positives, 63 prior-history overlapping. Alternative form may be historical rather than vernacular. Palette unique highest; first requires unique top vocabulary token. Separate F/E recovery and frame difference. Same-color within-genus contrasts. Equal = each owner has same-length sham in both directions, sham owner may vary. Missing sham arms excluded from confirmatory comparisons. Controls chosen before retest. Pointwise only.')
    calc(protocol('readout',spec,['readout','middle','retest'],['retest']),report)
