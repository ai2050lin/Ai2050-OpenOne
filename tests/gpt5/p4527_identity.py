"""Single-query global retrieval and conditional assignment, split by lexical conflict."""
import p4524_base
from p4527_mechanism import *
def rank27(R):
    n=len(R);d=R.diagonal().copy()
    rows=1+(R>=d[:,None]-1e-7).sum(1)-1
    cols=1+(R>=d[None,:]-1e-7).sum(0)-1
    return np.stack([rows,cols],1)
def compare27(m,coef):
    n=len(m['a']);p=m['pairs'];i,j=p.T
    sim=np.zeros((len(coef),2,n,n))
    for k,(tag,M)in enumerate(matrices27(m)):
        need(TAGS27[k]==tag,'feature')
        for h in np.flatnonzero(coef[:,k]):sim[h]+=M*coef[h,k]
    right=np.stack((sim[:,:,i,i],sim[:,:,j,j]),0)
    wrong=np.stack((sim[:,:,i,j],sim[:,:,j,i]),0)
    D=right.sum(0)-wrong.sum(0)
    need(np.max(abs(D[0]-m['margin']))<1e-12,'spelling')
    rate=np.where(abs(D)<=1.e-7,.5,D>0).mean(1)
    strict=(right.min(0)>wrong.max(0)+1.e-7).all(1)
    rank=np.stack([[rank27(v) for v in S]for S in sim])
    joint=(rank==1).all((1,3));positive=(D>1e-7).all(1)
    return np.stack([rate,strict,joint[:,i]&joint[:,j],positive],-1).transpose(1,0,2),rank,D
def ident27(q,log):
    need(book(G27)['scopePass'],'format')
    coef=np.load(M27/'local/panel.npz')['coeff']
    summaries=[];cases=[];data={};info={};checks={}
    for j,tag in enumerate(['old','fresh']):
        m=bundle27(tag);stats,ranks,D=compare27(m,coef)
        data[tag+'_stats']=stats;data[tag+'_ranks']=ranks;data[tag+'_D']=D
        data[tag+'_pairs']=m['pairs']
        log(tag+' global',2*j+1,4)
        g=m['masks'];pos=m['pairs'];rows=m['a']
        flags=(ranks==1).all((1,3)).T
        mids=METHODS27;h=mids.index('combined');w=mids.index('lexical')
        families=[v['family']for v in rows];W=draw14(families);W/=W.sum(1,keepdims=True)
        globalv=W@flags
        info[tag]={}
        for a,k in enumerate(mids):
            d=dict(success=int(flags[:,a].sum()),one=int((ranks[a]==1).sum()),total=len(rows),medianWorst=float(np.median(ranks[a].max((0,2)))))
            for name,v in [('rate',globalv[:,a]),('gainVsChar',globalv[:,a]-globalv[:,0]),('gainVsLex',globalv[:,a]-globalv[:,w])]:ci21(d,name,v)
            info[tag][k]=d
        if tag=='fresh':
            report=info[tag]['combined']
            checks['global']=all(report[k]>.05 and report[k+'Lo']>0 for k in ['gainVsChar','gainVsLex'])
        for subset,mask in g.items():
            if not mask.any():continue
            data[tag+'_m_'+subset]=mask
            avg,count=draws26(m,pos[mask])
            v=avg(stats[mask].reshape(mask.sum(),-1)).reshape(4001,len(mids),4)
            for a,k in enumerate(mids):
                d=dict(panel=tag,scope=subset,method=k,**count,strictHits=int(stats[mask,a,1].sum()),bothGlobal=int(stats[mask,a,2].sum()))
                for label,t in [('rate',v[:,a,0]),('strict',v[:,a,1]),('both',v[:,a,2]),('positive',v[:,a,3]),
                    ('vsChar',v[:,a,0]-v[:,0,0]),('vsLex',v[:,a,0]-v[:,w,0]),('strictVsLex',v[:,a,1]-v[:,w,1]),('strictVsChar',v[:,a,1]-v[:,0,1])]:
                    ci21(d,label,t)
                summaries.append(d)
                if tag=='fresh'and a==h:
                    support=count['genera']>=20 and count['families']>=10
                    if subset in ('clean','newGenus'):checks[subset]=bool(support and all(d[x]>.05 and d[x+'Lo']>0 for x in ('vsChar','vsLex')))
                    if subset=='weak':checks['weak']=bool(support and d['rate']>.55 and d['rateLo']>.5)
                    if subset=='same':checks['same']=bool(support and min(d['strictVsLexLo'],d['strictVsCharLo'])>0)
        for ix,(a,b)in enumerate(pos):
            l,r=rows[a],rows[b]
            d=dict(panel=tag,A=l['taxon'],aliasA=l['alias'],B=r['taxon'],aliasB=r['alias'],family=l['family'],
                eligible=g['clean'][ix],weak=g['weak'][ix],same=g['same'][ix],strong=g['strong'][ix],margin=m['margin'][ix],
                rankA=int(ranks[h,:,a].max()),rankB=int(ranks[h,:,b].max()))
            for z,k in enumerate(mids):d[k]=stats[ix,z,0];d[k+'Strict']=int(stats[ix,z,1])
            cases.append(d)
        log(tag+' comparisons',2*j+2,4)
    archive20(I27,**data)
    return dict(globalLookup=info,gates=checks,passed=len(checks)==5 and all(checks.values()),
        methods=METHODS27,limit='Ordered two-species matching and full candidate search are separate. No color answer available to scorer. Wrong/weak subsets strictly diagnostic. Global species-weighted, conditional scores equal genus. No native intervention.'),cases,summaries
if __name__=='__main__':
    stage27(I27,ident27,DESIGN27['identity'],[N27,M27,G27],['p4527_capture.py','p4527_mechanism.py'])
