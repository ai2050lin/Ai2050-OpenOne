"""Cross-name retrieval in 453 candidates. Fit a residual map on the 163 discovery species only."""
import numpy
import p4517_base  # Load the common base before descending through the phase-specific wrappers.
from p4520_features import *
M20=BASE20/'mapping_fixed'
def unit20(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-15)
def peer20(m,idx):
    remap=np.arange(len(m['a']))
    for key,v in bygen17(m,idx):
        need(len(v)>1,'congener')
        remap[v]=np.roll(v,1)
    return np.array([idx.index(remap[j])for j in idx])
def bridge20(U,X,Y):
    # Minimize ||X + XB - Y||^2 + ||B||^2 without fitting a d by d matrix.
    coef=(U@X.T)@np.linalg.solve(X@X.T+np.eye(len(X)),Y-X)
    return unit20(U+coef)
def map20(q,log):
    m,p,h,tr,te=addresses19()
    z=np.load(F20/'local/panel.npz');data={s:z[s] for s in z.files}
    coords={j:i for i,j in enumerate(te)};neg=peer20(m,tr)
    candidates=['nativeV','hs29','embedding','otherV','query27','hs12','hs20']
    names=list(data)+[s+k for s in candidates for k in ['Fit','Wrong']]+['combined','combinedFit','combinedWrong']
    rows=[];summary=[];stats={};out={}
    lexical=readcsv16(L19)
    for c,(role,ix,src,side)in enumerate(sets19(m,p,h,te)[:3]):
        target=h[te,1-side];lab=np.array([coords[j]for j in ix])
        same=np.array([m['a'][i]['genus']for i in te])
        local=same[lab,None]==same[None,:]
        scores=np.empty((len(ix),len(names),2,2),dtype=float)
        picks=np.empty((len(ix),len(names),2),int)
        for d in range(2):
            sim={}
            for name,x0 in data.items():
                x=x0.astype(float)
                X=x[h[tr,side,d]];Y=x[h[tr,1-side,1-d]]
                a,b0=X.mean(0),Y.mean(0)
                X=unit20(X-a);Y=unit20(Y-b0)
                u=unit20(x[src[:,d]]-a);v=unit20(x[target[:,1-d]]-b0)
                sim[name]=u@v.T
                if name in candidates:
                    sim[name+'Fit']=bridge20(u,X,Y)@v.T
                    sim[name+'Wrong']=bridge20(u,X,Y[neg])@v.T
            for tag in ['','Fit','Wrong']:sim['combined'+tag]=(sim['query27'+tag]+sim['nativeV'+tag])*.5
            for w,name in enumerate(names):
                mat=sim[name];picks[:,w,d]=mat.argmax(1)
                for o,v0 in enumerate([mat,np.where(local,mat,-np.inf)]):
                    mx=v0.max(1);scores[:,w,o,d]=(v0[np.arange(len(lab)),lab]==mx)/(v0==mx[:,None]).sum(1)
        out[role]=scores;out[role+'Picks']=picks
        for row,j in enumerate(ix):
            for w,name in enumerate(names):
                i,j0=picks[row,w]
                rows.append(dict(task=role,method=name,taxon=m['a'][j]['taxon'],name=p[src[row,0]]['name'],
                    expected=p[target[lab[row],0]]['name'],NP=scores[row,w,0,0],PN=scores[row,w,0,1],
                    pickNP=p[target[i,1]]['name'],pickPN=p[target[j0,0]]['name']))
        lex=[x for x in lexical if x['method']=='chars'and x['group']==role]
        need([v['name']for v in lex]==[p[j]['name']for j in src[:,0]],'lexical align')
        for o,gal in enumerate(['global','genus']):
            char=np.array([[float(v[k])for k in (('NP','PN')if not o else ('genusNP','genusPN'))]for v in lex]).mean(1)
            r,n,ng,nf=ratings19(ix,m,np.column_stack([scores[:,:,o].mean(-1),char]))
            for w,name in enumerate(names+['chars']):
                z0=ci17(r[:,w]);row=dict(task=role,gallery=gal,method=name,count=len(ix),n=n,genera=ng,families=nf,top=z0[0],lo=z0[1],hi=z0[2])
                for label,ref in [('old','combined'),('raw','hs29'),('static','embedding'),('lex','chars'),('wrong','hs29Wrong'),('query','query27')]:
                    y=ci17(r[:,w]-r[:,(names+['chars']).index(ref)])
                    row[label],row[label+'Lo'],row[label+'Hi']=y
                summary.append(row)
            if not o:
                stats[role]={v:float(r[0,names.index(v)])for v in ['hs29','hs29Fit','hs29Wrong','nativeV','combined','combinedFit']}
                for tag in ['nativeV','combined','query27']:
                    old=V19 if tag=='nativeV'else C19
                    alias={'nativeV':'equal','combined':'earlyMean','query27':'hs27'}[tag]
                    known=next(float(v['top']) for v in readcsv16(old,'pairs.csv') if v['method']==alias and v['group']==role and v.get('gallery','global')=='global')
                    need(abs(known-stats[role].get(tag,float(r[0,names.index(tag)])))<.002,'old protocol')
        log(role,c+1,3)
    archive20(M20,**out)
    return dict(order=names,stats=stats,seed='deterministic',ridge=1.0),rows,summary
if __name__=='__main__':
    stage20(M20,map20,dict(common=SPEC20,mapping='Primary pooled RMS hs29, compare V and P4519 query27+nativeV average. Fit normalized residual ridge lambda 1 on 163 discovery names for each direction/form; cyclic other same genus target is wrong control. Include matched projection, embeddings, lexical, frozen landmarks. Global top one split ties, known-genus secondary. Never score with test labels except evaluation. Reproduce 3 prior controls to .002. Already exposed.'),[E20,F20],['p4520_features.py','p4520_account.py'])
