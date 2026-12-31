"""Post hoc checks. Never alter frozen match sets, groups, or primary intervals."""
from p4764_extension_score import make
from p4764_score import *
def diagnostics(t):
    k=t.k;uv=t.validPairs[primary[k]];a,b=uv.T
    if not len(a):return {}
    v=t.measures
    report={}
    report['topTokens']=[[int(j),t.token(j),int(n)]for j,n in collections.Counter(t.orig[a]).most_common(10)]
    report['tokenOverlap']=sum(int(t.orig[i]==t.ref[i])for i in a)
    report['positionRange']=[int(f(len(t.doc['seq'][i])-1 for i in a))for f in (min,max)]
    report['terminalTokens']=collections.Counter(str(t.doc['seq'][i][-1])for i in a)
    if t.q:
        q=dict(np.load(t.d/'B34.npz'))
        report['flip']={}
        for j,name in enumerate(t.names):
            report['flip'][name]={}
            for measure in ('gate','up','z'):
                x=q[measure][0,:,j]
                report['flip'][name][measure]=[int((x[a]*x[b]<0).sum()),float(x[a].mean()),float(x[b].mean())]
        report['rescue']=dict()
        for side,u in [('first',a),('second',b)]:
            report['rescue'][side]={m:int((v[m][u]>0).sum())for m in ('both','upGain','gateGain','upVsGate','upVsCtrl')}
        report['order']={str(z):t.pair(uv[[t.rows[i]['order']==z for i in a]]) for z in (0,1)}
    if k=='llama':
        report['byFrame']={str(z):t.pair(uv[[t.rows[i]['template']==z for i in a]])for z in (0,1)}
        report['byArticle']={str(z):t.pair(uv[(t.orig[a]==264)==z])for z in (False,True)}
        report['literalSameAsTop']=int((t.orig[a]==t.lit[a]).sum())
        report['byOriginal']={}
        for task in ['Copy0','Define0','Copy1','Define1','Copy2','Define2']:
            u=t.panels()[task]
            report['byOriginal'][task]={}
            for isArticle in (True,False):
                sub=u[(t.orig[u]==264)==isArticle]
                report['byOriginal'][task][str(isArticle)]=t.panel(sub)
    if k=='glm':
        for i in [2,3,4,5]:
            un=uv.ravel()
            top=t.orig[un]==t.ref[un]
            new=t.win[un,i]==t.ref[un]
            delta=t.scr['entropy'][un,i]-t.scr['entropy'][un,0]
            report[t.A[i]]=dict(down=int((delta<0).sum()),downWrong=int(((delta<0)&~top).sum()),wrong=int((~top).sum()),
                      lost=int((top&~new).sum()),gained=int((new&~top).sum()),hits=int(new.sum()),base=int(top.sum()))
    return report
if __name__=='__main__':
    for k in list(MODELS)+['extension','qualified']:
        import p4764_qualified as qualified, p4764_extra as extra
        folder=R if k in MODELS else R/k
        if (folder/('qwen' if k not in MODELS else k)/'done.json').exists():
            t=Run(k) if k in MODELS else make(qualified if k=='qualified'else extra)
            report=diagnostics(t);write(folder/f'{t.k}_checks.json',report)
            print(k,{a:v for a,v in report.items()if not a.startswith('by')and a!='order'})
