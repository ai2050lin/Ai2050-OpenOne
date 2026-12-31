"""Paired two-way descriptive contrasts. Each donor pair and each receiver has equal weight."""
from p4790_audit import *
def grid(r):
    return {(x['row'],x['form'],x['arm'],x['source']//2 if x['source']!=None else None):x for x in data(r)}
def exact(x,w):return x['top']==w and x['stop']!='limit' and x['flowerTag']==('hit' if w=='flower'else 'higher')
def groups(G,i,f):
    return [G[i,f,a,None]for a in ['raw','off','active']]
def lost(G,i,f):
    a,b,c=groups(G,i,f)
    return exact(a,'flower')and exact(b,'plant')and exact(c,'flower')
def screen_results():
    G=grid(R);summary={};changed=[]
    for f in (0,1):
        for k,cohort in [('new',range(2,len(rows))),('old',range(2)),('ornamental',range(2,76))]:
            out=collections.Counter()
            for i in cohort:
                a,b,c=groups(G,i,f)
                assert G[i,f,'legacy',None]['answer']==b['answer']
                out.update(dict(n=1,complete=a['stop']!='limit',flower=exact(a,'flower'),plant=exact(a,'plant'),
                    off_first=a['top']!=b['top'],ctrl_first=a['top']!=c['top'],off_text=not b['sameText'],ctrl_text=not c['sameText'],
                    off_drop=exact(a,'flower') and exact(b,'plant'),ctrl_drop=exact(a,'flower')and exact(c,'plant'),selective=lost(G,i,f)))
                if k!='ornamental' and (a['top']!=b['top']or a['top']!=c['top']):
                    changed.append(dict(row=i,name=a['name'],form=f,natural=a['answer'],off=b['answer'],active=c['answer'],margin=a['lead'],loss=lost(G,i,f)))
            summary[k+str(f)]=dict(out)
    save(R/'changed.csv',changed)
    write(R/'screen.json',summary);print(summary)
def bootstrap(a):
    nr,nd=a.shape;rng=np.random.default_rng(4790)
    b=a[rng.integers(nr,size=(10000,nr,1)),rng.integers(nd,size=(10000,1,nd))].mean((1,2))
    return dict(mean=float(a.mean()),ci=np.quantile(b,[.025,.975]).tolist(),nR=nr,nPairs=nd,posR=int((a.mean(1)>0).sum()),posPairs=int((a.mean(0)>0).sum()),byPair=a.mean(0).tolist(),byReceiver=a.mean(1).tolist())
def paired(j,k,G):
    a=G[j,0,'raw',None];b=G[k,0,'raw',None]
    def span(i):return [doc['seq'][2*i][h]for h in doc['spans'][2*i]]
    common=bool(set(span(j))&set(span(k)));ds=abs(a['lead']-b['lead'])
    close=len(span(j))==len(span(k)) and not common and ds<=.5
    return dict(i=j,j=k,first=a['name'],second=b['name'],top1=a['top'],top2=b['top'],rival1=a['second'],rival2=b['second'],margin1=a['lead'],margin2=b['lead'],diff=ds,n1=len(span(j)),n2=len(span(k)),overlap=common,close=close,strict=close and a['top']==b['top']and a['second']==b['second'])
if __name__=='__main__':screen_results()
