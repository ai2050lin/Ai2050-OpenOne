"""Recover physical names and only the real P4529 witness comparisons."""
import p4524_base
from p4530_base import *
def build30(q,log):
    ori,r,rest=source30();a=panel28(O29);O=a['owner'];Y=a['response'];labels=a['label'];names=r+rest
    colors=np.array([t['color']for t in names]);taxa=np.array([t['family']+' '+t['genus']for t in names])
    gen=(taxa[:164,None]==taxa[labels]);same=colors[:164,None]==colors[labels]
    need(len(ori)==len(O)==6932,'rows')
    rows=[];cases=[];pan=dict(origin=ori,same=same,gen=gen)
    for tag,total in [('all',112),('genusSame',69)]:
        old=[x for x in readcsv16(O29)if x['pool']==tag]
        count=0;replaced=0
        for i,x in enumerate(old):
            if x['eligible']!='True':continue
            u=np.flatnonzero(O==i);v=np.flatnonzero((O!=i)&((gen[i]&same[i])if tag!='all'else True))
            E=(Y[i,v,None,:]-Y[i,None,u,:].reshape(1,len(u),2)).min(-1)
            j,k=np.unravel_index(E.argmax(),E.shape);p=u[k];t=v[j]
            z=float(E[j,k]);dom=z>1e-7;count+=dom
            if dom:need(int(x['qIndex'])==t and int(x['pIndex'])==k and abs(float(x['minDifference'])-z)<1.e-10,'witness')
            replaced+=int(int(x['pIndex'])>=len(u) or int(x['qIndex'])<0)
            cases.append(dict(pool=tag,selector=i,code=r[i]['code'],taxon=r[i]['taxon'],family=r[i]['family'],genus=r[i]['genus'],
                reference=r[i]['color'],historic=names[labels[p]]['historical'],p=int(p),q=int(t),rival=names[labels[t]]['code'],
                pOrder=int(p%2),qOrder=int(t%2),sameGenus=bool(gen[i,t]),sameColor=bool(same[i,t]),six=r[i]['six']=='True',
                dominated=bool(dom),x=Y[i,p,0]-Y[i,t,0],y=Y[i,p,1]-Y[i,t,1],margin=z))
        need(count==total,'dominance')
        rows.append(dict(pool=tag,n=sum(v['pool']==tag for v in cases),dominated=count,replaced=replaced))
    for field in ('selector','p','q','dominated','six'):pan[field]=np.array([v[field]for v in cases])
    pan['near']=np.array([v['pool']!='all'for v in cases])
    # Include the opposite-order query of each selected record as a control.
    ix=np.unique(np.r_[pan['p'],pan['q'],pan['p']^1,pan['q']^1]);src=ori[ix]
    need(len({tuple(x)for x in src})==len(ix),'unique')
    refs=[read(d/'questions.json')for d in DIR30];refs[1]=[v for v in refs[1]if v['old']<0]
    prev=read(D17/'questions.json');past={v['text']:k for k,v in enumerate(prev)}
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));templates=templates25();docs=[];reuse=[]
    for t,(d,j)in zip(ix,src):
        v=refs[d][j];row=names[labels[t]];key='historical'if t<484 else ('taxon' if (t-484)%4<2 else 'alias')
        noun=row[key];template=templates[t%2]
        text=template['text'].replace(template['taxon'],noun)
        need(v['text']==text and v['ids']==tok.encode(text,add_special_tokens=False).ids,'identity '+str(t))
        u,b,h,e=v['pos'];need((u<b)==(t%2==0)and h==max(u,b)+1 and e==len(v['ids'])-1 and e<64,'position')
        reuse.append(past.get(text,-1));docs.append(dict(id=int(t),text=text,ids=v['ids'],pos=v['pos'],name=noun,code=row['code']))
    Q=M30/'local/questions.json';emit28(Q,docs)
    reuse=np.array(reuse);pan.update(used=ix,reuse=reuse)
    log('material',1,3)
    W=panel28(S29);e=0.
    for j,(key,l,p)in enumerate([('name12',12,0),('answer34',34,3)]):
        S=unit23(B17(fetch30(ori,l,p)).astype(float));e=max(e,float(abs(W[key+'_W']@S.T-Y[:,:,j]).max()))
        log(key,j+2,3)
    need(e<1e-10,'replay')
    archive20(M30,**pan)
    return dict(records=len(ix),reuse=int((reuse>=0).sum()),missing=int((reuse<0).sum()),error=e,
       limit='All 6932 endpoints aligned. Main and restricted comparisons may share subjects and rivals. Replace artificial fit constraints by real record only in controls. Chosen on final outcome, retrospective.'),cases,rows
if __name__=='__main__':
    stage30(M30,build30,SPEC30['hypothesis']+' Recreate the max-min witness with actual inputs. Include opposite-order controls unconditionally. Require every positive exact and all endpoint scores replayed. No artificial cases used as model observations.')
