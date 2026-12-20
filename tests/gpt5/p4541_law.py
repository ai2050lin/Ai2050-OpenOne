"""Freeze prior to computing the held interaction. Exposed material, transfer diagnostics only."""
from p4541_base import *
SPEC=dict(task='Current 796 single scientific NP2, paired 4308 diff/3208 same, two names two orders. Reconstruct centered double block from single blocks. Predict centered double change and its factorial interaction from PRE-intervention measurements only. No label, held singles or held shift used as feature. Native F included for conditional, not early prediction.',
 model='736 development scientific NP2 excluding anchors, family disjoint. Fixed intercept and kernel ridge, lambda 1 (unit average diagonal per group). No tuning. Controls character bigrams, length, clean 11 scores, developmental constant. Native clean B28/6, B30/5 separately and together. Compound stacks sum normalized kernels. Same term and other register inputs. No refitting.',
 gate='R=1-SSE/energy of measured perturbation, or within-genus pair difference. Whole-family bootstrap 4000 (seed 4540), ratios genus balanced for pairs. Only retain general conditional law if gain over F and zero >.05 with lower>0 and R>0 every name/order on different pairs. Report transfer gap. Singles addition separate retrospective oracle, no score input in learned head-only. Diagnostics on old exposed prompts. No blind or edits.',
 power='One primary question per species, nominal .05 at .20 discordance, descriptive cluster intervals for continuous scores. Do not convert n pairs into power. No equivalence or multiple candidate ranking.')
def kernel(train,test):
    from sklearn.feature_extraction.text import CountVectorizer
    C=CountVectorizer(analyzer='char',ngram_range=(2,2),binary=True,dtype=np.float64)
    from sklearn.preprocessing import normalize
    v=normalize(C.fit_transform(train));u=normalize(C.transform(test))
    return (v@v.T).toarray(),(u@v.T).toarray()
def gram(a,b):
    x=a-a.mean(0);y=b-a.mean(0);scale=np.mean(sq(x))
    return (x@x.T)/scale,(y@x.T)/scale
def run(d,write):
    P=fields('pilot');X=fields('eval');m=X['meta'];n=P['meta']
    tr=(np.arange(len(n['qid']))>=12)&(n['register']==0);idx=m['primary']
    require(tr.sum()==736 and idx.sum()==796 and not set(n['family'][tr])&set(m['family']),'disjoint')
    s,pairs=grids(X);require(s.shape==(943,2,2),'grid')
    a=n['name'][tr];b=m['name'];L=lambda v:np.array([[len(t),len(t.split())]for t in v],float)
    bases={'word':kernel(a,b),'size':gram(L(a),L(b)),'f':gram(P['f'][tr],X['f'])}
    for j in range(2):bases[str(j)]=gram(P['heads'][j][tr],X['heads'][j])
    Y=np.concatenate([P[t][tr]for t in ['Y','I']],1)
    avg=Y.mean(0);fit=dict(mean=np.tile(avg,(len(b),1)))
    for k,h in [('form',['word','size']),('F',['f']),('H28',['0']),('H30',['1']),('two',['0','1']),('Ftwo',['f','0','1'])]:
        g,u=[sum(bases[t][j]for t in h)for j in [0,1]]
        fit[k]=u@np.linalg.solve(g+np.eye(len(a)),Y-avg)+avg
    pred={k:np.split(v,2,1)for k,v in fit.items()}
    for k in ['two','Ftwo']:
        for name,axis in [('Other',1),('Order',2)]:
            z=fit[k].copy();z[s]=fit[k][np.flip(s,axis=axis)]
            pred[k+name]=np.split(z,2,1)
    pred['addOracle']=(X['J'],np.zeros_like(X['J']))
    # Independent sampling units for species and pairs differ.
    impact=[];results=[];cases=[];harm=[]
    for i in range(2):
        for j in range(2):
            ids=s[:,i,j][idx[s[:,0,0]]];require(len(ids)==796,'primary')
            for pool,ix in [('one',ids)]+[(k,v[:,:,i,j])for k,v in pairs.items()]:
                single=ix.ndim==1;sel=ix if single else ix[:,0];g=m['genus'][sel];f=m['family'][sel]
                agg=group(f,None if single else g)
                def diff(v):return v[ix] if single else v[ix[:,0]]-v[ix[:,1]]
                y,z,t,u=map(diff,[X['Y'],X['I'],X['U'],X['V']])
                base=dict(reg=i,order=j,pool=pool,count=len(ix),genera=len(set(g)),families=len(set(f)))
                row={**base}
                ratios(row,agg,addR=(sq(y)-sq(z),sq(y)),signed=(dot(z,y),sq(y)),cross=(2*dot(t,u),sq(y)),
                       strength28=(sq(t),sq(y)),strength30=(sq(u),sq(y)))
                if single:
                    clean=X['win'][ix,0];both=X['win'][ix,1];add=win(X['f'][ix]+X['J'][ix])
                    row.update(swaps=int(sum(clean!=both)),disagree=int(sum(both!=add)),matchedChanges=int(sum((both==add)&(both!=clean))),
                        excess=int(sum((both!=add)&(both==clean))),meanI=float(np.linalg.norm(z,axis=1).mean()))
                else:
                    row.update(swaps='',disagree='',matchedChanges='',excess='',meanI='')
                impact.append(row)
                for r,dst in enumerate([y,z]):
                    err=sq(diff(pred['F'][r])-dst)
                    for key,v in pred.items():
                        w=diff(v[r]);rr=dict(**base,target=['H','I'][r],model=key)
                        e=sq(dst-w)
                        ratios(rr,agg,R=(sq(dst)-e,sq(dst)),gainF=(err-e,sq(dst)))
                        results.append(rr)
            # Same-color protection and prediction of unintended switches, both recipients, all four cells.
            ix=pairs['same'][:,:,i,j];clean=X['win'][ix,0];actual=X['win'][ix,1];gold=m['gold'][ix]
            loss=(clean==gold)&(actual!=gold)
            for key,v in pred.items():
                predWin=win(X['f'][ix]+v[0][ix]);risk=(clean==gold)&(predWin!=gold)
                harm.append(dict(reg=i,order=j,model=key,pairs=len(ix),either=int(loss.any(1).sum()),both=int(loss.all(1).sum()),
                    sideA=int(sum(loss[:,0])),sideB=int(sum(loss[:,1])),riskEither=int(risk.any(1).sum()),
                    captured=int(sum(loss.any(1)&risk.any(1))),falseAlarm=int(sum(~loss.any(1)&risk.any(1)))))
            for k in ids:
                cases.append(dict(qid=m['qid'][k],code=m['code'][k],name=b[k],reg=i,order=j,base=X['win'][k,0],H=X['win'][k,1],
                    add=win(X['f'][k]+X['J'][k]),H28=X['win'][k,2],H30=X['win'][k,3],normY=np.linalg.norm(X['Y'][k]),normI=np.linalg.norm(X['I'][k])))
    for name,lst in zip(['factor','forecast','cases','protect'],[impact,results,cases,harm]):check41(d,name+'.csv',lst,write)
    zz={**fit,'Y':X['Y'],'I':X['I'],'qid':m['qid']}
    if write:np.savez(d/'pred.npz',**zz)
    else:
        old=np.load(d/'pred.npz');require(all(np.array_equal(old[k],v)for k,v in zz.items()),'pred')
    print(impact[0]);print([(x['pool'],x['target'],x['model'],round(x['R'],3))for x in results if x['reg']==x['order']==0 and x['model']in ('F','two','Ftwo','twoOther','addOracle')])
if __name__=='__main__':
    spec=plan(SPEC,['law']);spec['size']=check_phase(.05,796,.2)
    cpu(sys.argv[1],spec,run)
