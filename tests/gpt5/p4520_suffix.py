"""Post hoc matched terminal IDs, token counts and alternative value group, same discovery fit."""
import numpy
import p4517_base
from p4520_color import *
L20=BASE20/'suffix'
def suffix20(q,log):
    from safetensors import safe_open
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    color=zero16(z[f[:,:,[1,4]],:11].astype(float))
    i,j,y,scope=domains20(m,te)
    F=np.load(F20/'local/panel.npz')
    tokens=np.array([r['ids'][r['pos'][0]] for r in p])
    lengths=np.array([len(r['spans']['N']) for r in p])
    seed=peer20(m,tr);n=len(tr)
    ids=[[tr.index(t) for t in g] for _,g in bygen17(m,tr)]
    center=np.eye(n)
    for idx in ids:
        center[np.ix_(idx,idx)]-=1/len(idx)
        center[idx]/=np.sqrt(len(idx))
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    name='model.layers.29.';vn=name+'self_attn.v_proj.weight';gn=name+'input_layernorm.weight'
    need(ix[vn]==ix[gn]and file_sha(folder/ix[vn])==q['snapshot']['hashes'][ix[vn]],'identity')
    with safe_open(str(folder/ix[vn]),framework='pt',device='cpu') as sf:
        mat=sf.get_tensor(vn).float().numpy().astype(float).reshape(8,128,-1)
        mat*=sf.get_tensor(gn).float().numpy().astype(float)
    need(book(F20)['alt']==0,'group 0')
    features=dict(finalV=F['finalV'],nativeV=F['nativeV'],finalState=F['suffix'],
        otherLast=F['suffix']@mat[0].T*(np.linalg.norm(mat[2])/np.linalg.norm(mat[0])),
        staticLast=B17(old20(m,p,0)),length=np.eye(11)[lengths])
    old={(v['source'],v['target'],v['method']):float(v['R'])for v in readcsv16(C20) if v['scope']=='all'}
    rows=[];cases=[];pan={}
    for a,source in enumerate(['science','common']):
        names=h[:,a]
        sameID=(tokens[names[te][i]]==tokens[names[te][j]]).all(1)
        sameN=(lengths[names[te][i]]==lengths[names[te][j]]).all(1)
        masks=dict(all=np.ones(len(i),bool),sameID=sameID,sameN=sameN,both=sameID&sameN,neither=~(sameID|sameN))
        pred={}
        for tag,x in features.items():
            yy=[]
            for d in [0,1]:
                data=x[names[:,d]].astype(float)
                X=unit20(data-data[tr].mean(0))
                U=center@X[tr];K=(X[te]@U.T)
                truth=center@color[tr,:,1-d].reshape(n,-1)
                yy.append(K@np.linalg.solve(U@U.T+np.eye(n),np.hstack([truth,truth[seed]])))
            yy=np.stack(yy,2).reshape(len(te),2,2,11,2).transpose(0,1,2,4,3)
            pred[tag]=yy[:,0]
            if tag=='finalV':pred['finalWrong']=yy[:,1]
        tags=list(pred);Y=np.stack([v[i]-v[j]for v in pred.values()],-1)
        T=color[te][i,:,::-1]-color[te][j,:,::-1]
        err=np.square(Y-T[...,None]).mean((2,3));den=np.square(T).mean((2,3))
        pan[source+'MSE']=err;pan[source+'den']=den
        need(np.abs(Y[sameID,...,tags.index('staticLast')]).max(initial=0)<1.e-10,'lexical cancel')
        need(np.abs(Y[sameN,...,tags.index('length')]).max(initial=0)<1.e-10,'length cancel')
        for r,(u,v)in enumerate(zip(i,j)):
            cases.append(dict(source=source,A=m['a'][te[u]]['taxon'],B=m['a'][te[v]]['taxon'],sameID=bool(sameID[r]),sameN=bool(sameN[r])))
        for key,mask in masks.items():
            groups=defaultdict(list)
            for r in np.flatnonzero(mask):groups[group16(m,te[i[r]])].append(r)
            if not groups:continue
            fam=[g[0]for g in groups];num=len(set(fam));draw=draw14(fam)
            for t,target in enumerate(['science','common']):
                E=np.array([err[g,t].mean(0)for g in groups.values()])
                D=np.array([den[g,t].mean()for g in groups.values()])
                R=1-(draw@E)/(draw@D)[:,None]
                for l,tag in enumerate(tags):
                    if key=='all' and tag in ['finalV','nativeV']:
                        need(abs(R[0,l]-old[source,target,tag])<1.e-10,'replication')
                    row=dict(source=source,target=target,scope=key,method=tag,pairs=int(mask.sum()),genera=len(groups),families=num,support=num>=10 and len(groups)>=20)
                    for metric,v in [('R',R[:,l]),('vsWrong',R[:,l]-R[:,tags.index('finalWrong')]),('vsOther',R[:,l]-R[:,tags.index('otherLast')]),('vsPool',R[:,l]-R[:,tags.index('nativeV')])]:
                        row[metric],row[metric+'Lo'],row[metric+'Hi']=ci17(v)
                    rows.append(row)
        log(source,a+1,2)
    archive20(L20,**pan)
    return dict(methods=tags,limit='Follow-up on exposed pairs. Same last ID and equal name token count in both frames only. Other spelling and semantic family signals, prior and output biases not excluded.'),cases,rows
if __name__=='__main__':
    stage20(L20,suffix20,dict(common=SPEC20,detail='Post hoc specific confounds for finalV. No refit on subsets. Compare length one-hot, static last, full hs29 last, matched norm group 0 last and finalV with within-genus training target rotation. Both forms must match. Both name directions and controls. Positive gains and R>.10 descriptive only with >=20 genera and >=10 families. Require same-pair cancellation and recovery of full-sample R.'),[F20,C20],['p4520_color.py','p4520_mapping_fixed.py','p4520_features.py','p4520_account.py'])
