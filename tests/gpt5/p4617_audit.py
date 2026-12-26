from p4617_competition import *
import csv
from math import comb
def run():
    check_write(J,1<<25)
    docs={}
    for k in ['capture2','route1','edit1']:
        d=data(k);plan=read(d/'plan.json')
        for name,h in plan['code'].items():
            f=Path(__file__).with_name(name)
            if sha(f)!=h:
                assert k=='route1' and name=='p4617_competition.py'
                assert h==sha(J/'competition-before-fix.txt')
            else:assert sha(f)==h
        for name,h in plan['docs'].items():assert sha(J/name)==h
        docs[k]=read(d/'check.json')
    y=np.load(J/'route1/scores.npy').astype(float);pr=np.load(J/'routePred.npz')
    v=center(y-y[:1]);d=diff(v)
    direct=np.array([[(-1)**(i.bit_count()-j.bit_count()) if (i&j)==j else 0 for j in range(16)]for i in range(16)])
    err=np.abs((direct@v.reshape(16,-1)).reshape(v.shape)-d).max()
    assert err<1e-8
    valid=correct[:,4:]
    changed=(y.argmax(-1)!=g[:,None])&valid
    touched=changed[:,test].any((0,2))
    fam=list(map(int,np.unique(families[test][touched])))
    ad=np.load(J/'address.npz');gr=np.load(J/'gradient.npz')
    k=np.load(J/'capture2/kernel.npy')
    m=np.stack([(k[:,0,j]+k[:,1,j]-k[:,0,j+1]-k[:,1,j+1])/4 for j in [4,6]],1)
    assert np.allclose(m,gr['observed'][...,2])
    src=np.load(J/'edit1/edit.npz')
    for a in range(4):
        y0=src['scores'][:,a,1:].astype(float)-src['base'].astype(float)
        for cc in [0,1]:
            own=a^(2*cc);opp=own^1
            inc=np.array([w[:,new[i]]-w[:,g[i]] for i,w in enumerate(y0)])
            assert np.allclose(inc[:,own]-inc[:,opp],ad['advantage'][:,a//2,a%2,cc])
    out=[];tab=[];cases=[];names=[s[0].strip()for s in read(R/'qwen.json')['names']]
    for i in range(101):
        p=orig['pairs'][i]
        for j in range(4):
            a=p['ab'][j%2];meta=dict(index=i,split='hold'if i in test else 'old',family=p['family'],id=a['id'],name=a['names'][j//2],form=j//2,truth=names[g[i]],goal=names[new[i]])
            result=meta.copy()
            result['q0_gain']=ad['train'][i,j]
            for lab,u in zip(['same','sameNeighbor','alias','aliasNeighbor'],ad['increment'][i,j//2,j%2]):result[lab]=u
            for b,t in enumerate(['dLogNorm','dCos','M']):
                result[t]=gr['observed'][i,j//2,b];result[t+'_pred']=gr['predicted'][-1,i,j//2,b]
            tab.append(result)
            pred={a:(pr[a][:,i,j]+y[0,i,j]).argmax(-1)for a in ['add','linear','quadratic','joint','measured2']}
            true=y[:,i,j].argmax(-1)
            for mask in range(16):
                out.append(dict(**meta,mask=mask,natural=names[true[0]],actual=names[true[mask]],**{a:names[b[mask]]for a,b in pred.items()}))
            if i in test and (changed[:,i,j].any() or i==53):
                cases.append([f"{i} · {meta['name']}",[names[u]for u in true],[names[u]for u in pred['add']],[names[u]for u in pred['quadratic']],[round(float(result[a]),4)for a in ['same','sameNeighbor','alias','aliasNeighbor','M','M_pred']]])
    for items,file in [(out,'masks'),(tab,'teachers')]:
        with open(J/(file+'.csv'),'w',encoding='utf-8-sig',newline='')as stream:
            w=csv.DictWriter(stream,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    docs.update(subsetCheck=float(err),eventFamilies=fam,heldPairs=test[touched].tolist(),cases=len(cases))
    write(J/'audit.json',docs);write(J/'cases.json',cases);print(docs)
if __name__=='__main__':run()
