from p4590_compare import *
from p4590_exchange import ARMS,specification
def contrasts(m):
    return dict(K=(m['TT']-m['WT']+m['TW']-m['WW'])/2,V=(m['TT']-m['TW']+m['WT']-m['WW'])/2,J=m['TT']-m['TW']-m['WT']+m['WW'],gap=m['RT']-m['RW'],both=m['TT']-m['WW'],nativeK=m['TR']-m['WR'],free=m['rawRT']-m['rawRW'],freeBoth=m['rawTT']-m['rawWW'],total=m['full']-m['cut'],mid=m['mid']-m['cut'],late=m['late']-m['cut'],relay=m['full']+m['cut']-m['mid']-m['late'],true=m['RT']-m['cut'],wrong=m['RW']-m['cut'])
def score():
    d=verify90('kv1');p=jsonread(d.parent/'offline_plan.json')['design']
    check(D/'exchange.md',p['plan'])
    panel=jsonread(D/'panel.json');rr=panel['rows'];cases=jsonread(d/'cases.json')
    need(cases==specification(panel),'case order')
    z=np.load(d/'scores.npz');full=z['full'];y=z['y'];dose=z['dose']
    r=4*E[:,None]+np.arange(4);ar=np.array([a['arm']for a in cases])
    rec=np.array([a['recipient']for a in cases]);need((rec[ar=='RR']==r.ravel()).all(),'index')
    atlas=jsonread(D/'atlas.json')['loo']
    mp=np.array([a['model'] if a['n']>=3 and a['model']!=None else -1 for a in [atlas[test[i]['id']]for i in E]])
    choices={'full':full[r],**{k:y[ar==k].reshape(-1,4,11)for k in ARMS}}
    top={k:v.argmax(-1)for k,v in choices.items()}
    h={k:v==label[E,None]for k,v in top.items()};lost=h['full']&~h['cut']
    data=dict(drift=float(abs(full-np.load(D/'path1/local/scores.npz')['full']).max()),replay=float(abs(choices['RR']-choices['full']).max()),dose=float(dose[:,:,5].max()),lost=int(lost.sum()),hits={k:[int(v.sum()),int((v&lost).sum()),int(v.all(1).sum())]for k,v in h.items()})
    print({k:data[k]for k in ['drift','replay','dose','lost','hits']})
    data['groups']={}
    for axis,reference in [('catalog',ref[E]),('model',mp)]:
        valid=(reference>=0)&(reference!=label[E])
        def margin(x):return np.array([v[:,i]-v[:,j]for v,i,j in zip(x.astype(float),label[E],reference)]).reshape(-1,2,2)
        m={k:margin(v)for k,v in choices.items()}
        ef=contrasts(m)
        if axis=='catalog':
            tails={};fs=sorted(set(fam9[E]));perm=np.array(list(itertools.product([-1,1],repeat=len(fs))))
            for k in ['K','V','J','gap']:
                a=np.array([ef[k][fam9[E]==f].sum() for f in fs])
                tails[k]=float((abs(perm@a)>=abs(a.sum())-1e-9).mean())
            data['holm']={};adj=0
            for j,k in enumerate(sorted(tails,key=tails.get)):
                adj=max(adj,min(1.,(4-j)*tails[k]));data['holm'][k]=[tails[k],adj]
            print(data['holm'])
        for name,mask in dict(all=valid,same=gen9[E]==gen9[W],other=gen9[E]!=gen9[W],stable=h['full'].all(1)&(full[4*W[:,None]+np.arange(4)].argmax(-1)==label[W,None]).all(1)).items():
            use=valid&mask
            if not use.any():continue
            s={k:stats(v[use],fam9[E][use]) for k,v in ef.items()}
            for k,v in ef.items():s[k]['cells']=v[use].mean(0).tolist()
            data['groups'][axis+'_'+name]=s
            print(axis,name,int(use.sum()),len(set(fam9[E][use])),{k:np.round(v['ci'],3).tolist()for k,v in s.items()if k in ('K','V','J','gap','total','free')})
    with (D/'exchange.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['id','form','frame','arm','K','V','Vtop','top','vsCatalog','vsModel','nativeMass','freeMass','rawNorm','targetNorm','scale','alignmentError','change',*HUES])
        for j,case in enumerate(cases):
            i=ix9[case['id']];l=int(np.where(E==i)[0][0]);t=label[i];v=y[j]
            w.writerow([case['id'],case['form'],case['frame'],case['arm'],rr[case['K']]['id'],rr[case['V']]['id'],HUES[full[case['V']].argmax()],HUES[v.argmax()],v[t]-v[ref[i]],v[t]-v[mp[l]]if mp[l]>=0 and mp[l]!=t else '',*dose[:,j].mean(0),*v])
    for name in ['SAEL6','EUGO']:
        j=ix9[name];item={'full':full[4*j:4*j+4]}
        for k in dict.fromkeys(case['arm']for case in cases if case['id']==name):item[k]=y[(ar==k)&(rec//4==j)]
        data[name]={k:dict(choice=[HUES[t]for t in v.argmax(1)],cat=(v[:,label[j]]-v[:,ref[j]]).tolist(),purple=(v[:,label[j]]-v[:,7]).tolist(),blue=(v[:,label[j]]-v[:,1]).tolist())for k,v in item.items()}
        for k,read in data[name].items():
            if name=='SAEL6':print(k,' '.join(read['choice']),np.round(read['purple'],2),np.round(read['blue'],2))
    save(D/'effects.json',data)
if __name__=='__main__':score()
