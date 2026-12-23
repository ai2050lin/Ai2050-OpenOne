from p4589_score import *
def late(d):
    p=validate(d);check(D/'follow.md',p['design']['follow'])
    z=np.load(d/'scores.npz');q=np.load(d/'donors.npz');c=label[E];h=ref[E]
    eidx=4*E[:,None]+np.arange(4)
    need(np.array_equal(eidx.ravel(),q['use']),'E order')
    for k,t in [('self',E),('alias',E),('near',W),('wrong',W),('other',C),('midTrue',E),('midFalse',W)]:
        need(np.array_equal(q[k].reshape(-1,4),4*t[:,None]+(np.arange(4)^(2 if k in ['alias','wrong','midTrue','midFalse']else 0))),'donor '+k)
    y={k:(z[k][q['use']]if k=='full'else z[k]).reshape(-1,2,2,11)for k in z.files}
    pick={k:v.argmax(-1)for k,v in y.items()};right={k:v==c[:,None,None]for k,v in pick.items()}
    m={k:np.array([a[...,i]-a[...,j]for a,i,j in zip(v,c,h)],float)for k,v in y.items()}
    full=m['full'];off=m['cut']
    effects=dict(mid=full-m['mid'],late=full-m['late'],total=full-off,J=full-m['mid']-m['late']+off,
      alias=m['alias']-off,wrong=m['wrong']-off,gap=m['alias']-m['wrong'],near=m['alias']-m['near'],other=m['alias']-m['other'],roll=m['alias']-m['roll'],midGap=m['midTrue']-m['midFalse'])
    st=right['full'].all((1,2));wh=(z['full'].argmax(-1).reshape(-1,2,2)[W]==c[:,None,None]).all((1,2))
    same=gen9[E]==gen9[W];all0=np.ones_like(st)
    res={}
    for name,g in dict(all=all0,stable=st,same=same,sameStable=same&st&wh,other=~same).items():
        out={}
        for k,x in effects.items():
            out[k]=dict(**stats(x[g],fam9[E[g]]),cells=x[g].mean(0).tolist(),forms=[stats(x[g,j],fam9[E[g]])['ci'] for j in range(2)],positiveAll=int((x[g]>0).all((1,2)).sum()))
        counts={}
        loss=right['full']&~right['cut']
        for k,x in right.items():
            counts[k]=dict(correct=int(x[g].sum()),lost=int((~x[g]&right['full'][g]).sum()),rescued=int((x[g]&loss[g]).sum()),changed=int((pick[k][g]!=pick['full'][g]).sum()))
        res[name]=dict(effects=out,counts=counts)
    with (D/'late.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['id','form','template','arm','top','gap',*HUES])
        for i,j,k,a in itertools.product(range(len(E)),range(2),range(2),z.files):
            w.writerow([test[E[i]]['id'],j,k,a,HUES[pick[a][i,j,k]],m[a][i,j,k],*y[a][i,j,k]])
    save(D/'late.json',res)
    for k,v in res['all']['effects'].items():print(k,np.round(v['ci'],4),np.round(v['forms'],4) if 'ap'in k else '')
    print(res['all']['counts'],res['same']['effects']['gap']['ci'])
if __name__=='__main__':late(D/sys.argv[-1]/'local')
