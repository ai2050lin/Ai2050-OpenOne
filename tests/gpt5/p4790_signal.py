"""Post hoc diagnostic. AUC with ties as halves. No new end points selected in either panel."""
from p4790_audit import *
V=R/'hold'
sig=[]
for name,path in [('old',V),('new',R)]:
    r=read(path/'panel.json');tr=np.load(path/'glm/trace.npz')
    z=tr['z0'].astype(float);keep=tr['keep'].tolist()
    for f in [0,1]:
        A=[2*i+f for i,x in enumerate(r)if (i>=2 and x['group']=='ornamental' if name=='new' else x['value']=='flower' and x['name']not in ('dandelion','nasturtium'))]
        B=[2*i+f for i,x in enumerate(r)if (x['group']!='ornamental'if name=='new'else x['value']!='flower')]
        for grp,b in [('other',B)]+([('foliage',[i for i in B if r[i//2]['group']=='foliage'])] if name=='new'else []):
            for unit in [1925,7888]:
                g,u,a=z[:,:,keep.index(unit)]
                for var,v in [('gate',g),('absUp',abs(u)),('absZ',abs(a))]:
                    pair=v[A,None]-v[None,b]
                    sig.append(dict(panel=name,form=f,compare=grp,unit=unit,var=var,nA=len(A),nB=len(b),medianA=np.median(v[A]),medianB=np.median(v[b]),auc=np.mean((pair>0)+.5*(pair==0))))
save(atlas/'signal.csv',sig)
rep=list(csv.DictReader((atlas/'replication.csv').open(encoding='utf-8-sig')))
cross=[]
for f in [0,1]:
    for grp in ['flower','other']:
        d=[x for x in rep if int(x['form'])==f and (x['value']=='flower')==(grp=='flower')]
        z,u,e=(np.array([float(x[k])for x in d])for k in ['z','up','effect'])
        cross.append(dict(form=f,group=grp,n=len(d),zMatch=int(sum(z*e>0)),upMatch=int(sum(u*e>0)),medianAbs=float(np.median(abs(e))),counter=[x['seq']for x,k in zip(d,z*e<=0)if k]))
write(V/'sign.json',cross)
print(cross)
for x in sig:
    if x['form']==0 or x['var']=='gate':print(*[round(float(k),4) if isinstance(k,float) else k for k in x.values()])
