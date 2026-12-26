"""Exploratory checks in the actual high-dimensional parameter metric.
Only pre-update and post-first-step factors from this phase are used."""
from p4653_geometry import *
def inner(a,b):
    u,d=a;v,e=b
    return ((u@v.transpose(0,2,1))*(d@e.transpose(0,2,1))).sum((1,2),dtype=float)
def co(a,b):
    return inner(a,b)/np.sqrt(inner(a,a)*inner(b,b))
def calc(stage):
    check_write(B,5<<20)
    w=np.load(B/stage/'learn.npz')
    items=read(B/'qualification.json')
    U,V=np.split(w['u'],2,axis=1);D,H=np.split(w['d'],2,axis=1)
    # Positive scalar learning rates do not affect matrix cosines.
    i,j=np.cumsum([w['q0'].shape[1],w['k0'].shape[1]])
    n=len(U)
    gr=np.array([d['block']for d in items['dirs']])if stage.endswith('3')else np.arange(n)
    vals={}
    for label,slice0 in [('W',slice(None)),('Q',slice(None,i)),('K',slice(i,j)),('V',slice(j,None))]:
        d,h=D[:,:,slice0],H[:,:,slice0]
        a,b,c,e=(U,d),(V,d),(U,h),(V,h)
        fa,fb,fc=1-co(a,e),1-co(a,b),1-co(a,c)
        assert np.isfinite(fa).all() and fa.min()>-1e-4 and fa.max()<2.0001
        vals[label+'_cos']=1-fa
        vals[label+'_input']=.5*(fa+fb-fc)
        vals[label+'_downstream']=.5*(fa+fc-fb)
        vals[label+'_interaction']=fa-fb-fc
        if label=='W':
            for step,mat in enumerate((a,e)):
                size=np.minimum(3/w['wn'+str(step)],.4)
                assert abs(np.sqrt(inner(mat,mat))-size).max()<1e-4
        else:vals[label+'_pooled']=(normalized(w[label.lower()+'0'])*normalized(w[label.lower()+'1'])).sum(1)
    # Consecutive E step directions can be compared from the norm of their sum.
    x,y=[np.minimum(3/w['gn'+str(step)].astype(float),.08)for step in range(2)]
    vals['E_cos']=((w['e'].astype(float)**2).sum((1,2))-x*x-y*y)/(2*x*y)
    assert abs(vals['E_cos']).max()<1.0001
    vals['E_pooled']=(normalized(w['g0'])*normalized(w['g1'])).sum(1)
    head=[dict(index=k,item=items['items'][idx]['names'][0],**{key:x[k]for key,x in vals.items()})for k,idx in enumerate(w['ii'])]
    csvfile(stage+'_turn.csv',head)
    out={key:bootstrap(x,gr)for key,x in vals.items()}
    write(B/(stage+'_turn.json'),out)
    print(stage,[(key,round(out[key][0],4))for key in out if key in ['W_input','W_downstream','W_cos','E_cos','V_cos','V_pooled','E_pooled']])
if __name__=='__main__':
    for stage in sys.argv[1:]:calc(stage)
