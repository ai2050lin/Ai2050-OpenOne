"""Exploratory factorial decomposition and signed retrieval, no change to P4700 forecasting."""
from p4700_score import *
def layout(tag):
    out=R/tag[0]
    a=np.load(out/'arms.npz')
    x,i,sel,ok,agree,other=rowstats(a)
    f=i//4%8
    masks=[4,2,1,6,5,3,7]
    keys=['layout','cue','style','role','layoutStyle','cueStyle','roleStyle']
    def atlas(values):
        v=values.reshape(n,8,4,-1).transpose(0,2,1,3).astype(float)
        v-=v.mean(2,keepdims=True)
        power=np.mean(sq(v),2)
        if power.max()<1e-14:return None
        data={}
        for key,m in zip(keys,masks):
            sign=np.array([(-1)**((r&m).bit_count())for r in range(8)])
            coef=(v*sign[None,None,:,None]).mean(2)
            e=sq(coef)
            data[key]=dict(fraction=ci(accum(e)/accum(power)),
                 residualShare=float(sq(coef-coef.mean((0,1))).sum()/max(e.sum(),1e-25)))
        assert abs(sum(r['fraction'][0]for r in data.values())-1)<1e-7
        return data
    stages={}
    for h in (0,8,14):
        field=np.load(out/f'f{h}.npy',mmap_mode='r')
        for pos,s in [('name',slice(0,2)),('first3',slice(2,5)),('last',slice(5,6))]:
            stages[str(h)+pos]=atlas(field[:,s])
    stages['output']=atlas(x)
    eff=center(a['dynamic'])-x
    stages['effect']=atlas(eff)
    # Check how much changing the query moves a single-object-endpoint margin.
    goal=win(a['cal'])[5*(i//32)+i%4];anchor=win(a['cal'])[5*(i//32)+4]
    def margin(y):
        return (y[i,goal]-y[i,anchor])*(2*sel.astype(float)-1)
    margin_shift={}
    for label in ('cue_all','layout_all','both_all','style_all','transfer_all','cue_last','cue_first3','layout_last','layout_first3'):
        actual=a[label+'_base']
        margin_shift[label]=dict(shift=ci(accum(ok*(margin(x)-margin(actual)))/accum(ok)),
            opposite=int(((win(actual)==np.where(sel,anchor,goal))&ok).sum()))
    # Drop one anchor at a time; residual comparisons remove shared template shifts.
    comparisons={}
    for label,values in [('output',x),('V',eff)]:
        def minus(v):
            v=v.reshape(n,8,4,11)
            return (v-v.mean((0,2),keepdims=True)).reshape(-1,11)
        def diff(k):
            p=center(a[k+'_base'])
            if label=='V':p=center(a[k+'_dynamic'])-p
            return p-values
        d=values[i^8]-values
        den=sq(minus(d))
        expr={k:ci(accum(dot(minus(diff(k)),minus(d)))/accum(den))for k in margin_shift}
        dropped={}
        for anchorword in sorted(set(g['anchor']for g in groups)):
            ids=np.repeat([g['anchor']!=anchorword for g in groups],32)
            dropped[anchorword]={k:float(dot(diff(k)[ids],d[ids]).sum()/sq(d[ids]).sum())for k in margin_shift}
        comparisons[label]=dict(residual=expr,drop=dropped)
    # Role energy in pre-V queries can reflect common changes, so report local role gains too.
    focus={}
    for code in (1,2,3):
        value=center(a[['','dynamic','donor2','donor3'][code]])-x
        energy=sq(value)
        role0=energy[sel].reshape(n,-1).mean(1)
        role1=energy[~sel].reshape(n,-1).mean(1)
        focus[code]=dict(ratio=ci(accum(role0)/accum(role1)),count=int((role0>role1).sum()))
    write(R/f'{tag}_atlas.json',dict(stages=stages,margin=margin_shift,withoutCommon=comparisons,focus=focus))
    print(tag,'role',[round(100*v['role']['fraction'][0],3) if v else None for v in stages.values()])
    print('V powers',[(k,round(v['ratio'][0],2),v['count'])for k,v in focus.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:layout(tag)
