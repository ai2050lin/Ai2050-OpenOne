"""Independent 55-margin audit, baseline replay, fold membership, ridge SVD cross-check."""
from p4743_predict import *
def verify(tag):
    d=R/tag
    doc=read(R/f'{tag}.json');rows=doc['rows'];s=np.load(d/'scores.npz')
    scores=s['logits'].astype(float);assert np.isfinite(s['kl']).all()
    labels=read(d/'arms.json')
    i,j=np.triu_indices(11,1)
    def load(path):
        return dict(zip(read(path/'arms.json'),np.load(path/'scores.npz')['logits'].astype(float)))
    def calc(L,kind):
        x=L['free_own'if kind else'nat']
        u=L['free_omit'if kind else'dropLate'];v=L['free_alias'if kind else 'alias']
        a=x-u;b=v-u;a=a[:,i]-a[:,j];b=b[:,i]-b[:,j]
        p=(a*b).mean(1);e=(b*b).mean(1);base=(a*a).mean(1)
        c=p/np.maximum(np.sqrt(e*base),1e-13)
        return np.c_[c,p,e,base]
    L=load(d);y=calc(L,True);ty=calc(load(old/tag),False)
    meta=read(R/f'{tag}_metrics.json');e=np.load(d/'early.npz')
    dist={}
    for key,v in L.items():
        a=v-L['free_own'];dist[key]=np.square(a[:,i]-a[:,j]).mean(1)
    chk={}
    for key,u in [('omit',dist['free_omit']),('reverse',dist['free_reverse']),('third',dist['free_third']),('independent',(dist['free_ind']+dist['free_indrev'])/2)]:
        chk[key]=abs((u-dist['free_alias']).mean()-meta['controls'][key]['mean'])
    chk['gate']=abs((dist['free_third']-dist['free_alias']-dist['g_third']+dist['g_alias']).mean()-meta['main']['gate']['mean'])
    chk['gain']=abs(y[:,3]-dist['free_alias']-2*y[:,1]+y[:,2]).max()
    for k,jj in [('cos',0),('energy',2)]:
        chk[k]=abs(((e['lex'][:,jj]-y[:,jj])**2-(e['hs14'][:,jj]-y[:,jj])**2).mean()-meta['main'][k]['mean'])
    stages=np.load(d/'stages.npz')['scores'].astype(float)
    actual=np.stack([[L[k+'_'+op] for op in ['omit','own','alias']]for k in ['free','g','first','last','u','both']])
    chk['readout']=abs(stages[-1]-actual).max()
    oldrows=read(old/f'{tag}.json')['rows']
    assert all(t['gold']==rows[q^12]['gold']==rows[q^4]['gold']==rows[q^8]['gold'] for q,t in enumerate(rows))
    for f,mask in enumerate(e['trainMask']):
        train={a['name'].casefold()for a,v in zip(oldrows,mask)if v}
        dev={x['name'].casefold()for q,x in enumerate(rows)if q//16%4==f}
        assert not train&dev
    state=np.load(d/'state.npz')
    assert all(len(row['ids'])-1==p for row,p in zip(rows,state['pos']))
    chk['early']=float(abs(state['early']-e['h14'][2]).max())
    saved=np.load(old/tag/'early.npz')
    for key in ['lex','hs0','hs8','hs14']:
        a=metadata(oldrows);b=metadata(rows)
        if key!='lex':
            a=np.c_[a,geom(saved[key])]
            b=np.c_[b,e['geo'+key]]
        vals=e[key]
        errors=[]
        for f,mask in enumerate(e['trainMask']):
            test=(np.arange(len(b))//16%4==f)
            x=a[mask];mu=x.mean(0);sd=x.std(0)
            sd=np.where(sd<.00001,1,sd)
            y0=ty[mask].mean(0);u,c,vt=np.linalg.svd((x-mu)/sd,full_matrices=False)
            beta=vt.T@(c[:,None]/(c[:,None]**2+150)*(u.T@(ty[mask]-y0)))
            q=np.clip((b[test]-mu)/sd,-4,4)@beta+y0
            q[:,0]=np.clip(q[:,0],-1,1);q[:,2:]=np.maximum(q[:,2:],0)
            errors.append(abs(q-vals[test]).max())
        chk['forecast_'+key]=max(errors)
    print(tag,chk,flush=True)
    assert max(chk.values())<.01 and max(v for k,v in chk.items()if k!='readout')<1e-6
    write(R/f'{tag}_verify.json',chk)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verify(tag)
