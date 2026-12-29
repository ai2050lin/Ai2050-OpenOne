"""Exploratory diagnostics separate within-genus and between-template performance."""
from p4734_panel import *
def energy(x):
    return float(np.sum(x*x))
def run(tag):
    d=R/tag;doc=read(R/f'{tag}.json');a=read(d/'arms.json')
    u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    L=np.load(d/'scores.npz')['logits'].astype(float)
    z=u['z'].astype(float);w=u['W'].astype(float)
    result={}
    for label,sl in [('plant',slice(0,740)),('object',slice(740,1048)),('food',slice(1048,1176))]:
        p=np.arange(len(L[0]))[sl];r={}
        db=z[0,sl]-z[3,sl]
        def split(x):
            if label=='plant':return x.reshape(-1,2,2,x.shape[-1])
            return x.reshape(-1,2,1,x.shape[-1])
        def op(x,k):
            x=split(x)
            if k=='center':return x-x.mean((0,2),keepdims=True)
            if k=='species':return x[:,:,0]-x[:,:,1]
            if k=='shift':return x[:,0]-x[:,1]
            return x
        for k in ['full','center','shift']+(['species']if label=='plant'else []):
            y=op(db,k);r[k]={}
            for key in ['0','8','14']:
                pred=op(f[key][sl,32:64].astype(float),k)
                r[k][key]=[1-energy(y-pred)/energy(y),1-energy((y-pred)@w.T)/energy(y@w.T)]
        t=L[:,sl];ref=np.array([doc['rows'][j]['gold'] for j in p])
        first=t.argmax(2);ok=(first[0]==ref)&(np.sort(t[0])[:,-1]>np.sort(t[0])[:,-2])
        changes=t-t[0];e=((changes-changes.mean(2,keepdims=True))**2).sum(2)
        r['correct_subset']={k:float(e[a.index(k),ok].mean()) if ok.any()else None for k in ['NR','deltamean','fill14','delta14','true32','up']}
        r['success']=int(ok.sum())
        r['dual']=int(split(ok[:,None]).all(axis=(1,2,3)).sum())
        if label=='object':
            both=ok.reshape(-1,2).all(1).repeat(2)
            r['dual_E']={k:float(e[a.index(k),both].mean()) for k in ('NR','delta14','true32')}
            m=np.load(R/f'{tag}_signed.npz')
            c=np.load(d/'lens.npz')['score'].astype(float)
            r['switches']=[]
            for j,col in enumerate(doc['target']):
                sg=m[f'clean{j}_stable'][sl].reshape(-1,2)
                for i in np.flatnonzero(sg[:,0]*sg[:,1]<0):
                    x=p[2*i:2*i+2]
                    y=c[:,:,x,col]-np.delete(c[:,:,x,:],col,axis=-1).mean(-1)
                    curve=y[:,a.index(f'clean{j}highp')]-y[:,a.index(f'clean{j}highm')]
                    r['switches'].append(dict(rows=x.tolist(),both=bool(both[2*i]),name=doc['rows'][x[0]]['name'],unit=doc['units'][j],lens=curve.T.tolist()))
        result[label]=r
    result['rows']=[]
    g=u['gu'];T=u['T']
    for i,j in [(1111,0),(431,0),(1176,2),(1177,0)]:
        target=doc['target'][j];m=L[:,i,target]-np.delete(L[:,i],target,1).mean(1)
        v=dict(i=i,j=j,name=doc['rows'][i]['name'],part=doc['rows'][i]['part'],target=vocab[target],
               gate=g[[0,3],i,j].tolist(),up=g[[0,3],i,3+j].tolist(),z=z[[0,3],i,j].tolist(),pred=float(f['14'][i,32+j]),
               amp=float(u['scale']/np.linalg.norm(w[:,j])),m={k:float(m[l]) for l,k in enumerate(a) if k in ('natural','NR','delta14','up','freezeMLP') or k.startswith(('clean'+str(j),'hurt'+str(j)))})
        v['source']=[float(x/u['rms'][0,i,0]) for x in (u['emb'][i,3+j],u['H'][:,i,:,3+j].sum(),u['M'][:,i,3+j].sum())]
        v['NRsource']=[float(x/u['rms'][3,i,0]) for x in ((T[:,:,3,i,3+j]-T[:,:,0,i,3+j]).sum(0))]
        v['NRscale_effect']=float(g[0,i,3+j]*(u['rms'][0,i,0]/u['rms'][3,i,0]-1))
        assert abs(sum(v['NRsource'])+v['NRscale_effect']+v['up'][0]-v['up'][1])<.001
        result['rows'].append(v)
    write(R/f'{tag}_diagnostics.json',result)
    print(tag,'full, centered, within-genus, shift',np.round([result['plant'][k]['14']for k in ['full','center','species','shift']],4))
    print('qualified rows',result['plant']['correct_subset'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
