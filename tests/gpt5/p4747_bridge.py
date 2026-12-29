"""Exploratory signed vectors. Unlike changes of MSE these can separate gain from cancellation."""
from p4747_score import *
def summarize_delta(ref,x,g):
    r=ref[g];v=x[g];den=np.sum(r*r)
    return [float(np.sum(r*v)/den),float(np.sqrt(np.sum(v*v)/den)),
            float(np.sum(r*v)/np.sqrt(den*np.sum(v*v))),float(1-np.sum((r-v)**2)/den)]
def bridge(tag):
    d=R/tag;a=np.load(d/'chain.npz')
    y=center(a['logits'][:,:,:11].astype('float64'))
    g=y[0]-y[16]
    raw=np.load(d/'computed.npz');e=raw['errors'];items=read(prev/'groups.json')
    sets=dict(main=np.ones(N,bool),plant=np.array([v[0]['domain']=='plant'for v in items[:384]]).repeat(8),
              clean=raw['mask'],qualified=np.all(raw['lab'].reshape(-1,8)==raw['winners'][0].reshape(-1,8),axis=1).repeat(8))
    sets['daily']=~sets['plant']
    # X−Z on each recipient. Remainder is the difference-in-differences in centered score vectors.
    path={'real':y[18]-y[16],'forcedMean':y[17]-y[16],'X_total':y[19]-y[16],
          'Z_total':y[20]-y[16],'viaX_onZ':y[19]-y[20],'viaX_onX':y[3]-y[4],
          'viaL_onZ':y[22]-y[20],'viaT_onZ':y[21]-y[20],'mix_onZ':y[19]-y[21]-y[22]+y[20],
          'interaction':(y[19]-y[20])-(y[3]-y[4])}
    values={}
    for k,f in sets.items():
        values[k]=dict(n=int(f.sum()),vectors={n:summarize_delta(g,z,f)for n,z in path.items()},
            restored=[float(1-e[j,f].sum()/e[16,f].sum())for j in range(17,24)],
            window=[float(1-e[j,f].sum()/e[1,f].sum())for j in range(3,8)])
    write(R/f'{tag}_bridge.json',values)
    print(tag,'freeZ relative skill',np.round(values['main']['restored'],4),'path',np.round(values['main']['vectors']['viaX_onZ'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:bridge(tag)
