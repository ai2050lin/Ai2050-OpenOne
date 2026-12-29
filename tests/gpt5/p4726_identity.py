"""Robustness checks, exploratory only. Same physical probes across contexts include random."""
from p4726_score import *
def identity(tag):
    d=R/tag;rows=[read(R/f'{k}.json')['rows']for k in MODELS]
    def clean(i):
        names=lambda form:set(re.findall('[a-z]+',' '.join(u[form].lower()for u in pairs[i]['pair'])))
        if names('n')&names('alias'):return False
        for x in rows:
            ids=lambda j:set(x[j]['ids'][x[j]['lo']:x[j]['end']])
            if (ids(i*16)|ids(i*16+4))&(ids(i*16+8)|ids(i*16+12)):return False
        return True
    z=reshape(np.load(d/'stages.npy')[-1,0].astype(float))
    v=center(np.take(z[1:11:2]-z[2:11:2],words,axis=-1))*.5
    # v direction, pair, name, side, frame, task, word
    delta=(v[:,:,:,0]-v[:,:,:,1])*.5
    res={}
    for group,ids in [('within',groups['within']),('strict',np.array([i for i in groups['within']if clean(i)])),('new',groups['new'])]:
        w=weights(len(ids))
        out={}
        def calc(a):
            # cosine on pooled response residuals; average per-pair separately
            u=a[:,:,0].swapaxes(0,1).reshape(len(ids),-1)
            v=a[:,:,1].swapaxes(0,1).reshape(len(ids),-1)
            dot=lambda x,y:(x*y).sum(-1)
            vec=np.stack([dot(u,v),dot(u,u),dot(v,v)],-1)
            cos=lambda w:w[...,0]/np.sqrt(w[...,1]*w[...,2])
            return cos(vec.sum(0)),cos(w@vec),cos(vec).mean()
        zs=[]
        for name,ix in [('joint',slice(0,2)),('flower',slice(2,4)),('random',slice(4,5))]:
            val,boot,avg=calc(delta[ix][:,ids]);zs.append((val,boot))
            out[name]=dict(alignment=bounds(val,boot,9),pairMean=avg)
        out['vsRandom']=bounds(zs[0][0]-zs[-1][0],zs[0][1]-zs[-1][1],3)
        # Random is a single direction. Do not equate magnitude with functional rescue.
        out['n']=len(ids)
        out['ids']=ids
        res[group]=out
    write(d/'identity.json',serialize(res))
    print(tag,[(g,t['n'],np.round([t[k]['alignment'][0]for k in ['joint','flower','random']],3),np.round(t['vsRandom'],3))for g,t in res.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:identity(tag)
