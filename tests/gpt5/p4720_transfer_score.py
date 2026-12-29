"""Check the follow-up forecast in 55 pairwise margins."""
from p4720_transfer import *
def evaluate_holdout():
    old.verify(R/'seal.json')
    p=R/'test/l'
    for name in ['forecast','done']:
        for f,h in read(p/(name+'.json')).items():assert sha(p/f)==h
    assert max(read(p/'audit.json').values())<.005
    assert (p/'forecast.npz').stat().st_mtime_ns<(p/'test.npz').stat().st_mtime_ns
    m,doc=spec();assert m==read(R/'roster.json') and doc==read(R/'llama.json')
    ids2=[x['obj']for x in m['plants']]
    gen=np.array([x['genus']for x in m['plants']]);assert not set(gen)&set(g)
    ix,jx=np.array([[ids2.index(x)for x in e['ab']]for e in m['edges']]).T
    assert set(ids2).isdisjoint(ids)
    checkR=read(primary/'roster.json')['receivers']
    assert not set(sum(checkR[92:104],[]))&set(sum(checkR[:12]+checkR[80:92],[]))
    a=np.load(p/'test.npz');f=np.load(p/'forecast.npz')
    obs=within(pruned(a,0))
    methods=['pred0','pred8','pred14','length']
    def calc_score(y,hat):
        out={}
        for k,h in hat.items():
            out[k]=cluster_error(y,h,gen)
            for sub,flag in [('Gap',np.ones(len(ix),bool)),('Equal',np.array([not e['gap'][1]for e in m['edges']])),('Clean',np.array([e['clean']for e in m['edges']]))]:
                l,r=ix[flag],jx[flag]
                out[k+sub]=cluster_error(y[:,:,:,l]-y[:,:,:,r],h[:,:,:,l]-h[:,:,:,r],gen[l])
            if k=='pred14':
                yy=np.concatenate([y[:,:,:,ix],y[:,:,:,jx]],axis=3)
                pp=np.concatenate([h[:,:,:,ix],h[:,:,:,jx]],axis=3)
                out['matched']=cluster_error(yy,pp,np.tile(gen[ix],2))
                out['wrong']=cluster_error(yy,np.roll(pp,len(ix),axis=3),np.tile(gen[ix],2))
        out['beatLength']=out['pred14']-out['length']
        out['beatWord']=out['pred14']-out['pred0']
        out['beatWrong']=out['matched']-out['wrong']
        return {k:ci(x)for k,x in out.items()}
    scores=calc_score(obs,{k:within(f[k])for k in methods})
    i,j=np.triu_indices(11,1)
    def d(x):return (x[...,i]-x[...,j])/np.sqrt(11)
    def slope(x):return 2*d(x[...,1,:].astype(float)-x[...,0,:])
    z=within(slope(a['plant'])-slope(a['common'])[:,:,None,None])
    audit=calc_score(z,{k:d(within(f[k])) for k in methods})
    err=max(np.max(np.abs(np.array(scores[k])-v))for k,v in audit.items())
    assert err<1.e-6
    out=dict(scores=scores,nGenus=len(set(gen)),countEqual=sum(not e['gap'][1]for e in m['edges']),countClean=sum(e['clean'] for e in m['edges']),
        audit55=err,passed=all(scores[k][1]>0 for k in ['pred14','beatWord','beatWrong','beatLength','pred14Gap']))
    print(out)
    write(R/'result.json',out)
if __name__=='__main__':evaluate_holdout()
