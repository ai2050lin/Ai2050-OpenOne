from p4612_score import *
def run():
    check_write(B,1<<22)
    u=read(B/'alias.json');d=valid('freeze1');x=np.load(d/'scores.npy')
    ii=read(d/'check.json')['pairs'];assert ii==read(B/'alias1/check.json')['pairs']
    doc=read(A/'panel.json');meta=[doc['pairs'][i]for i in ii]
    fam=np.array([r['family']for r in meta]);lab=np.array([r['new']for r in meta])
    v=cd(x,lab[:,None,None,None]).mean(-2)
    contrast=v[1::2]-v[2::2]
    names=['dynamic','fixed','opposite','delta']
    ans={}
    for name,mask in [('all',np.ones(len(ii),bool)),('eligible',np.array(u['ok'])),('matched',np.array(u['ok'])&u['same'])]:
        def infer(t):return stat(t[mask],fam[mask])
        vals={k:infer(contrast[i,:,:,1]) for i,k in enumerate(names)}
        vals['increment']=infer(contrast[0,:,:,1]-contrast[1,:,:,1])
        vals['reversal']=infer(contrast[0,:,:,1]-contrast[2,:,:,1])
        vals['C']=infer(contrast[:,:,:,0].transpose(1,0,2))
        ans[name]=vals
    write(B/'direction.json',ans)
    for k,v in ans['eligible'].items():print(k,v)
if __name__=='__main__':run()
