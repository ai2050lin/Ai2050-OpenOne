from p4607_train import *
def decomp(tag):
    ld=ok7(tag);p=jsonread(ld.parent/'offline_plan.json')['design']
    sd=V7/p['seed']/'local';check(sd/'index.json',p['source'])
    z=design6()[1];s=np.load(ld/'trace.npz');H=np.load(sd/'H.npy')
    rows=[];detail={};report={}
    for k,j,l in jobs7():
        sub=take7(j)[:64];idx=indices7(sub);tr=z[sub]
        a=np.load(ld/(l+'_H.npy'),mmap_mode='r')[:640,:640].astype(float)
        b0=H[np.ix_(idx,idx)]
        v=np.stack([fc(s[l+str(t0)+'_start'][:64],tr)for t0 in [0,1]])
        cells=[]
        for h in [b0,a]:
            M=np.einsum('tik,ikjl,tjl->tij',v,h.reshape(64,10,64,10),v,optimize=True)
            cells.append(np.stack([norm7(m)[0]for m in M]))
        C=np.stack(cells)
        assert max(abs(C[it,it]-s[l+str(it)+'_C']).max()for it in range(2))<.001
        g=C[:,:,np.arange(32),np.arange(32)+32]
        dh=.5*((g[1,0]-g[0,0])+(g[1,1]-g[0,1]))
        dr=.5*((g[0,1]-g[0,0])+(g[1,1]-g[1,0]))
        inter=g[1,1]-g[1,0]-g[0,1]+g[0,0]
        vals=np.stack([g[0,0],g[1,0],g[0,1],g[1,1],dh,dr,inter],-1)
        assert abs(g[1,1]-g[0,0]-dh-dr).max()<1e-8
        detail[l]=vals
    for name,k0,k1 in [('XY','XY','YX'),('UV','UV','VU'),('two','dXY','dYX')]:
        def pair(j):
            mask=mask7(k0,0)[:,None]
            x,y=detail[k0+str(j)],detail[k1+str(j)]
            return np.stack([np.where(mask,x,y),np.where(mask,y,x)])
        p=np.stack([pair(j)for j in range(2)],axis=1)
        gap=p[0]-p[1]
        r=dict(early=p[0].mean((0,1)).tolist(),waiting=p[1].mean((0,1)).tolist(),
               difference=gap.mean((0,1)).tolist(),nMoreSeparated=int((gap[:,:,3]<0).sum()),
               bySide=gap.mean(1).tolist())
        print(name,'early waiting diff',np.round([r['early'],r['waiting'],r['difference']],4),r['nMoreSeparated'])
        report[name]=r
    save(V7/(tag+'_decomp.json'),dict(cols=['00','10','01','11','kernel','competition','interaction'],summary=report))
    np.savez(V7/(tag+'_pairs.npz'),**detail)
if __name__=='__main__':decomp(sys.argv[1])
