"""Second implementation in pairwise candidate-margin coordinates, row and prefix checks."""
from p4730_score import *
def verify(tag):
    doc=read(R/f'{tag}.json');d=R/tag
    inp=doc['rows'];eq=np.array(doc['eq']);idx=np.array(doc['idx'])
    a=read(d/'stats.json');pred=np.load(d/'forecast.npz')
    for i in eq:
        u,v=inp[idx[i]],inp[idx[i^1]]
        assert u['lo']==v['lo'] and u['end']==v['end']
        assert u['ids'][:u['lo']]==v['ids'][:v['lo']] and u['ids'][u['end']:]==v['ids'][v['end']:]
    f=np.load(d/'axes.npy')
    assert abs(f[0]-f[1]-f[2]).max()<1e-9
    assert abs(np.linalg.norm(f[[0,3,4]],axis=-1)/np.load(prev29/f'{tag}_W.npz')['L']-1).max()<1e-6
    logs=(d/'progress.log').read_text('utf8').splitlines()
    assert next(j for j,t in enumerate(logs)if 'sealed before' in t)<next(j for j,t in enumerate(logs)if t.split()[2]=='B14')
    assert read(d/'forecast_hash.json')['sha']==sha(d/'forecast.npz')
    u,v=np.triu_indices(15,1)
    def margins(y):return y[...,u]-y[...,v]
    def arm(m):
        raw=np.load(d/(m+'.npy'),mmap_mode='r')[-1]
        num=len(raw)//2
        return np.stack([margins(.5*(raw[j:j+8:2].astype(float)-raw[j+1:j+9:2].astype(float)).transpose(1,0,2)[...,words]) for j in (1,num+1)])
    x=arm('own')
    gap=(x[0,::2]-x[0,1::2])/2
    y=gap.reshape(N,2,2,4,105)[fresh,:,1]
    err=[]
    for k in pred.files:
        z=margins(pred[k][fresh,:,1])
        err.append(abs(1-((y-z)**2).sum()/(y*y).sum()-a['forecast']['main'][k][0]))
    def ratio(x,y):return float((x*y).sum()/(y*y).sum())
    raw=np.load(d/'own.npy',mmap_mode='r')[-1]
    rem=margins(.5*(raw[17:25:2].astype(float)-raw[18:26:2].astype(float)).transpose(1,0,2)[...,words])
    err.extend([abs(ratio(rem,x[0])-a['overall']['all_netR'][0]),abs(ratio((rem[::2]-rem[1::2])*.5,gap)-a['overall']['gap_netR'][0])])
    both=arm('name')
    # Order by question cache first, then name source, then receiver state.
    a0,a1,b0,b1=x[0,eq[::2]],x[1,eq[::2]],both[0,::2],both[1,::2]
    c0,c1,d0,d1=both[1,1::2],both[0,1::2],x[1,eq[1::2]],x[0,eq[1::2]]
    z=(a0-d1)/2
    o=a['factorial']['X']
    for name,e in [('S',a0-a1+b0-b1+c0-c1+d0-d1),('N',a0+a1-b0-b1+c0+c1-d0-d1),('T',a0+a1+b0+b1-c0-c1-d0-d1),('SNT',a0-a1-b0+b1-c0+c1+d0-d1)]:
        err.append(abs(ratio(e/8,z)-o[name][0]))
    assert max(err)<1e-8,max(err)
    assert np.isfinite(np.load(d/'base.npy')).all()
    # Preselected first new equal-length example. Joint arms report paired color margins.
    assert 10 in eq
    def value(m,swap,row,kind=0):
        t=np.load(d/(m+'.npy'),mmap_mode='r')[-1]
        i=swap*(len(t)//2)+1+kind*8
        r=row if m=='own'else np.where(eq==row)[0][0]
        y=t[[i,i+1],r].astype(float)
        # white vs yellow
        return dict(logits=y[:,[9,10]].tolist(),odd=float((y[0,9]-y[0,10]-y[1,9]+y[1,10])*.5))
    sample={}
    for j in range(8):
        s0,n,q=j&1,(j>>1)&1,j>>2
        sample[str(j)]={k:value('name'if n!=q else 'own',s0^q,10+q,i)for i,k in enumerate(('X','E','R'))}
    for k in ('K','V'):sample[k]=value(k,0,10)
    write(d/'check.json',dict(maxerr=max(err),sample=sample,positions=[len(inp[idx[i]]['ids'])-1 for i in (10,11)],base=np.load(d/'base.npy')[idx[10:12],:11].tolist()))
    print(tag,'check',max(err),'X/ER',[round(sample['0'][k]['odd'],6)for k in 'XER'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:verify(tag)
