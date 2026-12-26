from p4632_integral import interval, D, done32, np, src, read, write, sha, check_write,ROOT
def main():
    check_write(D,1<<30)
    f=done32('repeat1');p=done32('path1');t=done32('tail1');q=done32('jet1')
    for k in [f,p]:
        plan=read(k/'plan.json')
        assert all(sha(D.parent.parent/file)==h for file,h in plan['scripts'].items())
        assert not any(abs(x)>=1 for x in read(k/'meta.json')['nodes'])
    assert read(p/'meta.json')['ix']+read(f/'meta.json')['ix']==read(q/'meta.json')['ix']
    m=np.concatenate([np.load(z/'moment.npy')for z in (p,f)],axis=1).astype(float)
    y=np.concatenate([np.load(z/'scores.npy')for z in (p,f)],axis=1).astype(float)
    v=np.load(t/'scores.npy').astype(float)
    assert abs(v[-1]-y[-1]).max()<.002
    pp=read(q/'pick.json')
    out={}
    for tag,sl,n in [('dual',slice(11),2),('protect',slice(11),2),('order',slice(11,13),1),('type',slice(13,15),1)]:
        rows=[i for i,pair in enumerate(pp) if pair['panel']==tag]
        def errors(z):
            z=z.reshape(len(z),-1,2,15)[:,rows,:,sl]
            a=z-z[-1]
            return (a[:,:,0]-a[:,:,1]).var(-1).reshape(len(z),-1,n).mean(2)
        e=errors(y);b=errors(v)
        obs=[]
        for i in range(2):
            a=m[i,rows].reshape(-1,n,m.shape[-1]).mean(1)
            c,r,d,s=a[:,:4].T
            z=dict(C=interval(c-r,c),D=interval(d-s,d),rms=interval(e[i],np.ones(len(c)),root=True),vs_first=interval(b[6]-e[i],b[6]),vs_local=interval(b[8]-e[i],b[8]),individual_better=int(sum(b[6]>e[i])),sources={})
            for j,name in enumerate(src):
                energy,dot,ab=a[:,4+3*j:7+3*j].T
                z['sources'][name]=dict(projection=interval(dot,c),remove=interval(ab-r,c))
            obs.append(z)
        print(tag,'C1',round(obs[0]['C'][0],4),*[np.round(z[k],5).tolist() for k in ['C','D','rms','vs_first']],z['individual_better'])
        out[tag]=obs
    assert abs(out['dual'][1]['C'][0]-read(D/'integral.json')['1']['C'][0])<1e-7
    write(D/'compare.json',out)
if __name__=='__main__':main()
