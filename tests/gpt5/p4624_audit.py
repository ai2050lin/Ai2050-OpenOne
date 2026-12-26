from p4624_base import *
def main():
    check_write(Z,1<<24)
    for stage in ['capture1','cal1','probe1','edit1']:
        d=done(stage)
        for k,h in read(d/'plan.json')['code24'].items():assert sha(Z.parent.parent/k)==h,(stage,k)
    cfg=read(Z/'design.json')
    p=panel()
    data=np.load(done('probe1')/'probe.npz')
    assert len({u['family']for u in p})==len(set(cfg['ids']))==48
    assert read(Z/'locked.json')['time']<read(Z/'probe1/plan.json')['start']
    assert sha(Z/'selection.json')==read(Z/'edit1/check.json')['selection']
    assert (Z/'selection.json').stat().st_mtime<(Z/'edit1/plan.json').stat().st_mtime
    f=np.load(V/'predict1/forecast.npz');K=f['K'];A=f['angle']
    bnorm=np.load(V/'learn1/assoc.npz')['stats'][:,0]
    rows=0;viz=[];worst=0;replay=0
    for stage,doc in [('cal1','selection'),('edit1','outcome')]:
        g=np.load(Z/stage/'result.npz')
        y=g['y'].astype(float);ids=g['ids']
        assert ids.tolist()==(cfg['ids'][:16]if stage=='cal1'else cfg['ids'][16:])
        if stage=='edit1':
            old=data['y'][:,[0,3]].reshape(len(ids),8,13)
            replay=float(abs(y[:,0,:8]-old).max())
            assert replay<.002
        tab=read(Z/(doc+'.json'))
        def choice(x):
            return [int(t0[11:].argmax()+11 if j in range(12,16)else t0[:11].argmax()) for j,t0 in enumerate(x)]
        allcases=[]
        for i,z in enumerate(ids):
            assert cfg['rows'][16*z]['ext']in ids
            allcases.append(dict(id=int(z),names=p[z]['names'],old=choice(y[i,0]),arms=[]))
        for m,alpha in enumerate(g['alpha']):
            goals=damage=passed=both=0
            for i,z in enumerate(ids):
                bothpass=True
                old=allcases[i]['old']
                ypair=[]
                for r in range(2):
                    j=8+r;l=j^1
                    a,b=K[z,j,j],K[z,l,l]
                    rho=K[z,j,l]/np.sqrt(a*b)
                    w=np.array([1/np.sqrt(a),-alpha*rho/np.sqrt(b)])
                    w*=.8/np.sqrt(1+(alpha**2-2*alpha)*rho**2)
                    norm=np.sqrt(bnorm[z]**2+.64+2*w@A[z,[j,l]])
                    worst=max(worst,float(np.max(np.abs(g['norms'][i,m,r]-[.8,norm,rho]))))
                    xx=choice(y[i,1+2*m+r])
                    target=[j for j in range(8)if j%2==r]
                    hit=all(xx[j]==1 for j in target)
                    loss=sum(xx[j]!=old[j] for j in range(20)if j not in target)
                    passed+=hit and not loss
                    bothpass=bothpass and hit and not loss
                    damage+=loss;goals+=hit
                    ypair.append(dict(colors=xx,loss=loss))
                    rows+=20
                both+=bothpass
                allcases[i]['arms'].append(ypair)
            assert [goals,damage,passed,both]==[tab[str(alpha)][k]for k in ['goals','harm','full','both']]
        if stage=='edit1':viz=allcases
    assert worst<.002,worst
    out=dict(rows=rows,norm=worst,replay=replay,first=int(data['ids'][0]))
    print(out)
    write(Z/'audit.json',out);write(Z/'viewdata.json',viz)
if __name__=='__main__':main()