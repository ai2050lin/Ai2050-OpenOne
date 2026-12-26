from p4633_score import *
def main():
    check_write(E,1<<30)
    for k in ['path1','tail1','joint1','ach1','names1','transfer1']:
        p=valid33(k);job=read(p/'plan.json')
        assert job['offline'] and job['seal']==sha(E/'seal.json')
        for name,h in job['scripts'].items():assert sha(E.parent.parent/name)==h
    assert (E/'path1/lock.json').stat().st_mtime<(E/'tail1/plan.json').stat().st_mtime
    assert (E/'ach1/lock.json').stat().st_mtime<(E/'ach1/y.npy').stat().st_mtime
    assert sha(E/'ach1/forecast.npy')==read(E/'ach1/lock.json')['forecast']
    v=read(E/'summary.json')['dual']
    y=np.load(E/'joint1/y.npy')[:,:132,:11].astype(float)
    p=np.load(E/'tail1/y.npy')[:,:132,:11].astype(float)
    b=np.load(D/'path1/scores.npy')[:,:,:11].astype(float)
    def err(a):
        d=a[0::2]-a[1::2]
        return float(np.mean(np.var(d,axis=1)))
    effect=np.sqrt(err(y[3]+y[0]-y[1]-y[2]))
    gain=1-err(p[1]-p[-1])/err(b[1]-b[-1])
    assert abs(effect-v['joint']['interaction'][0])<1e-7 and abs(gain-v['path']['GL3']['gain'][0])<1e-7
    aa=read(E/'ach.json')
    for name in ['ach1','transfer1']:
        h=np.load(E/name/'y.npy').astype(float)
        for j,k in enumerate(read(E/name/'audit.json')['arms']):
            for g,r in aa[name][k].items():
                z=h[j,int(g)*12:int(g)*12+12,:11]
                a=z[::2];b=z[1::2]
                assert abs((a[:,10]-a[:,9]-b[:,10]+b[:,9]).mean()/2-r['S'])<1e-6
                assert sum((a.argmax(1)==10)&(b.argmax(1)==9))==r['both']
    # check naming, repeated recipients and contrast direction
    z=np.load(E/'ach1/y.npy')[:,:,:11].reshape(-1,5,6,2,11)
    dup=float(np.max(abs(z[0,:4,:,0]-z[0,0,:,0])))
    assert dup<.002
    replay={}
    for k in ['ach1','transfer1','joint1','names1','tail1']:replay[k]=read(E/k/'audit.json')['replay']
    assert max(replay.values())<.002
    ix=read(E/'names1/design.json')['contrast']
    assert len(ix)==len({r['text']for r in ix})
    q=read(E/'identity.json')
    assert [q[tag]['n']for tag in ['010','011']]==[162,127]
    rec=dict(time=time.strftime('%F %T'),interaction=effect,gain=gain,repeat=dup,replays=replay,unique_names=len(ix))
    write(E/'audit.json',rec);print(rec)
if __name__=='__main__':main()