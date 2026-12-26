"""Causal prefix control and case readout, no new model calls."""
from p4651_audit import *
def part(tag):
    p=L/tag
    D=np.load(p/'partgrad.npz')
    a=read(L/('qwen.json' if tag.startswith('q') else 'glm.json'))[64:]
    for v in a:
        x,y=[v['rows'][k]for k in [0,3]]
        assert x['ids'][:x['end']]==y['ids'][:y['end']]
    assert np.array_equal(D['attention'][:,0,:2],D['attention'][:,3,:2])
    assert np.array_equal(D['v'][:,0],D['v'][:,3])
    z=D['z'].sum(2)
    assert norm(z[:,0]).min()>1e-10 and norm(z[:,3]).min()>1e-10
    e=cosine(z[:,0],z[:,3]);w=D['wgram'];wc=w[:,0,3]/np.sqrt(w[:,0,0]*w[:,3,3])
    assert np.allclose(e,D['gram'].reshape(25,4,4,4,4)[:,0,:,3,:].sum((1,2))/(norm(z[:,0])*norm(z[:,3])),atol=1e-5)
    steps=np.load(p/'partsteps.npz');target=steps['targets']
    y=np.load(p/'partscores.npz')['scores'].astype('d')
    win=y.argmax(-1)
    assert a[0]['item']=='P4440-0-1'
    assert (win[0][:,[0,1,2,5]]==np.array([v['gold']for v in a])[:,None]).all()
    out=dict(e=e.tolist(),w=wc.tolist(),aZero=True,items=[v['item']for v in a])
    out['watermelon']={}
    for j,key in enumerate(steps['names']):
        val=f(y[j],target)-f(y[0],target)
        out['watermelon'][key]=dict(winners=win[j,0].tolist(),shift=val[0].tolist())
        if key in ['base','E1','joint','eqJ']:
            print(key,win[j,0],val[0].round(3))
    write(L/(tag+'_prefix.json'),out)
    print('E W cos mean / first',e.mean(),wc.mean(),e[0],wc[0])
if __name__=='__main__':part(sys.argv[1])
