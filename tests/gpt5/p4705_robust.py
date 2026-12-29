"""Post-hoc sensitivity of the wrong-prompt comparison to overlap of adjacent groups."""
from p4705_score import *
def robust(t):
    f=R/t[0]
    data=dict(np.load(f/'test.npz'))
    z=derivative(data,'S');w=derivative(data,'W')
    d=center(data['goal'])-center(data['base'])
    weights=np.vstack([np.ones(16),np.random.default_rng(470501).multinomial(16,np.ones(16)/16,4000)])
    results={}
    for offset in [0,1]:
        def agg(v):return weights@v.reshape(32,-1)[offset::2].sum(1)
        results[str(offset)]=ci(agg(dot(z-w,d))/agg(sq(d)))
    # Per-dose contrasts are centred, and the two h separately paired.
    p=derivative(data,'S',2)
    u=derivative(data,'U',2)
    results['largeSU']=ratio(dot(p-u,d),sq(d))
    results['effectPower']=ratio(sq(z),sq(w))
    print(t,results)
    write(R/f'{t}_robust.json',results)
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:robust(t)
