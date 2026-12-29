"""Exploratory. With all natural frames, separate role, ordinal and lexical effects at the output."""
from p4701_gain import *
def analyze(tag):
    a=np.load(R/tag[0]/'arms.npz')
    x=center(a['base'].astype(float)).reshape(40,2,2,2,2,4,11)
    # Difference of the two cue levels, then Walsh transform over physical order and layout.
    d=x[:,:,:,:,0]-x[:,:,:,:,1]
    z=d.mean((2,3))
    ident=(d[:,:,:,0]-d[:,:,:,1]).mean(2)/2
    ordinal=(d[:,:,0,0]-d[:,:,0,1]-d[:,:,1,0]+d[:,:,1,1])/4
    other=(d[:,:,0]-d[:,:,1]).mean(2)/2
    vals={'cue':z,'object':ident,'ordinal':ordinal,'cueOrder':other}
    den=sq(d).mean((2,3))
    assert np.allclose(sum(map(sq,vals.values())),den)
    w=weights(40)
    def agg(u):return w@u.reshape(40,-1).sum(1)
    data={}
    for k,i in zip(('all','space','size'),([0,1],[0],[1])):
        data[k]={name:ci(agg(sq(v[:,i]))/agg(den[:,i])) for name,v in vals.items()}
    # Measure residual when changing which meaning is requested; not a truth score.
    data['all']['withoutFrame']=ci(agg(sq(ident-ident.mean((0,2),keepdims=True)))/agg(den))
    write(R/f'{tag}_roles.json',data)
    print(tag,'cue, object, ordinal, cueOrder, object after removal',np.round([v[0] for v in data['all'].values()],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
