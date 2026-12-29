"""Cue regeneration and functional response. No choices based on winners."""
from p4712_score import *
def sources(tag):
    f=R/(tag[0]+'_cue')
    for name,d in read(f/'done.json').items():assert sha(f/name)==d
    assert read(f/'plan.json')['seal']==sha(R/'repair.json')
    assert max(read(f/'audit.json').values())<.005
    data=np.load(f/'sources.npz');ref=np.load(R/tag[0]/'arms.npz')
    trace=data['trace'].astype(float)
    assert trace.shape==(640,18,5,3)
    sel=data['sel'];assert (sel[np.arange(640)^4]==(sel^8)).all()
    def route(a,d=data):return cen(d[a+'H'].astype(float)-d[a+'V'].astype(float))
    def group(v):return v.reshape(TEST,-1).sum(-1)
    def geom(xy,x2,y2):
        tot=group(y2)
        return dict(proj=ci(group(xy),tot),R=ci(group(2*xy-x2),tot),
                    rel=ci(group(x2),tot),cos=float(xy.sum()/np.sqrt(x2.sum()*y2.sum())))
    K={};A={};parts=['early','mark','rest','all','I']
    x0=route('orig');d=route('swap')-x0
    for i,key in enumerate(parts):
        a,b,c=trace[:,6:,i,:].transpose(2,0,1)
        K[key]=geom(c,a*a,b*b)
        K[key]['layers']=(c.sum(0)/(b*b).sum(0)).tolist()
        K[key]['bygroup']=(group(c)/group(b*b)).tolist()
        if key=='I':v=route('all')-route('mark')-route('rest')+x0
        else:v=route(key)-x0
        A[key]=geom(v*d,v*v,d*d)
        A[key]['bygroup']=(group(v*d)/group(d*d)).tolist()
    for key in ['from8','from14','clamp']:
        v=route(key,ref)-x0
        A[key]=geom(v*d,v*v,d*d)
    for z in [K,A]:
        z['restMinusMark']=ci(np.array(z['rest']['bygroup'])-z['mark']['bygroup'])
        assert abs(z['mark']['proj'][0]+z['rest']['proj'][0]+z['I']['proj'][0]-z['all']['proj'][0])<.0001
    write(R/(tag+'_sources.json'),dict(K=K,A=A))
    print(tag,'proj/R')
    for x in [K,A]:
        print({k:np.round([v['proj'][0],v['R'][0]],4).tolist()for k,v in x.items()if 'proj'in v})
if __name__=='__main__':
    old.verify(R/'repair.json')
    for tag in sys.argv[1:] or MODELS:sources(tag)
