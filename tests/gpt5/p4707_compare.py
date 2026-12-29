"""Exploratory frozen baseline comparison. No parameter fit or new model call."""
from p4707_score import *
def compare(tag):
    f=R/tag[0]
    pred=dict(np.load(f/'pred.npz'))
    y=effects(np.load(f/'dynamic.npz'))
    frames=np.array([r['frame']for i,r in enumerate(read(R/f'{tag}.json')['binary']) if not i&2])
    out={}
    for label in ['common','receiver','gainDelta','gain','input','joint']:
        for strip in [False,True]:
            def normed(x):
                a=x[:,ranges[label]].copy()
                if strip:
                    for frame in np.unique(frames):
                        mask=frames==frame
                        a[mask]-=a[mask].mean(0)
                return a
            val=normed(y)
            denom=total(sq(val-normed(pred['mean'])))
            scores={k:1-total(sq(val-normed(x)))/denom for k,x in pred.items()}
            u=out[label+('_individual'if strip else '')]={}
            for name in ['plain14','h14']:
                u[name]={k:ci(scores[name]-scores[k])for k in pred if k!=name}
                u[name]['r']=ci(scores[name])
            if label=='gainDelta':print(tag,label,strip,{k:np.round(u['plain14'][k],4).tolist()for k in ['r','h14','template','plain0']})
    write(R/(tag+'_compare.json'),out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:compare(tag)
