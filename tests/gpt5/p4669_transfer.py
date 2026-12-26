"""Validation on questions with both candidate words before the instruction."""
from p4669_eval import *
from p4669_check import color_pairs
def check_tail(tag):
    path=B/(tag[0]+'x')
    for key,h in read(path/'done.json').items():assert sha(path/key)==h
    prompts=read(B/(tag+'_tail.json'))
    sel=np.array([v['i']for v in prompts[::4]])
    assert len(np.unique(sel))==len(sel)
    raw=np.load(path/'scores.npz')
    report=dict(audit=read(path/'audit.json'))
    def align(scores):
        v=np.zeros((n,1,2,2,17))
        v[sel,0]=scores.reshape(-1,2,2,17)
        return v
    for k in [20,28,34,39]:
        main=np.load(B/tag[0]/f'gradient{k}.npy').reshape(n,2,2,2,-1)
        g=np.load(path/f'gradient{k}.npy').reshape(len(sel),2,2,-1)
        main[sel,1]=g
        pred,_=classify(main)
        record={j:v for j,v in pred.items() if not j.endswith('4')}
        report[k]=record
        if k==39:continue
        actual,swapped,neutral,group=[align(v) for v in raw[str(k)]]
        record['facts']={name:color_pairs(actual,name,masks[name]) for name in ['plant2','food0']}
        y=focus(split(actual[plant]))
        swap=focus(split(swapped[plant]))
        record['state']=project((y-swap)*.5,y)
        loss=split(actual[plant]-neutral[plant])
        record['recovery']=project(split(group[plant]-neutral[plant]),loss)
        record['mid']=project(focus(split(neutral[plant])),y)
        record['magnitude']=rms(y)
    write(B/(tag+'_transfer.json'),report)
if __name__=='__main__':
    check_write(B,1<<25)
    for tag in sys.argv[1:]:check_tail(tag)
