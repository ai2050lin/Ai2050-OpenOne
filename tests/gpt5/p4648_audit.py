"""Independent panel and forecast audit from native artifacts."""
from p4648_base import *
import re

def run():
    check_write(X,1<<24)
    for file,h in read(X/'seal.json').items():
        if 'model-' not in file:
            assert sha(ROOT/file)==h,file
    panel=read(X/'panel.json')
    rows=panel['rows']
    assert all(not rows[i]['train'] for g in panel['groups'] for i in g['vertices'])
    report={}
    end=''
    for tag in ['qwen','glm']:
        p=valid48(tag)
        truth=np.load(p/'test.npz')
        pred=np.load(p/'pred.npz')
        chords,tree=pred['chords'],pred['tree']
        e,f,ch=np.asarray(chords).T
        assert len({(x,y) for x,y in zip(e,f)})==len(chords) and np.all(e<f)
        old=verified45(tag[0]+'map1')
        idx=np.load(old/'index.npz')
        held={tuple(pair) for pair in idx['pairs'][idx['test']]}
        assert all((a,b) not in held and (b,a) not in held for a,b in zip(e,f))
        tr=set(rows[i]['family'] for i in idx['pairs'][idx['train'],0])
        assert not (tr & set(rows[i]['family'] for i in e))
        for a,b,z in np.r_[chords,tree]:
            assert z not in (a,b) and len(set(rows[i]['genus'] for i in [a,b,z]))==1
            v=[rows[i][tag] for i in [a,b,z]]
            for j in [1,2]:
                assert len({(u['s'],u['e'],tuple(u['ids'][j][:u['s']]),tuple(u['ids'][j][u['e']:])) for u in v})==1
        scores={}
        for tkey,arms in [('D',4),('E',2)]:
            assert truth[tkey].shape==(len(chords),2,arms,11)
            assert np.isfinite(truth[tkey]).all()
            y=truth[tkey].astype(float)
            effect=(y[:,0,1]-y[:,0,0]-y[:,1,1]+y[:,1,0])/2
            z=pred['zd'][f]-pred['zd'][e]
            fam=[rows[k]['family'] for k in e]
            # A variance over colors equals a centered squared norm divided by width.
            ratio0=1-cluster(fam,np.var(effect-z,axis=1)).mean()/cluster(fam,np.var(effect,axis=1)).mean()
            assert abs(read(X/(tag+'.json'))[tkey]['conditions']['zd']['gain'][0]-ratio0)<1e-10
            d=pred[tkey+'_h14']
            base=d[:,:2]
            u=d[:,3]-d[:,2]
            y1=base+np.stack([u,-u],axis=1)
            old_w=y[:,:,0].argmax(2); new_w=y[:,:,1].argmax(2)
            hit=((old_w!=new_w)&(base.argmax(2)==old_w)&(y1.argmax(2)==new_w)).sum()
            assert hit==read(X/(tag+'.json'))[tkey]['h14']['behavior']['hits']
            scores[tkey]=[float(ratio0),int(hit)]
        logs=(p/'progress.log').read_text('utf8').splitlines()
        ts=[v[:19] for v in logs]
        assert ts[0]>end and 'complete' in logs[-1]
        end=ts[-1]
        gap=np.diff(np.array(ts,dtype='datetime64[s]')).astype(int).max()
        assert gap<300
        report[tag]=dict(scores=scores,start=ts[0],end=end,logMaxGap=int(gap),
          peakMiB=max(float(re.search('peak=([.0-9]+)',l)[1]) for l in logs),
          sharedMiB=max(float(re.search('shared=([.0-9]+)',l)[1]) for l in logs))
    write(X/'audit.json',report)
    print(report)
if __name__=='__main__':
    run()

