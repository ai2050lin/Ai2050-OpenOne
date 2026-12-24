"""Rebuild batch counts from original ordering. Apply after score.py, also safe to repeat."""
from p4606_eval import *
def correct(tag):
    d=ok6(tag);sel,pairs,z,ix,_,_=ids5()
    raw=np.load(d/'scores.npz');old=jsonread(V6/'batch.json')
    pre=np.load(SR/'scores.npz')['right0'][:32].argmax(-1)
    ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    def outcome(c,j):return raw[c+str(j)][:512].reshape(32,16,11).argmax(-1)
    def stats(a):
        return dict(count=a.sum(0).tolist(),lost=int((a[:,1]&~a[:,2]).sum()),
           kept=int((a[:,1]&a[:,2]).sum()),new=int((a[:,2]&~a[:,1]).sum()))
    diff=[0,0]
    for k in ['XY','YX']:
        for flag,ch in zip(['first','second'],k):
            goal=[];bad=[]
            for j in [0,1]:
                target0=[6*j+u for u in [0,1,3,4]]+[12+2*j,13+2*j]
                safe=np.setdiff1d(np.arange(16),target0)
                y=np.stack([pre,outcome(k+'_mid',j),outcome(k,j)])
                for i in range(32):
                    if ('XY'[(i//2)%2])!=ch:continue
                    goal.append(y[:,i][:,target0]==z[i])
                    bad.append(y[:,i][:,safe]!=ref[i,safe])
                    if k=='XY':
                        for u,cols in enumerate([target0,safe]):
                            diff[u]+=int(np.sum(outcome('XY',j)[i,cols]!=outcome('YX',j)[i,cols]))
            a=np.stack(goal).transpose(0,2,1)
            record=old[k][flag]
            assert stats(a.reshape(-1,3))==record['goal'] and stats(a[:,1:].reshape(-1,3))==record['held']
            assert np.sum(bad,axis=(0,2)).tolist()==record['bad']
            record['teacher']=stats(a[:,0])
            print(k,flag,record['teacher'])
    assert diff==[old['change']['target'],old['change']['damage']]
    save(V6/'batch.json',old)
    h=jsonread(V6/'train1/local/progress.json');pts=np.load(V6/'train1/local/points.npz')
    flips=0;gap=1e5
    for k,j in labels6():
        if k=='scaled':continue
        sub=split6(j)[2];idx=(np.arange(32)[:,None]*16+tp).ravel()[sub]
        u=raw[k+str(j)][idx]
        other=pts[f"{1 if k.endswith('_mid')else 3}_{k.split('_')[0]}{j}_end"][sub]
        flips+=int((u.argmax(-1)!=other.argmax(-1)).sum())
        gap=min(gap,float(np.diff(np.sort(u)[:,-2:],axis=1).min()))
    print('replay flips',flips,gap)
    save(V6/'batch_audit.json',dict(teacherAxis='time restored after combining masks separately',replayFlips=flips,minGap=gap))
if __name__=='__main__':correct(sys.argv[1])
