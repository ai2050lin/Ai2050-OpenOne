from p4607_verify import *
def cross():
    sel,pairs,z,ix,_,_=ids5()
    ref=np.load(G/'base.npy')[ix].argmax(-1).reshape(32,16)
    ext={}
    for stage in ['joint1','match1','floor1']:
        d=ok7(stage);stats=jsonread(V7/(stage+'_score.json'));r=np.load(d/'scores.npz')
        if stage=='joint1':
            scores={str(i)+'_'+k:v for i,h in enumerate(['XY','UV'])for k,v in stats[h]['results'].items()}
        elif stage=='match1':scores={k:q for v in stats.values()for k,q in v['orders'].items()}
        else:scores=stats['flat']
        for k,item in scores.items():
            counts=np.zeros(7,int);hits=[];bad=[];ex=[]
            for j in range(2):
                y=r[k+str(j)].argmax(-1).reshape(32,16)
                a=6*j;targets=[a,a+1,a+3,a+4,12+2*j,13+2*j];other=np.setdiff1d(np.arange(16),targets)
                t0=(y[:,targets]==z[:,None]);b0=(y[:,other]!=ref[:,other])
                hits.append(t0);bad.append(b0)
                counts[:4]+=[int(t0[:,0].sum()),int(t0.sum()),int(b0.sum()),int((t0.all(1)&~b0.any(1)).sum())]
                counts[5]+=int(t0[:,[3,5]].sum())
                counts[6]+=int(b0[:,np.isin(other,[2,5,8,11])].sum())
                ex.append([int(t0[4].sum()),int(b0[4].sum())])
            hits=np.stack(hits);bad=np.stack(bad)
            counts[4]=int((hits.all(2)&~bad.any(2)).all(0).sum())
            names=['teach','hit','damage','strict','pair','aliasHeld','leaf']
            assert counts[:5].tolist()==[item[l]for l in names[:5]]
            ext[stage+'_'+k]=dict(zip(names,counts.tolist()),example=ex)
        if stage=='joint1':
            for k in ['only','budget']:
                for j in '01':
                    assert np.array_equal(r['0_'+k+j],r['1_'+k+j])
    save(V7/'additional_audit.json',ext)
    print('verified',len(ext),'extra rows',len(ext)*64)
if __name__=='__main__':
    if len(sys.argv)==1:cross()
    else:
        for stage in ['joint1','floor1']:ok7(stage)
        final7()
