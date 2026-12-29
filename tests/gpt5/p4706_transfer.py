"""Post hoc stress test of instance-level and relation-held-out pointing. No response labels are used for scoring the selector."""
from p4706_selector import *
def run_transfer(tag):
    doc=read(R/f'{tag}.json')
    allrows=doc['train']+doc['rows']
    olddoc=read(prev04/f'{tag}.json')
    oldtest=olddoc['rows'][1024:]
    ids=np.array([x['index']for x in doc['train']])
    relation=np.array([v['frame']>>4 for v in allrows+oldtest])
    train=signs(doc['train'])
    ground=signs(doc['rows']+oldtest)
    oldPred=np.load(R/f'{tag}_selector.npz')
    assert np.array_equal(train[::2],-train[1::2])
    # Use the cue and two physical labels for validation only.
    for row,ans in zip(allrows+oldtest,np.r_[train,ground]):
        labels=[row['ids'][lo-4]for lo in sorted([row['lo'],row['reflo']])]
        assert labels.index(row['ids'][-11])==int(ans<0)
    out={};values={}
    for k in (0,8,14):
        gram=np.load(R/tag[0]/f'g{k}.npy',mmap_mode='r')
        x=gram[5:11].mean(0,dtype=float)
        other=np.load(prev04/tag[0]/f'gram{k}.npy',mmap_mode='r')
        x=np.c_[x,np.mean(other[5:11,ids,1024:],axis=0,dtype=float)]
        # Old heldout layout parity is the counterbalance test.
        assert x.shape==(512,2048)
        tab={}
        for what,m in [('single',x),('paired',pair(x))]:
            for source in [None,0,1]:
                if source is None:
                    fit=np.arange(512);test=np.arange(1536)
                else:
                    fit=np.flatnonzero(relation[:512]==source);test=np.flatnonzero(relation[512:]!=source)
                g=m[fit];tr=g[:,fit];te=g[:,512+test]
                norm=max(tr.trace()/len(fit),1e-5)
                tr=tr/norm;te=te/norm
                y=train[fit]
                pred=np.zeros(1536)
                # Ridge with intercept. No sorting by target label, no within-test centering.
                a=tr.mean(1,keepdims=True);tr=tr-a;te=te-a
                tr-=tr.mean(0);te-=te.mean(0)
                pred[test]=np.linalg.solve(tr+.05*np.eye(len(y)),y)@te
                direct=np.sign(np.where(abs(pred)<1e-8,0,pred))
                if what=='paired'and source is None:
                    assert np.array_equal(direct,np.r_[oldPred['new'+str(k)],oldPred['old'+str(k)]])
                name=what+str(source)
                values[name+str(k)]=pred
                oldrev=np.array([v['frame'] not in frames for v in oldtest])
                masks={'new':test[test<512],'old':test[test>=512],'old_rev':np.intersect1d(test,np.flatnonzero(oldrev)+512)}
                tab[name]={s:sign_accuracy(direct[i],ground[i])for s,i in masks.items()}
                tab[name]['n']=len(masks['new'])
        out[str(k)]=tab
        print(tag,k,[(m,round(q['new'][0],3),round(q['old_rev'][0],3))for m,q in tab.items()])
    write(R/f'{tag}_transfer.json',out)
    np.savez(R/f'{tag}_transfer.npz',**values)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run_transfer(tag)
