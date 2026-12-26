from p4622_base import *
def stat(delta):return ci(delta.reshape(51,-1).mean(1),test)
def main():
    check_write(U,1<<24)
    d=valid('bind1');a=np.load(d/'learn.npz')
    raw=a['named'].astype(float)
    names=(raw[...,0]-raw[...,1]).reshape(51,3,2,4)
    v=a['score'][...,:11].astype(float)
    before=v[:,:,8:12];after=v[:,:,12:].reshape(51,3,2,2,4,11)
    labs=['none','true','swap']
    report={};out={}
    for j,key in enumerate(('train','test')):
        y=names[:,:,j]
        tab=report[key]={}
        for m,k in enumerate(labs):
            tab[k]=dict(hit=count(y[:,m]>0),both=count((y[:,m]>0).all(1)),margin=stat(y[:,m]),by=[count(y[:,m,i:i+2]>0)for i in (0,2)])
        tab['plus']=stat(y[:,1]-y[:,0]);tab['minus']=stat(y[:,0]-y[:,2])
    print('association',report)
    old=g[test];gram=a['gram']
    report['assocNorm']=gram[:,0,0,0].mean()
    for c,key in enumerate(['main','purple']):
        target=new[test]if not c else np.full(51,7)
        s0=np.broadcast_to(before[:,:,None],after[:,:,c].shape)
        s1=after[:,:,c]
        def diff(x):
            return (np.take_along_axis(x,target[:,None,None,None,None],axis=-1)-np.take_along_axis(x,old[:,None,None,None,None],axis=-1))[...,0]
        def yes(x):return (x.argmax(-1)==target[:,None,None,None])*1.
        def orient(x):return np.stack([x[:,:,0],x[:,:,1,:][...,[1,0,3,2]]],2)
        margin=orient(diff(s1)-diff(s0))
        hit=orient(yes(s1));initial=orient(yes(s0))
        gain=hit-initial
        dm=margin[...,2]-margin[...,3];dh=gain[...,2]-gain[...,3]
        info=report[key]={}
        for m,k in enumerate(labs):
            y=hit[:,m];b=initial[:,m];src=margin[:,m]
            ints=gram[:,c,:,2];n=gram[:,c,:,1]
            tot=np.sqrt(n*n+(gram[:,c,:,0]**2+2*[0,1,-1][m]*ints if m else 0))
            info[k]=dict(teach=count(y[...,0]>0),latinWrong=count(y[...,1]>0),real=count(y[...,2]>0),wrong=count(y[...,3]>0),
               before=[count(b[...,j]>0)for j in range(4)],transfer=stat(dm[:,m]),hitGain=stat(dh[:,m]),
               shared=stat(src[...,2:].mean(-1)),norm=tot.mean(),twoPositive=count((dm[:,m]>0).all(-1)),
               colorPass=count(((y[...,0]>0)&(y[...,2]>0)&(y[...,1]==0)&(y[...,3]==0)).all(-1)))
        for m,j in [(1,0),(1,2)]:
            info['vs'+labs[j]]=dict(margin=stat(dm[:,m]-dm[:,j]),hits=stat(dh[:,m]-dh[:,j]),teacher=stat(hit[:,m,:,0]-hit[:,j,:,0]),
                common=stat((margin[:,m,:,-2:]-margin[:,j,:,-2:]).mean(-1)))
        info['cos']=stat(gram[:,c,:,2]/(gram[:,c,:,0]*gram[:,c,:,1]))
        print(key,[(k,info[k]['teach'],info[k]['real'],info[k]['wrong'])for k in labs],info['vsnone'],info['vsswap'])
        out[key+'_margin']=margin;out[key+'_hits']=hit;out[key+'_before']=initial
    np.savez(U/'transfer.npz',names=names,**out)
    write(U/'transfer.json',report)
if __name__=='__main__':main()
