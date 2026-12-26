from p4641_path import *
def main():
    check_write(Z,1<<25)
    tape=np.load(valid41('probe1')/'tape.npz')
    yy=np.stack([np.load(valid41('step'+str(j))/'step.npz')['y']for j in [1,2,3]])
    steps=yy.argmax(3)
    b=tape['old'].argmax(2);q=tape['q'].argmax(2)
    covered=np.array([z['ok7']for z in read(M/'guard.json')['cases']])
    pp=read(Z/'probe1/info.json')['panel']
    def events(ans):
        e=ans[:,:,4:]!=b[:,4:]
        first=np.where(e.any(0),2+e.argmax(0),5)
        which=np.where((first==first.min(1,keepdims=True))&(first!=5),first,0)
        col=np.where(first<5,ans[(first-2).clip(0,2),np.arange(len(b))[:,None],np.arange(4,8)],-1)
        return first,which,col
    first,which,col=events(steps)
    rec={}
    for k,mask in [('seven',covered),('all',covered|~covered)]:
        ok=(b[:,4:]==q[:,4:])&mask[:,None];active=ok.all(1)
        true=ok&(first<5);dirs=active&true.any(1)
        val=dict(eligible=int(mask.sum()),early=int((~active&mask).sum()),late=int(dirs.sum()),atRisk=int(ok.sum()),events=int(true.sum()),pred={})
        for name in ['fixed','linear','quad','secant']:
            a,w,c=events(lead(tape[name]))
            correct=true&(a==first)
            val['pred'][name]=dict(victim=int((true&(a<5)).sum()),fp=int((ok&~true&(a<5)).sum()),exact=int(correct.sum()),color=int((correct&(col==c)).sum()),direction=int((dirs&(a.min(1)==first.min(1))).sum()),setExact=int((dirs&(w==which).all(1)).sum()))
        rec[k]=val
    # ten contrasts, separate drift in differing templates, calibration vs held protection
    rec['first']=first.tolist();rec['newClass']=col.tolist()
    rec['quarterChanged']=(q[:,4:]!=b[:,4:]).tolist()
    rec['quarterMargin']=np.diff(np.sort(tape['q'][:,4:],axis=2)[:,:,-2:],axis=2).squeeze(2).tolist()
    write(Z/'victim.json',rec)
    print(rec['seven'])
if __name__=='__main__':main()
