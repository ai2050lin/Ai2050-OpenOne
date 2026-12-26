from p4622_base import *
def main():
    check_write(U,1<<24)
    phases=['bank1','drift1','predict1','test1','bind1','scale1','cross1']
    for tag in phases:
        d=valid(tag)
        for k,h in read(d/'plan.json')['code22'].items():
            assert sha(U.parent.parent/k)==h or sha(U/(h+'.txt'))==h,k
    r=read(U/'assessment.json');u=read(U/'repeat.json')
    assert read(U/'cross-lock.json')['time']<(U/'test1/progress.log').read_text().splitlines()[-1][:19]
    for a,tab in [(np.load(U/'test1/test.npz'),r),(np.load(U/'cross1/cross.npz'),u)]:
        n=a['ids'].shape[1]
        for m,arm in enumerate(['base','protected']):
            wins=np.zeros((51,2),bool);outside=learn=0
            for z,j in np.ndindex(51,2):
                b=a['base'][a['ids'][z]]
                y=a['score'][z,j,36*m:36*m+36] if n==36 else a['score'][m,z,j]
                success=[];edit=[]
                for p in range(n):
                    leaf=p>=12 and n==36 and a['ids'][z,p]%12>=8
                    sl=slice(11,13) if leaf or 8<=p<12 else slice(11)
                    kept=b[p,sl].argmax()==y[p,sl].argmax()
                    if p in [j,j+2]:
                        kept=y[p,sl].argmax()==new[test[z]]
                        edit.append(kept)
                    if p>=12:outside+=int(not kept)
                    success.append(kept)
                learn+=int(all(edit));wins[z,j]=all(success)
            d0=tab[arm]
            assert [wins.sum(),outside,learn,test[wins.all(1)].tolist()]==[d0['total'],d0['external'],d0['learn'],d0['both']]
    a=np.load(U/'bind1/learn.npz')
    f=read(U/'transfer.json')
    for mode,name in enumerate(['none','true','swap']):
        for c,k in enumerate(['main','purple']):
            g0=f[k][name];hits=np.zeros(4,int)
            for z,j in np.ndindex(51,2):
                raw=a['score'][z,mode,12+c*8+j*4:16+c*8+j*4,:11]
                hits+=raw.argmax(-1)[np.arange(4)^j]==(new[test[z]] if c==0 else 7)
            assert hits.tolist()==[g0[q]for q in ('teach','latinWrong','real','wrong')]
    x=np.load(U/'contributions.npy')
    assert abs(x[:,0]-x[:,1:].sum(1)).max()<1e-6
    print('recount passed',phases)
    write(U/'audit.json',dict(verified=phases,local='204 x2',association='612',external=204*(12+24),drift=204*3))
if __name__=='__main__':main()
