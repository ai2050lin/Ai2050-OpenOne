from p4659_switch import *
@t.no_grad()
def collect():
    begin59()
    rows=read(home59/(s.tag+'.json'))
    x,last,_=tensors(rows)
    span=s.span(rows)
    for k in range(40):
        if k in (0,4,8):
            features=t.cat([s.pool(x,span)[:,None],select(x,last)],dim=1)
            np.save(s.out/f'h{k}.npy',arr(features))
        if k==13:prior=select(x,last)[:,2:]
        s.fwd(x,k,40)
        if k==13:
            np.save(s.out/'write.npy',arr(select(x,last)[:,2:]-prior))
            np.save(s.out/'in14.npy',arr(x))
        if k%3==0:s.log('screen B'+str(k),int((k+1)*2.4))
    y=arr(s.score(x,last)).reshape(2,-1,2,11)
    assert np.isfinite(y).all()
    np.save(s.out/'scores.npy',y)
    write(s.out/'errors.json',dict(nonfinite=int((~np.isfinite(y)).sum())))
    s.log('natural',99)
if __name__=='__main__':launch59(collect)
