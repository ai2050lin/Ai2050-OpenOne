"""After scoring only. Test where removing the fitted interaction would change the actual winner."""
from p4694_score import *
def boundary(tag):
    doc,z,p,_=load(tag)
    y=center(z['base'])
    u=center(z['dynamic'])
    i,j=np.array(doc['edges']).T
    actual=split(u)
    additive=u-actual
    row=np.arange(len(i))
    win0,wind,win1=win(y[i]),win(y[j]),win(u)
    winA=win(additive)
    changed=win0!=win1
    affected=winA!=win1
    third=changed&(wind!=win0)&(wind!=win1)
    weak=gap(y[j])<=1
    info={}
    for name,mask in [('all',i>=0),('low',weak),('high',gap(y[j])>3)]:
        data={}
        for k,sub in [('all',mask),('third',mask&third),('flip',mask&changed)]:
            data[k]=dict(n=int(sub.sum()),affected=int(sum(affected&sub)),fraction=ci(affected[sub],i[sub]//8),
                rescued=int(sum(affected&sub&(win(additive+p['interaction'])==win1))),
                hurt=int(sum(~affected&sub&(win(additive+p['interaction'])!=win1))))
        info[name]=data
    # Challengers selected without the new endpoints. Signed interaction referenced to predicted donor winner and runner-up.
    rank=p['donor'].argsort(1)
    def diff(x):return x[row,rank[:,-1]]-x[row,rank[:,-2]]
    a,b=diff(actual),diff(p['interaction'])
    info['predictedPair']=dict(sign=ci(a*b>0,i//8),gain=ci(abs(a)-abs(a-b),i//8))
    # Joint errors in receiver and donor: post-hoc ceilings.
    for key,initial,patched in [('giveStart',y[i],p['joint']),('giveI',p['natural'][i],p['add']+actual),
                                ('giveAdd',p['natural'][i],additive+p['interaction'])]:
        info[key]=assessment(y[i],y[j],u,initial,p['donor'],patched,weak)
    print(tag,info['low'],info['predictedPair'])
    write(B/f'{tag}_boundary.json',info)
if __name__=='__main__':boundary(sys.argv[1])
