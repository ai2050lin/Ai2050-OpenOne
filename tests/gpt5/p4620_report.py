from p4620_sensitivity import *
import csv
def winners(y):
    a=y[...,:11].argmax(-1)
    for i in range(8,a.shape[-1],12):a[...,i:i+4]=11+y[...,i:i+4,11:].argmax(-1)
    return a
def orient(y):
    return np.stack([y[:,r][:,[j^r for j in range(y.shape[2])]]for r in [0,1]],1)
def gain(v):
    return v[np.arange(len(test)),...,new[test]]-v[np.arange(len(test)),...,g[test]]
def count(a):return int(a.sum())
def reportAligned(y,b):
    natural=winners(b)
    pred=winners(y)
    ok=(pred==new[test,None,None]);same=pred==natural
    eligible=(natural[:,0,[0,1,2,3,12,13,14,15]]==g[test,None]).all(1)
    info={};success=[];guard=[]
    for j,tag in enumerate(['q5','q7']):
        i=j*12
        goal=ok[:,:,[i,i+2]].all(-1)
        secure=same[:,:,i+np.array([1,3,4,5,6,7,8,9,10,11])]
        dv=y-b;df=gain(dv)
        correct=goal&secure.all(-1)
        success.append(correct)
        guard.append(np.concatenate([abs(center(dv[:,:,i+np.array([1,3,4,5,6,7]),:11])).max(-1),abs(center(dv[:,:,i+8:i+12,11:])).max(-1)],2).max(-1))
        info[tag]=dict(learn=count(goal),keep=count(secure.all(-1)),win=count(correct),harm=count(~secure),neighbor=count(~secure[:,:,:2]),
            foliage=count(~secure[:,:,2:6]),order=count(~secure[:,:,6:]),gain=summary20(df[:,:,[i,i+2]]),
            sourceTop=count(ok[:,:,i]),aliasTop=count(ok[:,:,i+2]),neighborGain=summary20(df[:,:,[i+1,i+3]]),
            aliasAdv=count(((df[:,:,i+2]-df[:,:,i+3])>0).all(-1)),
            third=count((~ok[:,:,[i,i+2]])&(gain(y)[:,:,[i,i+2]]>0)),peak=summary20(guard[-1]))
        info[tag].update(worst=float(guard[-1].max()))
    full=success[0]&success[1];strict=full&(np.maximum(*guard)<=.25)
    info.update(full=count(full),two=count(full.all(1)),strict=count(strict.all(1)),eligible=count(eligible),validWin=count(full[eligible]),validTwo=count(full[eligible].all(1)),
        ids=test[full.all(1)].tolist(),near=test[(success[0]&success[1]).any(1)].tolist())
    return info,full
def main():
    check_write(B,1<<25)
    d=checked('edit2')
    assert read(d/'audit.json')['lock']==sha(B/'lock.json')
    assert read(d/'plan.json')['start']>read(B/'lock.json')['time']
    x=np.load(d/'scores.npy').astype(float)
    assert x.shape==(11,51,24,13) and np.isfinite(x).all()
    b=x[0];q=np.broadcast_to(b[:,None],(51,2,24,13))
    sols=np.load(B/'solver.npz')
    old=np.load(L/'adapter.npz')
    uniform=q.copy()
    for i in range(51):
        for o in (0,12):uniform[i,:,o:o+8,new[test[i]]]+=old['goal'][i]
    methods=['teach','color','all','equal','joint','uniform']
    aligned=[orient(x[1+j*2:3+j*2].transpose(1,0,2,3))for j in range(5)]+[orient(uniform)]
    nat=orient(q);scores=[];res={};table=[]
    for j,(k,edited) in enumerate(zip(methods,aligned)):
        st,ok=reportAligned(edited,nat)
        print(k,[st[z]['learn'] for z in ['q5','q7']],st['full'],st['two'],st['validWin'],[st['q7'][z]for z in ['harm','neighbor','foliage','order','win']])
        res[k]=st
        a=winners(edited);n=winners(nat)
        for t0,i in enumerate(test):
            for r in range(2):
                table.append([i,'AB'[r],k,orig['pairs'][i]['ab'][r]['names'][0],int(g[i]),int(new[i]),int(ok[t0,r]),*n[t0,r].tolist(),*a[t0,r].tolist()])
        sel=[13,15,*range(16,24)]
        scores.append(np.stack([(a[:,:,[12,14]]==new[test,None,None]).all(-1),(a[:,:,sel]!=n[:,:,sel]).sum(2),ok],2).astype(float))
    res['differences']={}
    for j,h in [(2,0),(2,1),(2,3),(1,0)]:
        res['differences'][methods[j]+'-'+methods[h]]=ci((scores[j]-scores[h]).mean(1),test)
    write(B/'report.json',res)
    np.savez(B/'panel.npz',base=nat,edited=aligned,methods=methods,stats=scores)
    with (B/'edits.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['pair','side','method','name','old','new','success']+[k+str(i)for k in ['base','after']for i in range(24)]);w.writerows(table)
if __name__=='__main__':main()
