from p4621_solve import *
from p4620_report import orient,reportAligned,winners,gain,count
import csv
def main():
    check_write(C,1<<24)
    d=ready('edit1')
    assert read(d/'audit.json')['lock']==sha(C/'lock.json') and read(d/'plan.json')['start']>read(C/'lock.json')['time']
    data=np.load(d/'scores.npz')
    prev=np.load(B/'edit2/scores.npy').astype(float)
    y=data['y'].astype(float)
    b=orient(np.stack([prev[0]]*2,1))
    x=np.stack([orient(prev[5:7].transpose(1,0,2,3)),orient(y[:,:,24:48]),orient(y[:,:,48:72])])
    n=winners(b)
    good=(n[:,0,[0,1,2,3,12,13,14,15]]==g[test,None]).all(1)
    blocks={}
    rows=[]
    for j,k in enumerate(['dual','latin','expanded']):
        a=x[j]
        blocks[k],ok=reportAligned(a,b)
        assert blocks[k]['eligible']==count(good)
        w=winners(a);target=new[test,None]
        print(k,'q5/q7',*[blocks[k][q]['learn'] for q in ['q5','q7']],blocks[k]['full'],blocks[k]['two'],blocks[k]['strict'],blocks[k]['ids'])
        for z,i in enumerate(test):
            for r in range(2):
                rows.append([k,i,r,*[o['names'][0] for o in orig['pairs'][i]['ab']],int(g[i]),int(new[i]),int(good[z]),int(ok[z,r]),*w[z,r].tolist()])
    rr=read(B/'rows.json')
    noOverlap=[]
    for z in range(51):
        ids=[set(q['ids'][q['start']:q['end']])for q in rr[12*z:12*z+4]]
        noOverlap.append(not ((ids[0]|ids[1])&(ids[2]|ids[3])))
    adj=gain(x[1])-gain(b)
    joint=winners(x[1])==new[test,None,None]
    for tag,sel in [('all',np.ones_like(good)),('eligible',good),('disjoint',good&np.array(noOverlap))]:
        tab=blocks['latin'][tag]={}
        for j in [0,12]:
            own=joint[:,:,j];other=joint[:,:,j+1];yes=joint[:,:,j+2];no=joint[:,:,j+3]
            def report(a):return ci(a[sel].astype(float).mean(1),test[sel]) if sel.any() else None
            tg=adj[:,:,j+2];wrong=adj[:,:,j+3]
            delta=tg-wrong
            z=dict(n=count(sel),families=len(set(families[test[sel]])),latin=count(own[sel]),neighbor=count(other[sel]),real=count(yes[sel]),
                false=count(no[sel]),onlyTrue=count((yes&~no)[sel]),onlyFalse=count((~yes&no)[sel]),shared=count((yes&no)[sel]),
                differential=report(delta),hitDiff=report(yes*1.-no),twoPositive=count((delta>0)[sel].all(1)),
                conditional=count((own&yes&~no&~other)[sel]),realGain=report(tg),falseGain=report(wrong),latinGain=report(adj[:,:,j]))
            tab['q5'if j==0 else 'q7']=z
            if j==12:print(tag,z)
    assert blocks['dual']['full']==34
    write(C/'local.json',blocks)
    np.savez(C/'local.npz',base=b,scores=x,eligible=good,disjoint=noOverlap)
    with (C/'local.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['method','pair','target','A','B','old','new','eligible','success',*[f'choice_{j}'for j in range(24)]])
        w.writerows(rows)
if __name__=='__main__':main()
