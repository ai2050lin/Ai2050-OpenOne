from p4617_metrics import *
from p4617_address import margin
import csv
def main():
    check_write(J,1<<22)
    report={};rows=[]
    for tag in ['edit1','paired1']:
        d=data(tag)
        plan=read(d/'plan.json')
        assert all(sha(J/f)==h for f,h in plan['docs'].items())
        assert all(sha(Path(__file__).with_name(f))==h for f,h in plan['code'].items())
        f=np.load(d/'edit.npz')
        inc=margin(f['scores'][:,:,1:].astype(float))-margin(f['base'].astype(float))[:,None,:]
        for j in range(2):
            z=np.stack([inc[:,i,[i^2,i^3]]for i in range(2*j,2*j+2)],1)
            a=(z[:,:,0]>z[:,:,1]).all(1);b=z[:,:,0].min(1)>0;c=z[:,:,1].max(1)<=0
            winner=f['scores'][:,:,1:].argmax(-1)
            w=np.stack([winner[:,i,[i^2,i^3]]for i in range(2*j,2*j+2)],1)
            hit=((w[:,:,0]==new[:,None])&(w[:,:,1]==g[:,None])).all(1)
            for i,x in enumerate(z):
                rows.append([tag,j,i,*x.flatten(),int(a[i]),int(b[i]),int(c[i]),int(hit[i])])
            report[tag+str(j)]={key:[int(v[idx].sum())for v in [a,a&b,a&b&c,hit]]for key,idx in strata17().items()}
    with open(J/'absolute.csv','w',encoding='utf-8-sig',newline='')as stream:
        w=csv.writer(stream);w.writerow(['stage','sourceForm','pair','teachA_to_aliasA','teachA_to_aliasB','teachB_to_aliasB','teachB_to_aliasA','bothWin','bothImprove','neighborNonpositive','bothColorWithOldNeighbor']);w.writerows(rows)
    write(J/'absolute.json',report)
    for k,v in report.items():print(k,v['hold'],v['pass'],v['match'])
if __name__=='__main__':main()
