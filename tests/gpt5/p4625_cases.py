from p4625_score import *
import csv
def main():
    check_write(Y,1<<22)
    rr=read(Y/'design.json')['test'];n=len(rr)
    u=np.load(Y/'record.npz')
    y=np.load(Y/'test1/y.npy')
    mat=np.load(Y/'route2/trace.npz')['gram'][:,-n:].astype(float)
    table=[]
    with (Y/'cases.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f)
        writer.writerow(['id','family','A','B','recipient','ok','equal','intervention','prefixRelRMS','endRelRMS','predBlueWhiteAB','actualBlueWhiteAB','A_top','B_top'])
        for i,r in enumerate(rr):
            tab=[]
            for j in (0,1):
                v=mat[:,i,4*j:4*j+4,4*j:4*j+4]
                shares=v.sum(2)/v.sum((1,2))[:,None]
                changes=np.array([u[k+'_change'][:,i,j]for k in ('prefix','query')]).T
                base=np.array([u[k+'_base'][i,j]for k in ('prefix','query')])
                rms=np.sqrt(changes/base)
                rescue=1-changes[8:]/changes[7]
                out=[]
                for key in ['hat11','real11']:
                    raw=u[key][:,i,j]
                    margin=raw[:,1]-raw[:,9];out.append(margin)
                out=np.stack(out,1)
                for j0,arm in enumerate(arms):
                    writer.writerow([i+1,r['family'],*r['names'][2*j:2*j+2],['Latin','Common'][j],int(u['ok'][i]),int(r['lens'][j*2]==r['lens'][j*2+1]),arm,*rms[j0],*out[j0],*y[j0,i,2*j:2*j+2].argmax(1)])
                tab.append([a.round(6).tolist()for a in (shares,rms[1:8],rescue,(out-out[:1])[1:8])])
            table.append(dict(names=r['names'],r=tab))
    assert len(table)==43
    write(Y/'cases.json',table)
    print('entries',len(table)*2*len(arms))
if __name__=='__main__':main()
