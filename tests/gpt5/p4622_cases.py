from p4622_base import *
import csv
def main():
    check_write(U,1<<22)
    fn=np.load(U/'transfer.npz')
    firms=fn['names'][:,:,1]
    correct=(firms[:,1]>0).all(-1)
    linked=(firms[:,0]>0).all(-1)
    summary={}
    names=read(U/'rows.json')
    for tag in ['main','purple']:
        flags=fn[tag+'_hits']
        m=fn[tag+'_margin']
        d=m[:,1]-m[:,0]
        summary[tag]=dict(onSuccessfulPairs=flags[correct,1].sum((0,1)).tolist(),n=int(correct.sum()),new=int((correct&~linked).sum()),select=d[:,:,2]-d[:,:,3])
        delta=summary[tag].pop('select')
        summary[tag]['rms']=dict(common=np.sqrt(np.mean(d[:,:,2:].mean(-1)**2)),diff=np.sqrt(np.mean(delta**2)))
        summary[tag]['signs']=dict(both=int((delta>0).all(1).sum()),opposite=int((delta.prod(1)<0).sum()),negative=int((delta<0).all(1).sum()))
    with (U/'casebook.csv').open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h)
        w.writerow(['pair','family','source','correctName','wrongName','association','color','linkForward','linkBackward','taught','peer','alias','wrong','gainTrue','gainFalse'])
        for z,r,m,k in np.ndindex(51,2,3,2):
            pp=names[z*12:z*12+4]
            key=['main','purple'][k];a=fn[key+'_hits'][z,m,r]
            w.writerow([int(test[z]),pp[r]['family'],pp[r]['name'],pp[2+r]['name'],pp[3-r]['name'],['none','correct','swapped'][m],['main','purple'][k],firms[z,m,r],firms[z,m,2+r],*a.astype(int),*fn[key+'_margin'][z,m,r,2:]])
    write(U/'subgroup.json',summary);print(summary)
if __name__=='__main__':main()
