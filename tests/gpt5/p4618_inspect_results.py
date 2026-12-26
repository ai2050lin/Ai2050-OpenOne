from p4618_score import *
import csv
def run():
    check_write(L,1<<22)
    data=np.load(L/'edit1/scores.npy')
    colors=[v[0].strip()for v in read(R/'qwen.json')['names']]
    a=np.load(L/'adapter.npz');book=[];log=[]
    doc={}
    for j,name in enumerate(a['methods']):
        y=data[1+2*j:3+2*j].transpose(1,0,2,3).astype(float)
        w=y.argmax(-1)
        y0=data[0].astype(float)
        joint=test[(w[:,0,:8:2]==new[test,None]).all(-1)&(w[:,1,1:8:2]==new[test,None]).all(-1)]
        def classify(b):
            q=np.stack([y[:,r,b+r:b+r+4:2]for r in range(2)],1)
            target=q[np.arange(len(test)),:,:,new[test]]
            old=q[np.arange(len(test)),:,:,g[test]]
            z=q.argmax(-1)==new[test,None,None]
            return [int(z.sum()),int((target<=old).sum()),int(((target>old)&~z).sum())]
        doc[name]=dict(source=classify(0),receiver=classify(4),joint=joint.tolist())
    for i,t in enumerate(test):
        ex=orig['pairs'][t]
        lines=[]
        for j in range(len(data)):
            v=data[j,i].argmax(-1)
            lines.append([colors[x]for x in v])
            log.append([t,('base'if not j else a['methods'][(j-1)//2]),('base'if not j else 'AB'[(j-1)%2]),*lines[-1]])
        book.append([int(t),*[p['names'][0]for p in ex['ab']],colors[new[t]],*lines])
    with open(L/'wins.csv','w',newline='',encoding='utf-8-sig')as f:
        w=csv.writer(f);w.writerow(['pair','method','target']+[q+'_'+c for q in ['q0','q5','leaf']for c in ['LatinA','LatinB','CommonA','CommonB']]);w.writerows(log)
    write(L/'cases.json',book);write(L/'losses.json',doc)
    print(doc)
if __name__=='__main__':run()