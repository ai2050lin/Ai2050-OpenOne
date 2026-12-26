from p4618_score import *
import csv
from collections import Counter
def run():
    check_write(L,1<<24)
    d=verified18('route1');s=np.load(d/'scores.npy').astype(float)
    p=s[:,404:];rows=read(L/'rows.json')[808:]
    names=read(L/'words.json')['names']
    fam=np.array([v['family']for v in rows[::2]])
    genus=np.array([v['name'].split()[0]for v in rows[::2]])
    def fc(x,mask):
        z=np.stack([x[(fam==f)&mask].mean(0)for f in sorted(set(fam[mask]))])
        return np.array([z.mean(0),*np.quantile(z[boot(len(z))].mean(1),[.025,.975],axis=0)]).T.tolist()
    docs={};states=[];tab=[]
    for i,key in enumerate(['color','season']):
        rs=rows[i::2];gold=np.array([r['answer']for r in rs])
        v=p[:,i::2,11+4*i:15+4*i];nat=v[0].argmax(-1)
        mask=np.ones(len(rs),bool)
        mode=Counter(gold).most_common(1)[0][0]
        prior=[];has=[]
        for j in range(len(rs)):
            sel=(genus==genus[j])&(np.arange(len(rs))!=j);has.append(bool(sel.any()))
            if not sel.any():sel=np.arange(len(rs))!=j
            prior.append(int(np.bincount(gold[sel],minlength=4).argmax()))
        prior=np.asarray(prior)
        right=nat==gold
        a=center(v[1]-v[0]);b=center(v[2]-v[0]);h=center(v[3]-v[0]);u=h-a-b
        # All values in logit^2, signed vectors retained in route1.
        val=np.stack([sq(a),sq(b),sq(h),sq(u)],1)
        states.append((right,val))
        confusion=np.zeros((4,4),int);np.add.at(confusion,(gold,nat),1)
        docs[key]=dict(n=len(rs),mode=int(mode),acc=int(right.sum()),constant=int((mode==gold).sum()),common=int((prior==gold).sum()),hasPeer=sum(has),counts=np.bincount(gold,minlength=4).tolist(),balanced=float(np.mean(confusion.diagonal()/confusion.sum(1))),confusion=confusion.tolist(),vsPrior=fc(right.astype(float)-(prior==gold),mask),all=fc(val,mask),passOnly=fc(val,right))
        for j,r in enumerate(rs):
            tab.append([r['id'],r['name'],r['family'],r['line'],r['period'],key,*[names[4*i+x]for x in [gold[j],nat[j],prior[j]]],*val[j]])
    both=states[0][0]&states[1][0]
    docs['both']=dict(n=int(both.sum()),families=len(set(fam[both])),color=fc(states[0][1],both),season=fc(states[1][1],both),diff=fc(states[0][1]-states[1][1],both))
    with open(L/'domains.csv','w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['code','latin','family','row','period','attribute','gold','response','genus_loo','B20','B26','both','interaction']);w.writerows(tab)
    write(L/'domains.json',docs)
    for k in ['color','season']:
        print(k,{u:docs[k][u]for u in ['acc','constant','common','hasPeer','balanced','confusion','vsPrior']})
    print('both',docs['both'])
if __name__=='__main__':run()