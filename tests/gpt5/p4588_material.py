"""Metadata-only screen on the exposed P4534 / P4577 panel. No output selection."""
from p4577_base import *
from collections import Counter,defaultdict
import csv, hashlib
D=P/'p4588'
PP=P/'p4534/pairs/local/panel.npz'
QQ=P/'p4531/material/local/questions.json'
def check88():
    check_write(P,6*2**30)
    check(PP,'c6d0cfe99b81f1d717312d49f69451db3a58d78f664f0229f59ffa43a063eed1')
    check(HOME/'final.json','785cdbea9664eed7910bf4b90bd48d4899905835f076fcaab02a4a1259e90bfa')
    check(D77.parent/'offline_plan.json',jsonread(D77/'index.json')['plan'])
    for name,h in ix['code'].items():check(Path(__file__).with_name(name),h)
    D.mkdir(exist_ok=True)
def catalog():
    check88()
    z=np.load(PP);q=jsonread(QQ)
    records=[]
    for i in range(len(z['gen'])):
        item=q[z['U'][i,0,0]]
        records.append(dict(id=item['code'],genus=str(z['gen'][i]),gold=int(z['gold'][i]),names=z['names'][i].tolist(),cue=bool(z['cue'][i]),family=str(z['family'][i])))
    need(len({r['id'] for r in records})==len(records),'duplicate')
    return records
if __name__=='__main__':
    rr=catalog();seen={r['id'] for r in plants}
    print(len(rr),rr[0],plants[0],bank['frames'],bank['suffix'])
    print('overlap',sum(r['id'] in seen for r in rr),Counter(r['gold']for r in rr))
    for ref in ['nonpanel','all']:
        pool=defaultdict(list)
        for r in rr:
            if ref=='all' or r['id']not in seen:pool[r['genus']].append(r)
        for threshold in [2,3,5]:
            ok=[]
            for i,r in enumerate(plants):
                hist=Counter(x['gold']for x in pool[r['genus']] if x['id']!=r['id'])
                if not hist: continue
                h,n=hist.most_common(1)[0]
                if sum(hist.values())>=threshold and n*2>sum(hist.values()) and h!=r['gold']:
                    matches=[j for j,u in enumerate(plants) if u['genus']==r['genus']and u['gold']==h]
                    ok.append((i,len(matches),r['family'],r['genus']))
            print(ref,threshold,len(ok),sum(bool(v)for _,v,_,_ in ok),len(set(x[2]for x in ok)),len(set(x[3]for x in ok)))
