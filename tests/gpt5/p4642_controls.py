"""Frozen spelling controls on the same sign task. No gradients or colour labels used to select the token."""
from p4642_score import *
def choices(rr,tag):
    freq=Counter(w.lower()for u in rr if u['train']for w in u['name'].split())
    freqAll=Counter(w.lower()for u in rr for w in u['name'].split())
    out=[]
    for r in rr:
        if r['train']:continue
        left,right=r['name'].rsplit(' ',1);x=r[tag]
        n=x['end']-x['start'];k=x['k'];j=n-k-1
        pred={}
        def add(key,goFirst):
            idx=j if goFirst else n-1
            pred[key]=(idx in x['random'])==(idx==n-1)
        add('caps',left[0].isupper());add('longer',n-k>=k);add('shorter',n-k<k)
        add('chars',len(left)>=len(right))
        add('freq',freq[left.lower()]>freq[right.lower()])
        add('pool',freqAll[left.lower()]>freqAll[right.lower()])
        add('role',not r['form'])
        out.append(pred)
    return out
def make():
    check_write(A,1<<24);assert not(A/'gmap1/y.npy').exists() and not (A/'c_lock.json').exists()
    r=read(A/'panel.json');write(A/'c_lock.json',dict(time=time.time(),code=sha(Path(__file__)),pred={tag:choices(r,tag)for tag in ('glm','qwen')}))
def verify(tag):
    lock=read(A/'c_lock.json');p=valid42(tag[0]+'map1')
    assert lock['code']==sha(Path(__file__))
    if tag=='glm':assert lock['time']<read(p/'opened.json')['time']
    z=read(A/'anchor_pred.json')[tag];keep=np.array([j['clean']for j in z]);r=[o for o in read(A/'panel.json')if not o['train']]
    v=lock['pred'][tag];d=effects(np.load(p/'y.npy'));actual=cos(d[:,1],d[:,4])>=0
    f=np.array([o['group']for o in r])
    out={};base=np.array([a['role'] for a in v])
    assert (base==np.array([t['pred']['end']['role']for t in z])).all()
    for k in v[0]:
        c=np.array([a[k]for a in v]);m=keep&(c!=base)
        out[k]=dict(n=int(keep.sum()),hit=int(sum((c==actual)&keep)),accuracy=ci0(f[keep],c[keep]==actual[keep]),conflict=int(m.sum()),roleHit=int(sum(m&(base==actual))),adv=ci0(f[keep],(base[keep]==actual[keep]).astype(float)-(c[keep]==actual[keep])))
    write(A/(tag+'_controls.json'),out);print(tag,{k:b['hit']for k,b in out.items()})
if __name__=='__main__':make() if sys.argv[1]=='make'else verify(sys.argv[1])
