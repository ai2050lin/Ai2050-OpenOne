"""Selective alias lookup. Keep abstentions and accepted false matches visible."""
from p4500_base import *
import p4500_neighbors as nb
ROOT=BASE/'consensus';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='3402894c1c81d79b781692035a792697edd505c24fb5d058a8afc578e7fa5f25'
def prior():prior00();checkmod(nb,PAR)
def design():
    return plan00(__file__,'consensus','严格跨名互选能否排除误认并保留同色双向样本',
    '用名称信息与预计传入方向的双向一致性排除难例，检验互选能否无错定位两个成员。把弃权保留在分母。',
    '固定全池 170，两个方向、两种问法、两部位独立找异名。先冻结互选，最后才计真值、同属与参考花色。比较预测颜色响应与传入方向。',
    'Exposed selective retrieval. Require unique top1 within 1e-12 agreed across frames, parts and '
    'both directions. Primary signed product and res23D joint, controls product, hs23, res23, res23D '
    'and product+hs23. No labels to select candidates. Require zero errors, >=50% both members '
    'identified of all 85 genera and 21 stable genera. Descriptive conditional, no extra n for repeats. '
    'Count wrong same genus, wrong reference match, same-flower collisions outside genus. CPU900s 72MiB.',
    dict(neighbors=PAR),['p4500_ledger.py','p4500_capture.py','p4500_projection.py','p4500_alias.py','p4500_neighbors.py'])
METHODS=['product','hs23','res23','res23D','product+hs23','product+res23D','product+res23']
def lookup(scores):
    ids=gallery.gallery();decisions={}
    for k in METHODS:
        cols=[]
        for m in k.split('+'):
            x=scores[m]
            chosen=ids[np.arange(N),x.argmax(1)]
            unique=(x>=x.max(1,keepdims=True)-1e-12).sum(1)==1
            # Group repetitions only by the same input name, keeping each name type separate.
            index=chosen%680//8*2+chosen%4//2
            cols.append(np.where(unique,index,-1).reshape(2,85,2,2,2).transpose(4,1,3,0,2).reshape(2,170,4))
        p=np.concatenate(cols,2)
        good=(p==p[:,:,:1]).all(2)&(p[:,:,0]>=0)
        forward=np.where(good,p[:,:,0],-1)
        hit=(forward[0]>=0)&(forward[1,forward[0]]==np.arange(170))
        decisions[k]=np.where(hit,forward[0],-1)
    return decisions
def run(q,s):
    save99(D,q,PAR);np.savez(D/'links.npz',**lookup(dict(np.load(nb.D/'all.npz'))))
def score(q,s,first):
    a=lookup(dict(np.load(nb.D/'all.npz')))
    f=np.load(D/'links.npz')
    rows=testrows(q);v=np.arange(170);t=v//2*8+v%2*2
    gold=np.array([rows[i]['gold'] for i in t])
    for i in t:
        for j in [0,680]:
            for h in [0,4]:
                for u in [0,1]:
                    row=rows[i+j+h+u]
                    need(row['taxon']==rows[i]['taxon'] and row['noun']==rows[i+u]['noun'],'register')
    base=np.load(live.D/'scores.npz')['native'][:,0,:11].argmax(-1)
    stable=(base.reshape(2,85,2,2,2)[:,:,0]==gold.reshape(1,85,2,1)).all((0,2,3))
    need(stable.sum()==21,'prior stable')
    tab=[];out=[];rep={}
    for k,b0 in a.items():
        need(np.array_equal(f[k],b0),'selection')
        ok=b0>=0;wrong=ok&(b0!=v);correct=b0==v
        need(len(set(b0[ok]))==ok.sum(),'one to one')
        n=correct.reshape(85,2).all(1)
        same=gold==gold[b0];near=v//2==b0//2
        r=dict(accepted=int(ok.sum()),correct=int(correct.sum()),wrong=int(wrong.sum()),abstain=int((~ok).sum()),
               wrongGenusMate=int((wrong&near).sum()),wrongSameOutside=int((wrong&same&~near).sum()),
               wrongDifferent=int((wrong&~same).sum()),complete=int(n.sum()),stable=int((stable&n).sum()),
               passed=bool(not wrong.any() and n.mean()>=.5 and n[stable].mean()>=.5))
        rep[k]=r;out.append(dict(method=k,**r))
        for i,j in enumerate(b0):
            tab.append(dict(case=k+'_'+str(i),taxon=rows[t[i]]['noun'],trueName=rows[t[i]+1]['noun'],
                 selected=rows[t[j]+1]['noun'] if j>=0 else '',status='reject' if j<0 else 'correct' if j==i else 'wrong',
                 stable=bool(stable[i//2])))
    if first:cpu_log(D)('check',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
