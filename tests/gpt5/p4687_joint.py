"""Qualification, paired donor checks and signed factorial decomposition, without pooling prompts."""
from p4687_stats import *
import itertools,re
def table(screen):
    data={}
    rows=read(B/('qwen_screen.json' if screen else 'qwen_test.json'))
    idx=np.arange(256) if screen else np.arange(768)
    label=np.array([r['source']for r in rows])
    assert np.array_equal(label,np.array([r['source']for r in read(B/('glm_screen.json'if screen else'glm_test.json'))]))
    diff=label!=label[idx^1]
    joint=np.ones_like(diff)
    for tag in models:
        d=B/tag[0]
        score=np.load(d/'screen.npy') if screen else np.load(d/'arms.npz')['natural']
        w=score.argmax(1)
        correct=w==label
        pair=correct&correct[idx^1]
        joint&=pair
        data[tag]=(score,w,pair)
    def names(mask):return [rows[j]['name']for j in idx[mask]if j%4==0]
    report={}
    for version in range(1 if screen else 3):
        for case,choose in [('diff',diff),('same',~diff)]:
            mask=choose if screen else choose&(idx%12//4==version)
            summary={'total':int(sum(mask)//4)}
            for tag,pair in [(t,data[t][2])for t in models]+[('both',joint)]:
                summary[tag]=dict(any=names(mask&(pair|pair[idx^2])),stable=names(mask&pair&pair[idx^2]),byFrame=[int(sum(mask&pair&(idx%4==j)))for j in [0,2]])
            report[str(version)+case]=summary
    with (B/('qualified_parts.csv' if screen else 'qualified_names.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['id','name','text','ref','qwen','glm','jointPair','jointStable'])
        for i,r in enumerate(rows):
            w.writerow([i,r['name'],r['text'],colors[label[i]],*[colors[data[t][1][i]]for t in models],joint[i],joint[i]&joint[i^2]])
    return report,joint
def extra(tag,joint):
    rows=read(B/f'{tag}_test.json')
    d=B/tag[0]
    z=dict(np.load(d/'arms.npz'))
    ii=z['rec']
    mat=ii!=z['donor']
    sub=np.array([rows[j]['kind']=='A' and rows[j]['matched']['color'] for j in ii])
    def stems(j):
        return set(re.findall('[a-z]+',rows[j]['name'].lower()))-{'whole','intact','ripe','fresh','unpeeled','raw','the'}
    control=np.array([rows[j]['color']for j in ii])
    strict=sub&np.array([not stems(j)&stems(j+4) and not stems(j)&stems(rows[j]['color']) for j in ii])
    allnames=joint[ii]&joint[ii+4]&sub
    def delta(key):return centered(z[key+'1']-z[key+'0'])
    ops=np.stack([delta(f'{k:03b}')for k in range(8)])
    coefs=np.array([np.mean([ops[j]*(-1)**((j&a).bit_count())for j in range(8)],0)for a in range(8)])
    sq=energy(coefs)
    assert np.max(abs(sq.sum(0)-energy(ops).mean(0)))<1e-6
    bits=['common','H','V','VH','K','KH','KV','KVH']
    res=dict(factor={k:boot(sq[i],mat,sq[1:].sum(0))for i,k in enumerate(bits)if i},
             matchedNames=int(sub.sum()/4),qualifiedNames=int(allnames[::2].sum()),
             commonShare=boot(sq[0],mat,sq.sum(0)),differentCache=boot(rms(ops[6]-ops[0])-rms(ops[1]-ops[0]),mat&joint[ii]))
    keep=np.array([[i not in [rows[j]['source'],rows[j]['goal']] for i in range(11)]for j in ii])
    def dist(a):
        y=a-ops[0]
        y-=((y*keep).sum(1)/keep.sum(1))[:,None]
        return np.sqrt(((y*keep)**2).sum(1)/keep.sum(1))
    for label,mask in [('nonoverlap',strict),('new',sub&(ii>=576)),('qualified',allnames),('sameLength',sub&np.array([len(rows[j]['ids'])==len(rows[j+4]['ids'])for j in ii]))]:
        res[label]={}
        for key in ['0','1']:
            advantage=dist(delta('color'+key))-dist(delta('alias'+key))
            res[label][key]=boot(advantage,mask)
    donor=z['donor']//12
    res['distinctDonor']=int(len(set(donor[mat])))
    res['maxReuses']=int(np.bincount(donor[mat]).max()//4)
    for key in ['0','1']:
        adv=dist(delta('color'+key))-dist(delta('alias'+key))
        res['aliasIndividual'+key]=[dict(obj=rows[j]['name'],alias=rows[j+4]['name'],foil=rows[control[u]]['name'],adv=float(adv[u:u+4].mean()))for u,j in enumerate(ii)if sub[u]and j%12==0]
    return res
if __name__=='__main__':
    screen,_=table(True)
    report,joint=table(False)
    result=dict(screen=screen,main=report)
    for tag in models:result[tag]=extra(tag,joint)
    write(B/'joint.json',result)
    for which in [screen,report]:
        for key,r in which.items():
            print(key,r['total'],[(len(r[t]['any']),len(r[t]['stable']))for t in [*models,'both']],r['both']['byFrame'])
