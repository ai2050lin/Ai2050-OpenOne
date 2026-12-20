"""Cross name-signal and receiver independently in a 2x2x2x2 design, two precision levels."""
from p4501_base import *
import p4501_receiver as rc
from unittest.mock import patch
ROOT=BASE/'cross';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='d8f487d88bed51c29b37c82ef5872b8d94206075967eaddab21cc15fc550056c'
S=['own','congener','part','partMate','alias','other','wording','unrelated']
ARMS=['base','self','v']+[a+'_'+k for a in ['pred','actual'] for k in S]+['equal_'+k for k in S[:4]]
idx=ARMS.index
def prior():prior01();checkmod(rc,PAR)
def design():
    return plan01(__file__,'cross','同属物种与花果分别交叉传入和接收题，实测双差从哪里来',
        '固定每个传入向量，原接收题比错配物种或部位更能保持干预效应。预测与真实传入上的双差主要由接收题内部的物种和部位交互贡献。',
        '复用双头固定装置。交换输入向量的物种和部位，正交分解四种来源。另跨异名、改写和无关属，等幅检验强弱因素。',
        'Existing panel. Cross species and part of D separately from receiving query. Subtract exact same '
        'predicted or actual vector at each of four receivers. Equal-dose predicted vectors use each '
        'head mean length across the four. Report diagonal double response split by 4-term Hadamard '
        'transform (receiver species x receiver part RR, RS, SR, SS). Require same single RR share '
        'lower>.50, R>.10 gain>=.05 lower>0 over each other component in both frames and precisions '
        'for predicted, actual and equal. Equal RMS within .95..1.05 across cells. Fixed vector loss '
        'vs matched requires >=.05 lower>0 each for congener and part on both species and doubles. '
        'Base/self/v, pred_own and actual_own anchors exact native first15 vs P4500 and tail32 within '
        '1e-4. Neighbor head pinned. No parameter change, same exposed rows. Family bootstrap 4000 '
        'seed4475. CUDA2700s 72MiB.',dict(arms=ARMS,receiver=PAR),['p4501_receiver.py'],True)
def signals(q,l):
    refs=np.load(rp.D/f'd{l}.npy');maps=fixes(q)
    x=refs[rp.idx('res23')-3];d=refs[rp.idx('own')-3]
    need(np.array_equal(x,np.split(read01().astype('f'),2,1)[list(HEAD).index(l)]),'input')
    size=np.mean([np.linalg.norm(x[maps[k]].astype(float),axis=1,keepdims=True) for k in S[:4]],0)
    vals=dict(pred=x,actual=d,equal=unit0(x.astype(float))*size)
    return np.stack([vals[a][np.argsort(maps[k])] for a,k in (v.split('_') for v in ARMS[3:])]).astype('f')
@threadpool_limits.wrap(limits=3)
def run(q,s):
    need(len(ARMS)==live.L,'conditions')
    prepared={l:signals(q,l) for l in HEAD}
    with patch.multiple(live,D=D,PAR=PAR,changes=lambda grid,l:prepared[l]):live.run(q,s)
def check(q):
    raw=np.load(D/'scores.npz');ref=np.load(rp.D/'scores.npz')
    for a,b0 in zip(ARMS[:3]+['pred_own','actual_own'],['base','self','v','res23','own']):
        need(np.array_equal(raw['native'][:,idx(a),:15],ref['native'][:,rp.idx(b0),:15]),'native '+a)
        need(np.max(abs(raw['tail32'][:,idx(a)]-ref['tail32'][:,rp.idx(b0)]))<1.e-4,'tail '+a)
    ratios=[]
    for l in HEAD:
        vec=np.load(D/f'd{l}.npy')
        need(np.array_equal(signals(q,l),vec),'replay')
        dose=np.load(D/f'dose{l}.npy').astype(float)
        for k in S[:4]:
            j=idx('equal_'+k)
            wanted=np.linalg.norm(vec[j-3].astype(float),axis=1)
            ratios.extend((np.sqrt(dose[:,j])/wanted).tolist())
    need(min(ratios)>=.95 and max(ratios)<=1.05,'equal step')
    return raw,[min(ratios),max(ratios)]
def decompose(c):
    a,b0,d,e=c
    return dict(RR=(a+b0+d+e)/4,RS=(a+b0-d-e)/4,SR=(a-b0+d-e)/4,SS=(a-b0-d+e)/4)
def split(q,v,fr,stem):
    diffs=[dbl(one99(v[:,idx(stem+'_'+k)],fr)) for k in S[:4]]
    y=diffs[0];p=decompose(diffs)
    need(np.allclose(sum(p.values()),y,atol=1.e-8),'sum')
    r={}
    for k,x in p.items():
        a=r[k]=fit01(q,y,x,np.zeros_like(y))
        a['energy']=ratio(dot00(x,x),dot00(y,y),fam(q))
        a['controls']={s:stats99(q,y,x,z)['gain'] for s,z in p.items() if k!=s}
        a['all']=bool(a['signed'][1]>.50 and a['R'][0]>.10 and all(u[0]>=.05 and u[1]>0 for u in a['controls'].values()))
    return r
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z,rat=check(q);rep={'dose':rat};tab=[];out=[];maps=fixes(q)
    for i,mode in enumerate(['native','tail32']):
        x=ten(center(z[mode]));v=x[:,0:1]-x
        for stem in ['pred','actual','equal']:
            for j,fr in enumerate(FRAMES):
                tag=mode+'_'+stem+'_'+fr
                r=rep[tag]=dict(split=split(q,v,j,stem))
                for k,b0 in r['split'].items():
                    out.append(dict(target=tag,source=k,signed=b0['signed'][0],lower=b0['signed'][1],upper=b0['signed'][2],R=b0['R'][0],passed=b0['all']))
            pred={k:v[maps[k],idx(stem+'_'+k)] for k in (S[:4] if stem=='equal' else S)}
            for label,fn in metrics00():
                tag=mode+'_'+stem+'_'+label
                y=fn(pred['own']);p={k:fn(x) for k,x in pred.items()}
                rep[tag]={k:fit01(q,y,y,u) for k,u in p.items()}
                tab.extend(rows00(q,tag,y,p,list(p)))
        log(mode,i+1,2)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
