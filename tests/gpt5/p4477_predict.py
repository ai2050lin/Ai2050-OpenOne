"""Prospective, conditional-on-natural pre-intervention predictions, no test interventions."""
import p4477_natural as n, p4476_causal as train
from p4477_natural import (r,BASE,OLD,nat,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,make,ci,re,ident)
from p4476_forecast import center
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='7fad49c5512007d3b20d17747342966ee75e688e484fedb8033ca430bebc16eb'
RULE=('Freeze after acquisition before any new interventions. A B28/H6 B B30/H5 terminal natural target head replaced '
 'with own name-type and order marginal BF16 mean independent of labels, both heads independently clamped H. '
 'Estimate hs32 by adding only two W_O times local change at natural terminal, fixed gallery hs32WD transform. '
 'Compare predicted next mistaken neighbor (exclude old winner) to previous runner-up and unchanged margin. '
 'Ridge on P4476 same-genus whole-head swaps, no answers or genus at test, each branch divided by RMS norm, lambda .25; '
 'versus one scaled natural deviation from view mean for 11-color and z9998. Old plants different genus/root, '
 'new family subset separated. Pre-rank natural-unique-compatible top quarter at risk by predicted color margin. '
 'Wrong-name forecast required >=20 losses & .10 absolute gain over runner-up, lower CI >0. Risk >=20 first losses '
 'and +.10 recall over raw margin; signed response R>.10 & .05 above simple lower>0. No model. CPU 900s 1 GiB.')
def data():
    q=read(n.D/'questions.json');return dict(q,cases=[x for x in q['cases'] if x['stage']=='main'])
def design():
    return make(__file__,'predict','P4477 两头去除个体差后首位误配、颜色首词与 9998 的事前预测',
      '天然单列写入能预报首位被谁挤掉，旧交换可预测新属的颜色及 9998 改变。',
      '固定异名候选及白化变换，叠加两头直接写入。旧干预拟合与简单缩放并列。',RULE,data(),
      dict(seed=4475,source=file_sha(n.D/'index.json'),train=REF),['p4477_natural.py','p4476_causal.py','p4476_cuda.py'],
      False,[28,30,32,34,40],'Only natural target field and prior causal panel. No new model calls.')
def prior():
    b.prior(n);b.prior(train)
    need(file_sha(train.D/'index.json')==REF and read(n.D/'main_gate.json')['passed'],'prior')
def f64(v):return floats(v).astype(float)
def bits(x):
    v=np.array(x,dtype=np.float32).view('uint32')
    return ((v+0x7fff+((v>>16)&1))>>16).astype('uint16')
def means(x):
    z=x.reshape(-1,4,2,x.shape[-1]);v=z.mean((0,2))
    return np.broadcast_to(v[None,:,None,:],z.shape).reshape(x.shape)
def pool(y):return ident.views(y).reshape(4,-1,y.shape[-1])
def flatten(v):return v.reshape(4,-1,2,v.shape[-1]).transpose(1,0,2,3).reshape(-1,v.shape[-1])
class Search:
    """Fit once on all natural candidates. A query can change without any gallery update."""
    def __init__(self):
        self.x=f64(np.load(n.D/'main_hs32.npy',mmap_mode='r')[:,3]);self.mu=means(self.x)
        v=pool(r.unit(self.x-self.mu))
        vals,U=np.linalg.eigh(v@v.transpose(0,2,1))
        # f(V'V) = f(0)I+ V' g(VV') V, g(t)=-2/(sqrt(.25+t)*(.5+sqrt(.25+t))).
        t=np.sqrt(.25+np.maximum(0,vals))
        self.v=v;self.basis=U@((-2/(t*(.5+t)))[:,:,None]*(U.transpose(0,2,1)@v))
        self.db=self.apply(self.x)[::-1]
        raw=self.apply(self.x)@self.db.transpose(0,2,1)
        self.penalty=np.partition(raw,-10,axis=1)[:,-10:,:].mean(1)
        saved=r.runs(np.load(n.D/'retrieval.npz')['hs32WD'])[[0,1,3,2]]
        need(np.max(abs(self.eval(self.x)-flatten(saved)))<1e-9,'fixed retrieval')
    def apply(self,x):
        u=pool(r.unit(x-self.mu))
        return r.unit(2*u+(u@self.v.transpose(0,2,1))@self.basis)
    def eval(self,x):
        a=self.apply(x)@self.db.transpose(0,2,1)
        return flatten(2*a-self.penalty[:,None,:]-np.partition(a,-10,axis=2)[:,:,-10:].mean(2)[:,:,None])
def margin(a,b):
    i=np.arange(len(a));p=a.argmax(1);v=b.copy();v[i,p]=-np.inf
    return b[i,p]-v.max(1),v.argmax(1)
def ridge(old,new,y):
    norm=np.sqrt(np.mean(np.sum(old**2,axis=1)))
    X=old/norm;T=new/norm
    return T@np.linalg.solve(X.T@X+np.eye(X.shape[1])*.25,X.T@y)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,6)
    idx=np.array([i for i,v in enumerate(r.fc.data()['cases']) if v['panel']!='organ']);mate=idx^1
    output={};source=[];dest=[];search=Search();delta=np.zeros_like(search.x)
    for tag,l in [('A',28),('B',30)]:
        old=f64(np.load(nat.D/f'main_{l}.npz')['head'])
        file=np.load(n.D/f'main_{l}.npz');a=f64(file['head'])
        W=f64(file['o'])[:,:128]
        need(np.array_equal(file['o'][:,:128],np.load(train.D/f'weights{l}.npz')['O']),'weights')
        target=bits(means(a));output[tag]=target
        dx=f64(target)[:,:128]-a[:,:128];h=(old[mate]-old[idx])[:,:128]
        scale=np.sqrt((h*h).sum(1).mean())
        source.append(h/scale);dest.append(dx/scale)
        delta+=dx@W.T;log(tag,len(source),6)
    i=train.ARMS.index('H')
    z=f64(np.load(train.D/'block34.npz')['z'])
    x=center(np.load(train.D/'scores.npy'))
    old=np.c_[x[:,0],z[:,0]];y=np.c_[x[idx,i],z[idx,i]]-old[idx]
    score=np.load(n.D/'main_base.npz')['scores']
    z0=f64(np.load(n.D/'main_B34.npz')['product'][:,9998])
    base=np.c_[center(score),z0]
    output['prediction']=ridge(np.hstack(source),np.hstack(dest),y)
    d=old[mate]-old[idx];simple=np.empty_like(base)
    for cut in [slice(None,11),slice(11,None)]:
        simple[:,cut]=(means(base)-base)[:,cut]*(d[:,cut]*y[:,cut]).sum()/(d[:,cut]**2).sum()
    output['simple']=simple
    log('prediction',3,6)
    raw=search.eval(search.x);est=search.eval(search.x+delta)
    output.update(natural=raw,direct=est,delta=delta)
    for label,e in [('now',raw),('guess',est)]:
        output[label+'Gap'],output[label+'Next']=margin(raw,e)
    orig=base[:,:11]
    for label,step in [('base',np.zeros_like(base)),('ridge',output['prediction']),('scaled',simple)]:
        output[label+'Risk']=margin(orig,orig+step[:,:11])[0]
    first=b.color(score,q)
    output['eligible']=(first>=0)&(first==orig.argmax(1))&(output['baseRisk']>0)
    log('order',5,6)
    np.savez(D/'locked.npz',**output);log('done',6,6)
def score(q,s,first):
    x=dict(np.load(D/'locked.npz'));rows=q['cases']
    index=np.arange(len(rows));correct=index//8*2+index%2
    tab=[]
    for j,v in enumerate(rows):
        tab.append(dict(id=v['case_id'],family=v['family'],name=v['noun'],rank0=int(x['natural'][j].argmax()),
            predicted=int(x['direct'][j].argmax()),runner=int(x['nowNext'][j]),danger=int(x['guessNext'][j]),
            eligible=bool(x['eligible'][j]),raw=float(x['baseRisk'][j]),risk=float(x['ridgeRisk'][j]),
            dz=float(x['prediction'][j,11])))
    return dict(n=len(rows),eligible=int(x['eligible'].sum()),correct=int((x['natural'].argmax(1)==correct).sum()),
        predicted=int((x['direct'].argmax(1)==correct).sum()),lock=file_sha(D/'locked.npz')),tab,[]
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
