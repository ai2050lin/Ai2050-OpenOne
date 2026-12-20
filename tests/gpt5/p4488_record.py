"""Single-question centered product estimate, measured against live 2x2 deletion."""
from p4488_common import *
import p4488_single as single
ROOT=BASE/'record';D=ROOT/'local';PF=ROOT/'preflight.json'
ARMS=['base','self','oracle','single','shift','form','a','u','alias','false','replace','wrong',
      'donor','neighbor','pure','shared_oracle','only31','only32','only33','single9998']
L=len(ARMS);idx=ARMS.index
def design():
    return protocol(__file__,'record','单条花果问题上的部位乘积估计',
        '仅使用当前问题的两个 MLP 乘数及开发部位常数，可以重现四题交互删除的模型效应。',
        '先在开发属算均值。原生乘积上删除单问估计，对照真实四格、错位、分名称均值、另一名称和同属误配。保留全问与个体双差。',
        'Exposed P4487. Train pooled a,u per part on 47 dev genera. For each question subtract '
        '(a-dev_part_mean_a)*signed_dev_halfdiff_u plus symmetric term, separately at B31..33 last token, '
        'current layer live. Compare changes to P4487 four-cell mix deletion. Primary centered 11 hue score '
        'change single question AND interaction R>0.10 gain>=.05 lower>0 vs zero and 1-column rotation '
        'on both 85-genus forms. Rotation RMS .95..1.05. Require alias deletion vs wrong species alternative '
        'name same R and gain over wrong and zero for address. No true pair available for single. Other arms, '
        'down writes, component and B34/9998 diagnostic only. Exact natural and oracle replay top 15. '
        'Also preserve mean hs15 name, name K/V, terminal queries and attention masses for pre-outcome '
        'predictors. Bootstrap 4000 by family seed4475. CUDA 2700s,192 MiB.',
        dict(arms=ARMS,heads=[list(p) for p in HEAD.items()],layout='genus,arm,name,hue'),['p4488_single.py'],gpu=True)
def prior():parent_check()
def run(q,s):
    single.D=D
    single.run(q,s)
def compare(y,f):
    d={k:y[:,idx(k)]-y[:,0] for k in ARMS}
    score={}
    for k in ['single','form','alias','false','shift','a','u','shared_oracle','only31','only32','only33','single9998']:
        g=d[k];ref=d['oracle'];r='false' if k=='alias' else 'shift'
        score[k]=dict(zero=fitstat(ref,g,d['base'],f),control=fitstat(ref,g,d[r],f),projection=align(g,ref,f))
    return score
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x=np.load(D/'scores.npy');s0=np.load(transfer.D/'scores.npy')
    need(np.isfinite(x).all() and np.array_equal(x[:,0,:15],np.load(field.D/'main.npy')[:,:15]) and
         np.array_equal(x[:,0],x[:,1]) and np.array_equal(x[DEV:,2,:15],s0[:,2,:15]),'answers')
    dose=sum(np.load(D/f'dose{l}.npy').astype(float) for l in BLOCKS[:3])
    y=center(x);color=b.color(x.reshape(-1,16),q).reshape(TOTAL,L)
    tab=[];stats=[];rep={};f=fam(q)
    for l in HEAD:
        v=np.load(D/f'head{l}.npz')
        for k in ['k','v']:need(np.array_equal(v[k],v[k][np.arange(TOTAL)^4]),'name tokens')
    for panel,ix in panels():
        d=dose[ix].sum(0)
        r=dict(rms=(d/d[0])**.5,record=compare(y[ix],f),interaction=compare(cross(y[ix]).swapaxes(1,2),f),blocks={})
        r['rms']=r['rms'].tolist()
        for key,k in [('individual','single'),('identity','alias')]:
            r[key]=all(r[mode][k][base]['passed'] for mode in ['record','interaction'] for base in ['zero','control'])
        r['individual']=r['individual'] and .95<=r['rms'][1]<=1.05
        for l in BLOCKS[:3]:
            w=f64(np.load(D/f'write{l}.npy',mmap_mode='r')[ix])
            q0,w0=w[:,0],w[:,1]
            r['blocks'][str(l)]=dict(record=fitstat(q0,w0,np.zeros_like(q0),f)['R'],
                interaction=fitstat(cross(q0),cross(w0),np.zeros_like(cross(q0)),f)['R'])
        rep[panel]=r
        for i,k in enumerate(ARMS):
            t=color[ix,i];ref=color[ix,0]
            u=(y[ix,i]-y[ix,0]);oracle=y[ix,2]-y[ix,0]
            stats.append(dict(frame=panel,arm=k,flips=int((t!=ref).sum()),tokens=int((x[ix,i,11]!=x[ix,0,11]).sum()),
                changed_vs_oracle=int((t!=color[ix,2]).sum()),record=fitstat(oracle,u,u*0,f)['R'][0],
                interaction=fitstat(cross(oracle),cross(u),cross(u)*0,f)['R'][0]))
    for i,v in enumerate(q['cases']):
        tab.append(dict(case=v['case_id'],name=v['noun'],part=v['field'],family=v['family'],
                        **{k:int(color[i,j]) for j,k in enumerate(ARMS)}))
    return rep,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
