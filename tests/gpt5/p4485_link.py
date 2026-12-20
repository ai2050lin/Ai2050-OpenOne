"""Associate pre-intervention cross-name assignment with the *measured* real-vs-false donor advantage."""
import p4485_forecast as fc,p4485_cross as cr
from p4485_forecast import *
ROOT=BASE/'link';D=ROOT/'local';PF=ROOT/'preflight.json'
PARENT='209bd55e54b9d7fb0c82e252d9f28f559c58c64e84b6a16a4f2ab114564f772c'
def design():
    return init(__file__,'link','干预前的同属异名对齐能否判断哪一组真正受益',
        '两个名称的物种差在头输出矩阵后若能对齐，正确异名比同属错误异名更可能恢复原分差。',
        '按同属物种差与名称对应，比较旧嵌入、物名末位、物名加权值及原生输出投影和干预收益的符号。',
        'Exploratory after aggregate cross results. No fit, no sweep. Compare normalized upstream NP vectors '
        'with PN alias vs false at dyad level. Unit-contrast cosine score averaged over both forms and parts. '
        'Principle: can local positive alignment forecast advantage sign? Primary O vs raw term, spelling '
        'trigrams and 50 percent sign, require .05 gain with lower>0 and accuracy >=.60 vs majority on '
        'both panels. Report assignment, averages, and sign descriptively. Zero score abstains receives 1/2. '
        'Same held pairs as cross. CPU, static P4479 O matrix, no new forward, 600s.',
        cr.design()[1],dict(parent=PARENT),['p4485_forecast.py','p4485_read.py','p4485_cross.py'])
def prior():
    fc.prior();b.prior(cr);need(file_sha(cr.D/'index.json')==PARENT,'parent')
    prev.source(fresh,['questions.json','embeddings.npz','main_hs00.npy','main_hs15.npy','main_hs28.npy'])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def align(x):
    d=x[::4]-x[2::4];e=x[1::4]-x[3::4]
    dot=lambda a,b:(unit(a)*unit(b)).sum(1)
    return (dot(d[:264],e[264:])+dot(e[:264],d[264:]))*.5
def run(q,s):
    log=logger(D,600);log('before',0,5);save(D/'source.json',dict(questions=digest(q),parent=PARENT))
    rows=q['cases'];idx=cr.origin();data={}
    grams=[set(('#'+u['noun'].lower()+'#')[i:i+3] for i in range(len(u['noun']))) for u in rows]
    vocab={v:i for i,v in enumerate(sorted(set.union(*grams)))}
    x=np.zeros((len(grams),len(vocab)),dtype=np.float32)
    for i,g in enumerate(grams):x[i,[vocab[v] for v in g]]=1
    data['spelling']=align(unit(x));del x
    mat=np.load(fresh.D/'embeddings.npz')
    w=dict(zip(mat['keys'],f64(mat['vectors'])))
    data['embedding']=align(unit(np.stack([np.mean([w[u['ids'][j]] for j in u['spans']['N']],axis=0) for u in rows])))
    log('names',1,5)
    for j,l in enumerate([0,15,28]):
        m0=np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        col=np.array([v['pos'].index(max(v['spans']['N'])) for v in rows])
        data['hs'+str(l)]=align(unit(f64(m0[idx,col])))
        log('hs'+str(l),2+j,5)
    terms=[];projs=[]
    for l in HEAD:
        a=unit(np.load(cr.D/f'block{l}.npz')['natural'].astype(float))
        W=f64(np.load(paths.D/f'qkv{l}.npz')['o'])[:,:128]
        terms.append(a);projs.append(a@W.T)
    data['term']=align(np.concatenate(terms,1));data['output']=align(np.concatenate(projs,1))
    np.savez(D/'alignment.npz',**data);log('end',5,5)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(read(D/'source.json')==dict(questions=digest(q),parent=PARENT),'q')
    data=dict(np.load(D/'alignment.npz'));tab=[];stats=[];report={}
    y=center(np.load(cr.D/'scores.npy'))
    for label,a0,b0 in [('different',0,94),('same',94,264)]:
        g=(b0-a0)//2
        rows=q['cases'][a0*4:b0*4:4][:g];f=np.array([u['family'] for u in rows])
        x=y[a0*4:b0*4]
        def delta(z):return (
            z.reshape(2,g,2,2,-1)[:,:,0]-z.reshape(2,g,2,2,-1)[:,:,1]).transpose(1,0,2,3).reshape(g,-1)
        gain=(delta(x[:,cr.idx('alias')]-x[:,cr.idx('false')])*delta(x[:,0]-x[:,3])).sum(1)
        ref=read(cr.D/'conclusion.json')[label]['alias']['win']
        need(int((gain>0).sum())==ref,'sign')
        assignment={k:v[a0:b0].reshape(2,g).mean(0) for k,v in data.items()}
        mean=lambda x:flow.prev.ratio(x,np.ones(g),f)
        judge=lambda x:(np.sign(x)+1)/2
        result={};hits={}
        for k,t in assignment.items():
            h=judge(t*gain);hits[k]=h
            result[k]=dict(identity=mean(judge(t)),alignment=mean(t),predict=mean(h))
            stats.append(dict(panel=label,method=k,correct=float(judge(t).sum()),groups=g,
                  wins=ref,forecast=float(h.sum()),average=float(t.mean())))
        for j,row in enumerate(rows):
            tab.append(dict(panel=label,genus=row['genus'],family=row['family'],gain=float(gain[j]),
                **{k:float(t[j]) for k,t in assignment.items()}))
        hits['half']=np.full(g,.5);hits['majority']=judge(gain if ref>=g*.5 else -gain)
        net={k:mean(hits['output']-hits[k]) for k in ('term','spelling','half','majority')}
        report[label]=dict(scores=result,net=net,passed=result['output']['predict'][0]>=.6 and
                           all(v[0]>=.05 and v[1]>0 for v in net.values()))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
