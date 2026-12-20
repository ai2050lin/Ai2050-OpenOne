"""Same-machine reproduction for P4464, no access to held-out materials or to CUDA."""
import csv,json,time,re,sys
from collections import Counter
import p4464_material as m, p4464_run as r, p4464_decode as c, p4464_input as u,p4464_cross as j
import p4464_score as natural,p4464_decode_score as decoding,p4464_input_score as editing,p4464_cross_score as cross
from p4464_material import np,read,need,save,parent,host,src,HUES,digest,file_sha,f64,check_write
def bf(x):
    b=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((b+32767+((b>>16)&1))>>16).astype(np.uint16)
def csvread(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def raw(f):
    with np.load(f) as z:return dict(z)
def report(d):return read(d/'conclusion.json')
def verify():
    t=time.monotonic()
    path=m.ROOT/'verification.json'
    check_write(path.parent,2**25)
    info={}
    def log(i):
        elapsed=time.monotonic()-t
        print(parent.now(),f'audit {i}/10 elapsed={elapsed:.1f}s ETA={elapsed*(10-i)/max(i,1):.1f}s',flush=True)
    log(0)
    for n,mod in enumerate([m,r,c,u,j],1):
        p=mod.design()[0]
        idx=read(mod.D/'index.json')
        pf=read(mod.PF)
        host.reviewed(p,mod.ROOT,pf['preflight_id'])
        need(idx['state']=='completed' and idx['run_id'] is None and idx['files']==src.inventory(mod.D),'identity')
        if mod in (r,u,j):
            meta=read(mod.D/'runtime.json')
            need(meta['plan']==file_sha(mod.PLAN) and meta['receipt']==file_sha(mod.PF),'runtime')
        info[mod.__name__]=dict(start=idx['start'],end=idx['end'],index=file_sha(mod.D/'index.json'),
             files=len(idx['files']),plan=file_sha(mod.PLAN),receipt=file_sha(mod.PF),preflight=pf['preflight_id'])
        log(n)
    src0=read(m.D/'sources.json')
    need(src0==m.design()[1],'source plan')
    m.choose(src0,False)
    c.verify_data()
    q=c.prior()
    host.write(r.D,*natural.score(q),first=False)
    log(6)
    records=q['cases']
    mapping={x:k for k,v in enumerate(q['design']['choices']) for x in v}
    def scores(z):
        pref=z['scores']
        first=np.array([mapping.get(int(a[11]),-1) if a[13]>a[14] else -1 for a in pref])
        v=z['raw'].astype(float)
        cuts=np.cumsum([0]+list(map(len,q['design']['choices'])))
        return first,np.array([v[:,a:b].max(1) for a,b in zip(cuts,cuts[1:])]).T
    y=np.array([v['gold'] for v in records])
    tokenizer=natural.Tokenizer.from_file(str(parent.MDL/"tokenizer.json"))
    out=[]
    for g in ('pilot','main'):
        rawlog=np.load(r.D/f'{g}_logits.npy',mmap_mode='r')
        tokens=read(r.D/f'{g}_words.json')['tokens']
        top=scores(raw(r.D/f'{g}_base.npz'))[0]
        for k,tok in enumerate(tokens):
            line=f64(rawlog[k:k+1])[0]
            need(line[tok[0]]==line.max(),'top')
            unique=np.count_nonzero(line==line.max())==1
            need(top[k]==(mapping.get(tok[0],-1) if unique else -1),'tie')
            txt=natural.Tokenizer.decode(tokenizer,tok,skip_special_tokens=False)
            hue=re.split(r'["”\n\r]|<\|',txt,1)[0].strip().lower().replace('grey','gray')
            out.append(top[k]==y[len(out)] and hue==HUES[y[len(out)]])
    z=np.array(out[256:]).reshape(112,2,4,2)
    need(int(z.sum())==report(r.D)['main']['correct'] and int(z.all((1,2,3)).sum())==report(r.D)['main']['both'],'strict')
    log(7)
    split=c.folds(q)
    decoding.compute(q,split,False)
    pred=raw(c.D/'predictions.npz')
    truth=y.reshape(256,4,2)[:,0]
    need(np.array_equal(pred['truth'],truth) and len(set(zip(split,[r0['family'] for r0 in records[::16]])))==49,'split')
    def loss(name):
        return np.mean([-np.log(pred[name][a,b,truth[a,b]]) for a,b in np.ndindex(truth.shape)])
    best=min(map(loss,['prior','random','sham','surface','category','char','frequency']))
    need(abs(1-loss('primary')/best-report(c.D)['improvement'])<1e-10,'relative loss')
    log(8)
    sel=u.selection(q)
    need(sel==read(u.D/'selection.json'),'input selection')
    host.write(u.D,*editing.score(q,sel),first=False)
    change=raw(u.D/'updates.npz')
    original,update=u.rotations(q,sel)
    for k,v in dict(original=original,**update).items():need(np.array_equal(change[k],bf(v)),'bf16 '+k)
    tokens=set(sel['tokens'])
    hits=[len(tokens.intersection(a['ids'])) for a in records]
    active=[i for i,b in enumerate(hits) if b]
    need(max(hits)==1 and sel['active']==active and all(records[i]['name']=='common' for i in active),'alias support')
    need(read(u.D/'identity.json')==dict(equal_names=len(sel['swaps']),non_users=len(hits)-len(active),
         restored=True,full_vocab=rawlog.shape[1]),'identity')
    S={k:scores(raw(u.D/(k+'.npz')))[1] for k in u.ARMS}
    S['base']=scores(dict(raw=u.source('base','raw')[active],scores=u.source('base','scores')[active]))[1]
    for key,stats in report(u.D)['gates'].items():
        sub=[i for i,h in enumerate(active) if records[h]['stage']=='main' and records[h]['order']==key]
        av={arm:float((v[sub,9]-v[sub,2]).mean()) for arm,v in S.items()}
        net=(av['plus']-av['minus'])/2-max(abs(av[k]-av['base']) for k in ['random','wrong'])
        need(abs(net-stats['net'])<1e-9,'direction')
    log(9)
    sel=j.panel(q)
    need(sel==read(j.D/'selection.json'),'panel')
    host.write(j.D,*cross.score(q,sel),first=False)
    rec=raw(j.D/'native.npz')
    idx=np.array(sel['indices'])
    other=np.arange(len(idx))^1
    Z=u.source('B34','product')[idx][:,j.NINE]
    need(np.array_equal(rec['z'],Z),'unit identity')
    post=f64(rec['post']);write=f64(rec['write'])
    H=raw(j.D/'hs35.npz')
    for key,i0,i1 in [('base',False,False),('mlp',False,True),('residual',True,False),('all',True,True)]:
        need(np.array_equal(H[key],bf((post[other] if i0 else post)+(write[other] if i1 else write))),'addition '+key)
    for l in range(35,41):
        H=raw(j.D/f'hs{l}.npz')
        need(np.array_equal(H['base'],u.state(l)[idx,1]),'base')
        if l>=36:
            W=raw(j.D/f'write{l-1}.npz')
            need(np.array_equal(H['base'],bf(f64(bf(base+f64(W['att'])))+f64(W['mlp']))),'residual')
        base=f64(H['base'])
    bl={}
    for code in j.ARMS+j.CLAMP:
        first,values=scores(raw(j.D/(code+'.npz')))
        M=values[:,9]-np.delete(values,9,axis=1).max(1)
        bl[code]=(M,values-values.mean(1,keepdims=True),first)
    M,V,first=bl['base']
    norm=lambda a:float(np.linalg.norm(a)/np.sqrt(a.size))
    for x in csvread(j.D/'pairs.csv'):
        i=[n for n,h in enumerate(idx) if sel['groups'][n]==x['panel'] and
              x['order'] in ('pooled',records[h]['order']) and x['subset'] in ('all',records[h]['field'],HUES[y[h]])]
        margin,v,b=bl[x['arm']]
        need(len(i)==int(x['n']) and int(x['lost'])==int((b[i]!=first[i]).sum()),'loss count')
        for key,value in [('raw_change',margin[i]-M[i]),('M_error',margin[i]-M[other[i]]),('V_error',v[i]-V[other[i]])]:
            need(abs(norm(value)-float(x[key]))<1e-9,'transfer '+key)
    log(10)
    summary=dict(runs=info,verified=True,script=file_sha(j.Path(__file__)),scope='same host CPU, saved data, no independent GPU replay',
        checks=['plan','receipt','inventory','USDA join','first + complete','family exclusion','NLL',
                'BF16 rows','token exclusion','directions','post/write 2x2','transfer numerator','lost top1'],
        material=report(m.D),natural=report(r.D),decode=report(c.D),edit=report(u.D),cross=report(j.D))
    if not path.exists():save(path,summary)
    need(read(path)==summary,'audit')
    print('verified',file_sha(path))
if __name__=='__main__':verify()
