"""A second reduction over recorded natural and intervened activations, no retraining."""
from p4549_base import *
def get(tab,part):
    with (D/part/'local'/(tab+'.csv')).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def eq(a,b):require(np.allclose(a,b,atol=1e-9,rtol=1e-9),str((a,b))[:160])
def audit():
    prev()
    active=['roster','discover','freeze','test','scored','contrast','isolated']
    index={k:verify(k) for k in active}
    for k in active:
        p=read(D/k/'offline_plan.json')
        require(p['receipt']is None and p['phase']==4549 and all(index[m]==v for m,v in p['dependencies'].items()),'lineage')
    obsolete={}
    for name in ['material','measure','solo','single','results']:
        path=D/name/'local/index.json';ix=read(path)
        require(ix['plan']==sha(path.parents[1]/'offline_plan.json')and ix['state']==('completed'if name=='results'else 'failed') and files(path.parent)==ix['files'],'retained')
        obsolete[name]=sha(path)
    for tab in ['causal.csv','byPair.npz','cases.json','selection.csv','heads.csv']:
        require(sha(D/'scored/local'/tab)==sha(D/'results/local'/tab),'changed outputs '+tab)
    x=cases()['eval'];rows=x['items'];n=len(rows)
    same=np.array([r['gold'][0]==r['gold'][1]for r in rows])
    require(n==726 and same.sum()==313,'population')
    aa=np.array([r['ids']for r in rows])
    head=read(D/'freeze/local/freeze.json')['heads']
    z=np.load(D/'test/local/field.npz')
    q=z['heads'];m=z['score'];actions=z['causal']
    checks=defaultdict(int)
    for k in z.files:require(np.isfinite(z[k]).all(),k)
    # No color labels enter target selection or native forward. Repeat the count by scalar lookup.
    LUT={v:i for i,words in enumerate(p['choices'])for v in words}
    primary=get('behavior','scored')
    def cut(tag,items):
        cand=np.array([t['key']=='same'for t in items]);plain=np.array([t['plain']for t in items])
        j=np.flatnonzero(dict(same=cand,different=~cand,all=cand|~cand,plain=plain,plainSame=cand&plain)[tag])
        a=[items[k]['genus']for k in j];freq={name:a.count(name)for name in set(a)}
        wt=np.array([1./freq[k]for k in a]);return j,wt/wt.sum()
    for c in primary:
        j,w=cut(c['group'],rows);r=int(c['reg'])
        scores=m[8*j[:,None]+4*r+np.arange(4)]
        y=scores[:,:,:11]
        gold=np.array([rows[t]['gold']*2 for t in j])
        ok=(y.argmax(-1)==gold)&((y==y.max(-1,keepdims=True)).sum(-1)==1)
        raw=np.array([[LUT.get(int(a[11]),-1)if a[13]>a[14]else -1 for a in a0]for a0 in scores])
        for k,arr in [('correct',ok),('fullCorrect',raw==gold)]:
            eq(int(c[k]),arr.sum());eq(int(c['both'if k=='correct'else 'fullBoth']),arr.all(1).sum())
            checks['behavior']+=2
        eq(float(c['rate']),w@ok.mean(1));checks['behavior']+=1
    seen=get('selection','scored');factors=get('factor','contrast')
    for c in seen:
        repeat=c['panel']=='repeat';r=int(c['reg'])
        pool=[rows[i] for i in x['rep']]if repeat else rows
        idx,w=cut(c['group'],pool)
        ix=(idx[:,None]+int(repeat)*n)*8+4*r+np.arange(4)
        a=sum(q[ix,l,h,s,0].astype(float)for l,h,s in head[c['model']])/8
        tests=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
        co=a@tests.T/4
        sign=np.sign(co[:,3])
        eq(float(c['rate']),w@((1+sign)/2));eq(float(c['odds']),w@co[:,3])
        eq(float(c['four']),w@(np.sign(a)==tests[3]).all(1))
        eq(float(c['perCue']),w@((1+np.sign(a)*tests[3]).mean(1)/2));checks['assignment']+=4
        if not repeat:
            row=next(b for b in factors if b['group']==c['group']and b['reg']==c['reg']and b['panel']==c['model'])
            shares=w@(co*co);shares/=shares.sum()
            eq(shares,[float(row[k])for k in ['position','list','cue','match']]);checks['factor']+=4
    keep=[rows[i]for i in x['keep']]
    require(np.array_equal(actions[:,0],m[(np.array(x['keep'])[:,None]*8+np.arange(8)).ravel()]),'native replay')
    require(np.array_equal(actions[:,0],actions[:,6])and not z['dose'][:,5,:,3].any(),'restore')
    names=read(D/'test/offline_plan.json')['design']['arms']
    for c in get('causal','scored'):
        idx,w=cut(c['group'],keep);r=int(c['reg']);arm=names.index(c['arm'])
        raw=actions if c['mode']=='native' else z['causalRead']
        t=raw[8*idx[:,None]+4*r+np.arange(4),:,:11].astype(float)
        t-=t.mean(-1,keepdims=True)
        dy=t[:,::2]-t[:,1::2]
        diff=dy[:,:,0]-dy[:,:,arm]
        num=(diff*dy[:,:,0]).sum((1,2))
        den=(dy[:,:,0]**2).sum((1,2))
        eq(w@num/(w@den),float(c['removed']))
        g=np.array([keep[i]['gold']for i in idx])
        i=np.arange(len(idx))
        margin0=diff.mean(1)
        eq(w@(margin0[i,g[:,0]]-margin0[i,g[:,1]])/2,float(c['drop']))
        ok=(t.argmax(-1)==np.tile(g,(1,2))[:,:,None])&((t==t.max(-1,keepdims=True)).sum(-1)==1)
        eq(int(c['lost']),(ok[:,:,0]&~ok[:,:,arm]).sum())
        checks['causal']+=3
    states=np.load(D/'isolated/local/single.npz')
    require(np.array_equal(states['ids'][-n:],aa),'single order')
    for v in get('trajectory','isolated'):
        a=states[v['kind']][-n:];j,w=cut(v['tag'],rows)
        u=a[j].reshape(len(j),4)
        eq(w@((u>1e-11)+.5*(abs(u)<=1e-11)).mean(1),float(v['rate']))
        eq(w@(u>1e-11).all(1),float(v['all4']))
        checks['single']+=2
    for v in get('isolated','isolated'):
        j,w=cut(v['tag'],rows)
        s=states['bilinear'][-n:][j,:8,:,int(v['reg'])].mean(1)
        eq(w@((s>1e-11)+.5*(abs(s)<=1e-11)).mean(1),float(v['rate']))
        checks['single']+=1
    for v in get('single','contrast'):
        if v['method']!='ridge':continue
        j,w=cut(v['group'],rows)
        params=[u for u in get('params','contrast')if u['model']==v['panel'] and u['reg']==v['reg']]
        ix=8*j[:,None]+4*int(v['reg'])+np.arange(4)
        pred=sum((q[ix,int(u['l']),int(u['h']),int(u['s']),0].astype(float)-float(u['center']))*float(u['weight'])for u in params)
        eq(w@(.5+.5*np.sign(pred)*[1,-1,-1,1]).mean(1),float(v['rate']))
        checks['singlePrompt']+=1
    runtime={}
    for k in ['discover','test']:
        text=(D/k/'local/output.log').read_text('utf8').splitlines()
        require('done 41/41' in text[-1],'log')
        runtime[k]={n:max(float(l.split(n+'=')[1].split()[0])for l in text) for n in ['elapsed_s','peak_MiB','shared_MiB']}
    result=dict(phase=4549,offline=True,archived=False,independentNode=False,prior=PREV,success=index,retired=obsolete,checks=checks,gpu=runtime,
        code={f.name:sha(f)for f in sorted(HERE.glob('p4549_*.py'))})
    dest=D/'final.json'
    if dest.exists():require(read(dest)==result,'manifest')
    else:
        check_write(D,2**20)
        save(dest,result)
    print(dict(checks),runtime,sha(dest),flush=True)
if __name__=='__main__':audit()
