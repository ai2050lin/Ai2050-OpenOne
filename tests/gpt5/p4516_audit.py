"""P4516. Independently re-address the scores by noun/form and refit slopes by explicit folds."""
from p4516_data import *
from p4516_matched import M16
from p4516_prefix import P16
def close16(v,h,eps=1e-9):
    need(abs(v-float(h))<=eps,'mismatch '+str((v,h)))
def crosscheck(q,log):
    tok={token:inv.HUES[i] for i,ids in enumerate(q['design']['choices']) for token in ids}
    lookup={};rows=readcsv16(C16);scores=readcsv16(T16)
    def use(key,s):
        need(key not in lookup,'repeat '+str(key))
        lookup[key]=s
    old=read(DG/'questions.json');all0=load15(old)
    for x,v in zip(old,all0):use((x['noun'],x['form']),v)
    ext=read(OD/'questions.json')
    import re
    for x,v in zip(ext,retrieve15(ext)):
        name=re.search('Plant name:\n([^\n]+)',x['text'])[1]
        form=2 if x['order']=='NP' else 4 if x['text'].endswith(SLOT)else 3
        use((name,form),v)
    fresh=read(D16/'questions.json');s=np.load(D16/'scores.npy')
    for r,v in zip(fresh,s):use((r['noun'],r['form']),v)
    for r in read(D16/'reuse.json'):need((r['noun'],r['form'])in lookup,'reuse')
    for x,v in zip(read(D16/'anchors.json'),s[-16:]):need(np.array_equal(lookup[x['noun'],x['form']][:15],v[:15]),'anchors')
    answers=defaultdict(dict);cornus=[];unique=set();hits=0
    for r in rows:
        frames=(1,4) if r['role'] in ('genus','last') else range(5)
        x=[lookup[r['name'],f]for f in frames];ans=[tok.get(int(v[11]),'?')if v[13]>v[14] else '?' for v in x]
        need(' '.join(ans)==r['answers'],'decode')
        for v,b0 in zip(x,r['yellowMinusWhite'].split()):close16(float(v[10]-v[9]),b0,6e-6)
        if r['role']in ('taxon','common','syn','vern'):
            ok=ans.count(r['reference']);need(ok==int(r['hits']),'reference')
            answers[r['taxon']][r['name']]=ok
            if r['role'] in ('syn','vern'):hits+=ok;unique.add(r['name'])
            if r['taxon'].startswith('Cornus '):cornus.append(ok)
    known={x['taxon']:x for x in readcsv16(V15)}
    sub=[k for k,v in answers.items() if len(v)>2];n=sum(min(answers[k].values())==5 for k in sub);before=sum(known[k]['stable']=='True' for k in sub)
    need((len(unique),hits,len(sub),before,n,sum(cornus),len(cornus))==(369,654,241,38,20,50,10),'recount')
    log('answers',2,5)
    # Refit the 72 gains separately by excluding one family and aggregating its SSE.
    d=defaultdict(list)
    for r in readcsv16(T16,'pairs.csv'):d[r['scope'],r['layout'],r['method']].append(r)
    for r in scores:
        data=d[r['scope'],r['layout'],r['method']]
        sy=0;gain=0
        for v in data:
            peers=[x for x in data if x['family']!=v['family']]
            beta=max(0,sum(float(x['xy'])for x in peers)/max(1e-12,sum(float(x['x2']) for x in peers)))
            close16(beta,v['beta']);gain+=beta*(2*float(v['xy'])-beta*float(v['x2']));sy+=float(v['y2'])
        close16(gain/sy,r['R'])
    # Build four main transfers directly from strings (no moment table).
    a=[v for v in readcsv16(A16)if v['status']=='ok' and v['kind']=='syn' and v['sameGenus']=='False' and v['name'].split()[1]==v['taxon'].split()[1]]
    by=defaultdict(list);members=defaultdict(set)
    for v in a:by[v['taxon']].append(v);members[v['genus']].add(v['taxon'])
    def c(name,f):
        x=lookup[name,f][:11].astype(float)
        return x-x.mean()
    gains={}
    for v in scores:
        if v['scope']!='preserved' or v['method']!='generic':continue
        fr,to=[1 if w=='NP' else 4 for w in v['layout'].split('_')]
        x=[];y=[];f=[]
        for r in a:
            scale=np.sqrt(len(members[r['genus']])*len(by[r['taxon']]))
            x.append((c(r['name'].split()[0],fr)-c(r['genus'],fr))/scale)
            y.append((c(r['name'],to)-c(r['taxon'],to))/scale);f.append(r['family'])
        x=np.stack(x);y=np.stack(y);f=np.array(f);p=np.zeros_like(y)
        for k in set(f):
            other=f!=k;p[~other]=x[~other]*max(0,(x[other]*y[other]).sum()/np.square(x[other]).sum())
        gain=float(1-np.square(p-y).sum()/np.square(y).sum());close16(gain,v['R']);gains[v['layout']]=gain
    log('refit',3,5)
    m=layout16();need(np.array_equal(join16(m),np.stack([lookup[k]for k in m['keys']])),'all scores')
    lens,_=native_weights(q)
    idx=np.unique(np.r_[np.arange(0,len(m['keys']),61),[i for i,(k,t)in enumerate(m['keys']) if k.startswith(('Corn','Linum','European Cornel'))]])
    signal=np.load(L16/'local'/'scores.npy',mmap_mode='r')
    # Spot-check 4 positions, every layer, through independent direct file indexing.
    limits=[];different=0;changed=0
    for l in range(41):
        sources=[np.load(d/f'hs{l}.npy',mmap_mode='r')for d in [DG,OD,RD,D16]]
        x=np.stack([sources[k][i]for k,i in m['idx'][idx]])
        flat=f64(x.reshape(-1,5120)).astype('f')
        w=lens(flat).reshape(len(idx),4,11)
        # Preserve discrepancy at the audit batch size, then match the original 768-row kernel.
        limits.append(float(np.max(abs(w-signal[l,idx]))))
        different+=int(np.count_nonzero(w!=signal[l,idx]))
        changed+=int(np.count_nonzero(w.argmax(-1)!=signal[l,idx].argmax(-1)))
        pieces=[]
        for u in range(0,len(flat),768):
            block=flat[u:u+768]
            parts=np.resize(block,(768,5120)) if len(block)<768 else block
            pieces.append(lens(parts)[:len(block)])
        out=np.concatenate(pieces).reshape(len(idx),4,11)
        if not np.array_equal(out,signal[l,idx]):
            # Match the exact row positions including the shorter trailing block.
            for bin0 in np.unique(idx//192):
                mask=idx//192==bin0;positions=idx[mask]-192*bin0
                vals=np.stack([sources[k][i]for k,i in m['idx'][bin0*192:bin0*192+192]])
                out[mask]=lens(f64(vals.reshape(-1,5120)).astype('f')).reshape(-1,4,11)[positions]
        need(np.array_equal(out,signal[l,idx]),'exact replay hs '+str(l))
    log('layers',4,5)
    return dict(new=len(fresh),reused=len(read(D16/'reuse.json')),aliases=len(unique),aliasHits=hits,species=len(sub),before=before,after=n,
        scoredInputs=len(m['keys']),originalAndAliasCornus=sum(cornus),refitRows=len(scores),readoutChecks=len(idx)*41*4,change=gains,
        batchDiagnostic=dict(rows=len(idx)*4,exactOriginal=True,maxAbsolute=limits,changedScores=different,changedArgmax=changed))
def main16audit():
    q=prior16();p=ROOT16/'audit.json';first=not p.exists()
    log=cpu_log(ROOT16) if first else lambda *a:None
    log('start',0,5)
    stages={root.name:check16(root) for root in [A16,G16,C16,L16,T16,M16,P16]}
    for root in [A16,G16,C16,L16,T16,M16,P16]:
        plan=read(root/'offline_plan.json')
        need(all(h==stages[k] for k,h in plan['inputs'].items()) and plan['snapshot']==q['snapshot'],'stages')
    log('stages',1,5)
    result=dict(phase=4516,parent=H16,scope=MODE15,receipt=None,code={p.name:file_sha(p)for p in sorted(HERE.glob('p4516_*.py'))},
        stages=stages,checks=crosscheck(q,log),gates=book(T16)['gates'],note='Same-host only. Positive name-conditioned score prediction, not botanical verification. Prefix and matched stages post hoc. One broad genus. No editing or general capacity measurement.')
    if first:save(p,result)
    need(read(p)==result,'audit drift')
    log('complete',5,5)
    print(parent.now(),file_sha(p),result['checks'])
if __name__=='__main__':main16audit()
