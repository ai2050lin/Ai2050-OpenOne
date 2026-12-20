"""P4520. Addressable flower information at and before the B29 value projection."""
from p4519_scale import *
BASE20=BASE19.parent/'p4520'
E20=BASE20/'end';G20=BASE20/'prefix';D20=G20/'local';X20=BASE20/'account'
M20=BASE20/'mapping';C20=BASE20/'color';N20=BASE20/'guard'
P19HASH='44f6546fb2c16b605b49bd30d5394b0b54903947dac3de9f58a39f4de2221654'
def prior20():
    check_write(BASE20,6*2**30)
    q=prior19()
    need(file_sha(BASE19/'audit.json')==P19HASH,'P4519')
    a=read(BASE19/'audit.json')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items()),'prior code')
    for k,v in a['stages'].items():need(check19(BASE19/k,k not in ('capture','jacobian'))==v,k)
    files15(D19,['gqa.npz','primary.npy'])
    return q
SPEC20=dict(scope='Pre-exposed P4519 flower inputs only. Qwen3-14B, zero-based. QK post rotary, H14,H10 share V group 2. No training, parameter changes, interventions or new biological data collection. Offline.',
 question='Where does within-genus value variation come from? Evaluate whether the final name token accounts for it before spending GPU. Reconstruct v=Wv gamma x / RMS at the last name position from hs29 relative pooled error <.01. Verify bare genus token identity. Pairs of equal token spans, same genus in 453 species of 38 evaluation families. Decompose signed shares relative to actual difference using symmetric split; average genus ratios. Genus-prefix V term must be exactly zero for identical causal prefix. If final-position share of V variation below .90 on either scientific layout for either head, acquire missing prefix states only. Otherwise stop duplicate acquisition.',
 account='Separate shared genus, all epithet tokens before final, final. Report initial embedding and projected block increments with inverse RMS isolated. Use exact native weights, signed shares, no claim of storage or necessity. Confirm 18 discovery/38 evaluation family disjointness. Other-name contrasts use same fixed taxa. Only discovery families train transforms.',
 test='Evaluate forward and reverse alias naming and same-color protection at fixed 453-candidate gallery. Score complete 11-color model differences for same-genus pairs across opposite prompt and name, separate from label accuracy. Compare static lexical, wrong pairing, native coordinate and shared baselines. Family-resampled intervals (4000). For candidate: .10 retrieval improvement over raw/lexical and strongest simple baseline, R>.10 with gains >.05 over wrong and reference, lower positive for gains in both directions and synonyms. Under 20 genera or 10 families descriptive. Reject if weaker or no protection evidence. No new blind claims.',
 budget='Existing CPU arrays, 900s each. Optional serial CUDA prefix capture if stage gate triggers: same verified P4517 BF16 prompts and batch; exact anchors all 30 levels, 2700s, 12 GiB free device, 6 GiB disk, 20 GiB reserve. Only data missing from parent. No central calls.')
def weight20(q):
    from safetensors import safe_open
    folder=grid.parent.MDL
    ix=read(folder/'model.safetensors.index.json')['weight_map']
    name='model.layers.29.'
    key=name+'self_attn.v_proj.weight';gamma=name+'input_layernorm.weight'
    path=ix[key]
    need(ix[gamma]==path and file_sha(folder/path)==q['snapshot']['hashes'][path],'B29')
    with safe_open(str(folder/path),framework='pt',device='cpu')as f:
        W=f.get_slice(key)[256:384,:].float().numpy().astype(float)
        W*=f.get_tensor(gamma).float().numpy().astype(float)
    return W,read(D17/'header.json')['eps']
def prefix20(p):
    def code(i,t):return tuple(p[i]['ids'][:t+1])
    last={(code(i,r['pos'][0])):i for i,r in enumerate(p)}
    need(len(last)==len(p),'unique end')
    addr=np.full((len(p),42),-1,np.int32);origin=[]
    for i,r in enumerate(p):
        for t in r['spans']['N']:
            a=code(i,t)
            if a not in last:
                last[a]=len(last);origin.append((i,t))
            addr[i,t]=last[a]
    need(len(origin)==9044 and (addr>=0).sum()==21136,'coverage')
    return addr,np.array(origin)
def pairs20(m,p,h,te):
    pairs=np.array([(a,b)for k,g in bygen17(m,te)for a,b in itertools.combinations(g,2)])
    n=np.array([len(v['spans']['N'])for v in p])
    i,j=pairs.T
    keep=n[h[i,0,0]]==n[h[j,0,0]]
    need(keep.sum()==719,'eligibility')
    return pairs[keep]
def genus20(m,p,h,k):
    mask=np.zeros((len(m['a']),2,42),bool)
    for j,v in enumerate(m['a']):
        for d in [0,1]:
            r=p[h[j,0,d]];g=p[k[j,0,d]]
            n=g['pos'][0]+1
            need(g['name']==v['genus'] and r['ids'][:n]==g['ids'][:n] and r['name'].split()[0]==v['genus'],'bare genus')
            mask[j,d,g['spans']['N']]=True
    return mask
def old20(m,p,l):
    out=np.empty((len(p),5120),dtype=np.uint16)
    a=m['idx'][[v['j']for v in p]]
    for r,d in enumerate([DG,OD,RD,D16]):
        fn=f'hs{l}.npy';files15(d,[fn])
        ix=np.flatnonzero(a[:,0]==r)
        out[ix]=np.load(d/fn,mmap_mode='r')[a[ix,1],0]
    return out
def groups20(m,pairs):
    a=defaultdict(list)
    for k,(u,v)in enumerate(pairs):a[group16(m,u)].append(k)
    return [(k,np.array(v))for k,v in a.items()]
def shares20(delta,parts,group):
    den=np.square(delta).sum(-1)
    coef=np.einsum('ijk,ik->ij',parts,delta)
    need(max(abs(parts.sum(1)-delta).ravel())<1.e-7,'closure')
    v=np.stack([coef[ids].sum(0)/den[ids].sum() for _,ids in group])
    fam=[k[0]for k,_ in group]
    draws=draw14(fam);stat=(draws@v)/draws.sum(1,keepdims=True)
    need(abs(stat.sum(1)-1).max()<1.e-7,'shares')
    return stat
def archive20(root,**arrays):
    path=root/'local'/'panel.npz'
    if sys.argv[1]=='local':np.savez(path,**arrays)
    with np.load(path)as f:need(set(f.files)==set(arrays) and all(np.array_equal(v,f[k])for k,v in arrays.items()),'panel')
def check20(root,full=True):
    p=read(root/'offline_plan.json');d=root/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==P19HASH,'receipt')
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'code')
    if full:need(v['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan20(q,fn,spec,deps=(),extra=()):
    return dict(phase=4520,scope=MODE15,receipt=None,snapshot=q['snapshot'],design=q['design'],parent=P19HASH,
       spec=spec,inputs={r.name:check20(r) for r in deps},code={f:file_sha(HERE/f)for f in ['p4520_base.py',Path(fn).name,*extra]},
       evidence='Pre-exposed P4516 + P4517 + P4518 + P4519. No new entity, blind test, parameter change or causal intervention. All native indices zero-based. English flower only.')
def stage20(root,calc,spec,deps=(),extra=()):
    need(sys.argv[1:]in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior20();plan=plan20(q,calc.__code__.co_filename,spec,deps,extra)
    d,ix=begin16(root,plan,first);log=cpu_log(d)if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'reduction')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check20(root),flush=True)
