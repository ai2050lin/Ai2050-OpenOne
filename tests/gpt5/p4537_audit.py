"""Different arithmetic and integrity checks, same host. Never promotes exposed material to confirmation."""
import p4524_base
from p4537_grouping_v2 import *
from p4537_revised import *
from p4537_violet import *
def audit37():
    print(parent.now(),'source integrity',flush=True)
    q=prior37();roots=[A37,L37,I37,M37,T37,U37,F37,B37,C37,D37,V37,G37]
    stages={r.name:check37(r)for r in roots}
    for r in roots:
        spec=read(r/'offline_plan.json')
        need(spec['snapshot']==q['snapshot']and spec['design']==q['design']and
             all(stages[k]==v for k,v in spec['inputs'].items()),'frozen inputs')
    need(book(A37)['sources']==book(U37)['raw']==paths35(),'archives')
    failed=R37/'grouping'/'local';bad=read(failed/'index.json')
    # Preserve the failed run, log and all original hashes. The duplicate array may be pruned once identical.
    left=src.inventory(failed)
    need(bad['state']=='failed'and set(bad['files'])-set(left)<=set(['panel.npz'])and
         all(bad['files'][k]==x for k,x in left.items())and bad['files']['panel.npz']==file_sha(G37/'local/panel.npz')and
         bad['files']['conclusion.json']==file_sha(G37/'local/conclusion.json'),'recovery')
    old={v['code']:v for v in readcsv16(L37)};new={v['code']:v for v in readcsv16(U37)}
    need(set(old)<=set(new)and all(old[c]['explicit']==new[c]['explicit'] for c in old),'ledger')
    need({v['code']for v in readcsv16(M31)}-new.keys()==set(book(U37)['unresolved']),'identity')
    need(species37('Jasminum multiflorum (Burm. f.) Andrews')=='Jasminum multiflorum'and
         species37('Carex flaccosperma Dewey var. glaucodea (Tuck. ex Olney) Kük.')=='','rank')
    seenF=prev27()[0]
    deny={v['family']for _,v in parse35(N27/'local/cases.csv')if v['family']not in seenF}
    need(len(deny)==3 and not deny&{v['family']for v in new.values()},'family mask')
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    seen,_=histories35()
    for r in readcsv16(F37):
        members=[new[c]for c in json.loads(r['codes'])];aliases=json.loads(r['aliases'])
        left=int(r['mode'][0]);l=[int(v[r['level']])for v in members]
        need(len(set(l[:left]))==len(set(l[left:]))==1 and not l[0]&l[-1]and all(l),'disjoint')
        need(all(v['family']==r['family']and v['genus']==r['genus'] for v in members),'species')
        if aliases:
            one={j for x in members for j in tok.encode(x['taxon'],add_special_tokens=False).ids}
            two={j for x in aliases for j in tok.encode(x,add_special_tokens=False).ids}
            need(not one&two and len(set(aliases))==len(members),'aliases')
            if r['view']=='fresh':
                need(all(inv.mat.canon(x['taxon'])not in seen and x['old']=='False'and
                        not any(inv.mat.canon(u[0])in seen for u in json.loads(x['aliases']))for x in members),'fresh')
    print(parent.now(),'reconstruct all supports and tested conflicts',flush=True)
    hs=readcsv16(T37);mask=panel28(T37)['bound'];palette=list(inv.HUES)
    # Rebuild from tied maximum ids + all original winners, independently of stored prefix lists.
    ties={a:v for (h,a),v in zip(read(Z35/'local/items.json'),read(Z35/'local/maxima.json'))if not h}
    orig=panel28(E34)['obs'].reshape(-1,16)[:,11];bits=[];loose=[]
    for t,k in enumerate(orig):
        texts={tok.decode([tid],skip_special_tokens=False).strip().lower()for tid in ties.get(t,[int(k)])}
        z=sum(2**i for i,hue in enumerate(palette)if any(hue.startswith(v)or hue=='gray'and 'grey'.startswith(v) for v in texts))
        bits.append(z);loose.append(2047 if texts-set(palette)-{'grey'}else z)
    need(np.array_equal(np.array(bits).reshape(-1,4),mask),'prefix')
    V=np.array(loose).reshape(-1,4);G=panel28(G37);Q=panel28(C37);D=panel28(D37);m=panel28(M34)
    ids=m['gold'];gen=m['gen'];rng=np.random.default_rng(4537);check=[];summary={}
    for scope,(a,l)in frames37().items():
        for label,M in [('bound',mask),('freePrefix',V)]:
            raw=Q[label+scope];W=M[a];W=np.where((W&(W-1))==0,W,0)
            # Enumerate each pair of member indexes directly.
            equal=np.zeros(len(a),int);same=equal.copy()
            for i in range(l):
                for j in range(l,a.shape[1]):
                    A=W[:,i];B=W[:,j]
                    same|=np.bitwise_or.reduce(np.where(A==B,A,0),1)
                    equal|=np.bitwise_or.reduce(np.where((A[:,:,None]==B[:,None,:]).any(2),A,0),1)
            need(np.array_equal(same,D[label+scope][:,0])and np.array_equal(equal,raw[:,3]),'collisions')
            need((raw[equal>0,2]>0).all(),'conflict')
            if scope=='evalQuartet'and label=='freePrefix':
                z=G[label];parts=[]
                for j in [1,2,3]:
                    k,b=[u for u in [1,2,3]if u!=j]
                    parts.append(((W[:,0]==W[:,j])*(W[:,0]>0)*.5+(W[:,k]==W[:,b])*(W[:,k]>0)*.5))
                need(np.array_equal(z,np.stack(parts,1)),'pairings')
                # For ties among winners, compute the reciprocal by counting scores not below first place.
                rate=z.sum(-1);share=(rate.max(1)==rate[:,0])/(rate>=rate[:,0,None]).sum(1)
                data=defaultdict(lambda:defaultdict(list))
                for u,x in zip(a,share):data[gen[u[0]]][(ids[u[0]],ids[u[2]])].append(x)
                est=np.mean([np.mean([np.mean(x)for x in d.values()])for d in data.values()])
                row=next(v for v in readcsv16(G37,'pairs.csv')if v['scope']=='primary'and v['source']==label and v['view']=='joint')
                need(abs(est-float(row['share']))<1e-12,'weights')
            # Exact costs independently for a seeded sample, including zero-cost cases.
            picks=np.unique(np.r_[rng.choice(len(a),size=96,replace=False),np.flatnonzero(raw[:,2]==0)[:10]])
            if scope=='evalQuartet':picks=np.unique(np.r_[picks,45969])
            pool=np.arange(1,2047)
            for h0 in picks:
                I=a[h0];c,d=ids[I[0]],ids[I[l]]
                errors=np.zeros(len(pool),int)
                for h1,v in enumerate(I):
                    for color in M[v]:
                        errors+=((pool&color)==0 if h1<l else (pool&color)==color)
                keep=((pool>>c)&1)>((pool>>d)&1)
                need(errors.min()==raw[h0,2]and errors[keep].min()==raw[h0,1],'min cost')
            check.append(len(picks))
            summary[scope+label]=dict(same=int((same!=0).sum()),shared=int((equal!=0).sum()),fit=int((raw[:,2]==0).sum()))
    need(all(v['word']=='violet'for v in readcsv16(C35)if v['first']=='v')and book(V37)['actual']=={'violet':106},'word')
    payload=dict(phase=4537,parent=H36,snapshot=q['snapshot']['model_snapshot'],receipt=None,scope=MODE15,stages=stages,
        code={v.name:file_sha(v)for v in sorted(HERE.glob('p4537_*.py'))},repaired=len(new)-len(old),failed=file_sha(failed/'index.json'),jointShare=float(est),
        checkedCost=sum(check),statistics=summary,limit='Same-host archive and arithmetic. Conditional checks only. No held-out family opened, no GPU, no new generation, no edit.')
    dst=R37/'audit.json';emit28(dst,payload);print(parent.now(),file_sha(dst),len(stages),sum(check),float(est),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit37()
