"""P4540 - frozen local color-only protocol. No weight edits, no center access."""
from p4539_plan import (ROOT,HERE,BASE,OUT,MODEL,read,sha,require,source,check_write,check_phase,
                          model_revision,check_provenance,git)
import csv, sys, json, hashlib, os, time, platform
from pathlib import Path
import numpy as np
from collections import defaultdict
from datetime import datetime
from tokenizers import Tokenizer
R=BASE/'p4540'
PARENT='9efa188781249cce325c733163c4dd5ba7fa7a5ab9437e296b101fd543540cf9'
HEAD={28:6,30:5}
Z={31:13774,32:12687,33:16918}
ARMS=['F','H','H28','H30','Z','Z31','Z32','Z33','N9998','randH','randZ','rollH','rollZ',
      'H_self','H_alt','H_peer','H_other','H_far','F_self','F_alt','F_peer','F_other','F_far',
      'H_wrong','H_random','H_N','H_z31','H_z32','H_z33','H_peerDirect','F_peerDirect','reinsert']
DKEY=['self','alt','peer','other','far','peerDirect']
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def save(path,value):
    path.write_text(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def hashobj(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def tables(name,rows):
    with name.open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def controls():
    rng=np.random.default_rng(4539)
    def other(n,v):return int(rng.choice(np.delete(np.arange(n),v)))
    return {l:other(40 if l<31 else 17408,k)for l,k in {**HEAD,**Z}.items()}
def meta():
    require(sha(OUT)==PARENT,'P4539');p=read(OUT)['plan']
    a=source(4531,'material','questions.json');q=read(a)
    m=np.load(source(4534,'pairs','panel.npz'))
    require(sha(a)==p['inputs']['questions_sha256'] and p['snapshot']['hashes']['tokenizer.json']==sha(MODEL/'tokenizer.json'),'identity')
    return p,q,{k:m[k]for k in m.files}
def arrange(mode):
    p,q,m=meta();u=m['U'];z=m['gold'];g=m['gen'];fam=m['family'];P=m['pair']
    dev=mode=='pilot'
    subjects=np.unique(P[m['scope_dev'] if dev else m['scope_same']|m['scope_primary']])
    require(len(subjects)==(736 if dev else 943) and (m['dev'][subjects]==dev).all(),'pool')
    # Jasmine is a technical example outside pilot estimates. Never count twice.
    first=[61,62];others=[int(t)for t in subjects if t not in first]
    ids=[v for pair in p['inputs']['matched']for v in pair]
    ids+=u[others,:,:1 if dev else 2].ravel().tolist()
    owner={int(y):i for i,b in enumerate(u)for y in b.flat}
    owner.update({122:61,123:61,124:62,125:62})
    ix={v:i for i,v in enumerate(ids)}
    require(len(ix)==len(ids),'unique')
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    pos={t:k for k,t in enumerate(subjects)}
    # Only metadata enters donor matching. Do not rank by response.
    lengths=np.array([[len(q[int(x)]['ids'])for x in s[:,0]]for s in u])
    def cost(i,j):return (int(abs(lengths[i]-lengths[j]).sum()),int(j))
    ss=defaultdict(list);dd=defaultdict(list);far=defaultdict(list)
    for i in subjects:far[int(z[i])].append(int(i))
    for j,(x,y)in enumerate(P):
        if x not in pos or y not in pos or (not dev and not m['clean'][j]):continue
        l=ss if z[x]==z[y] else dd
        l[int(x)].append(int(y));l[int(y)].append(int(x))
    # Disjoint mutual pairs; unmatched remain in ablation, never enter donor contrasts.
    peer={}
    if not dev:peer={61:62,62:61}
    for i in sorted(others,key=lambda i:(len(ss[i]),i)):
        candidates=[j for j in ss[i]if j not in peer]
        if i not in peer and candidates:
            j=min(candidates,key=lambda j:cost(i,j));peer[i]=j;peer[j]=i
    def choose(i,pool):return min(pool,key=lambda j:cost(i,j)) if pool else -1
    jd={v['receiver']:v for v in p['inputs']['donors']}
    rows=[];donors=[]
    for k,v in enumerate(ids):
        i=owner[v];s=q[v];order=v%2
        require(tok.encode(s['text'],add_special_tokens=False).ids==s['ids'] and s['pos'][-1]==len(s['ids'])-1<64 and 'flower' in s['text'],'tokens')
        reg=int(v in u[i,1]) if v in u[i] else 2
        j=peer.get(i,-1);other=choose(i,dd[i]);outside=choose(i,[a for a in far[int(z[i])]if g[a]!=g[i]])
        def at(idx,r):
            if idx<0 or r>1:return -1
            return ix.get(int(u[idx,r,order]),-1)
        if v in jd:
            d=jd[v];a,b,c=[ix[d[w]]for w in ['same_other_name','rival_other_name','rival_same_register']]
            j=owner[ids[b]]
        else:a,b,c=at(i,1-reg),at(j,1-reg),at(j,reg)
        oside=at(other,(reg+1)%3 if i in first else 1-reg)
        fside=at(outside,(reg+1)%3 if i in first else 1-reg)
        donors.append([k,a,b,oside,fside,c])
        rows.append(dict(qid=v,subject=i,code=s['code'],name=s['name'],family=str(fam[i]),genus=str(g[i]),
            gold=int(z[i]),register=reg,order=order,partner=j,primary=bool(not dev and v in p['inputs']['primary_question_ids'])))
    require(sum(t['primary']for t in rows)==(0 if dev else 796),'main')
    for i,(k,a,b,o,f,c) in enumerate(donors):
        require(k==i and a>=0 and rows[a]['subject']==rows[i]['subject'],'own')
        if b>=0:require(donors[c][-1]==k and rows[b]['subject']!=rows[i]['subject'] and rows[b]['gold']==rows[i]['gold']and rows[b]['register']==rows[a]['register'] and rows[b]['genus']==rows[i]['genus'],'mutual')
    return rows,donors
SPEC=dict(scope='Offline P4539. No center. Qwen3-14B BF16. Existing exposed English color questions, no weights changed. Reversible diagnostic only. No held families opened.',
  timing='Each CUDA stage <=2400s, combined <=3h. 6 GiB D: budget above reserve, shared VRAM logged. CUDA sequential.',
  confirm='Primary binary: baseline minus joint two-head block, unique top-11 color score vs registration, one scientific NP2 per 796 primary species. Both flips reported. 5pp relevant; estimate paired 95% interval resampling entire families, require lower>0 and beat random and matched roll. Test .05 two-sided. Also report raw top-vocab token, ties, KL and full color scores. Not a free-generation or identity test.',
  power='Pilot planning .05 difference at .10 and .20 discordance. For eval also use pilot observed disagreement and family-cluster SE. Unpowered inferences remain ungraded. 12 Jasmine rows are examples only. Same pair for both recipients. Primary mediation diagnostic: distance of centered 11-score changes, effect peer-minus-alt on blocked less intact. Pair mean across both species and registers and orders; genus then family bootstrap. Pilot .10 L2 prechosen useful contrast. No unblinding of new labels.',
  conditions='Ablate B28/H6 and B30/H5 before O, z at 31/13774,32/12687,33/16918 before down. H is sequential. H_self,alt,peer,other,far,peerDirect clamp clean z concurrently at all three blocks with H still off. F_ versions leave heads intact. Missing donors left at recipient for computation only, excluded when scored. H_N restores clean 9998. z31..33 single restoration. N9998 downstream control.',
  counter='Uniform same-layer random unit/head controls. rollH/Z rotate actual O/down difference by 1 residual coordinate into control arm, H_wrong rotates self repair. Compare realized postprojection dose 5% per step, exclude unmatched from respective matched claim. H_random restores random clean products. Never modify prefix. All rows have no-op replay and explicit reinsertion, baseline matched to original activations. 11 group first tokens only, follow uncertain completions separately.',
  readout='White vs yellow C=mean and D=A-B; retain both response changes, external frozen QR selector and raw first vocabulary tokens. Negligible norm cutoff 1e-6, compare absolute and fractional recovery at norm >=0.1. Meaningful self recovery 20% and outperform wrong and random, interval lower>0. Mediation identity requires both directions, alias advantage >0.10, 95% lower>0 beyond intact donor shifts, both orders, compare matched donor doses and report missing. Do not promote if nuisance controls fail. Bootstrap 4000, seed 4540. Secondary unadjusted contrasts descriptive.')
def prereg(mode):
    check_write(R,6*2**30);p,q,m=meta();rows,don=arrange(mode)
    ctrl=controls()
    power=[check_phase(.05,len(rows)//2-6 if mode=='pilot'else 796,p_d=p)for p in [.10,.20]]
    require(all(r['pass']for r in power),'nominal power')
    h=BASE/'p4530/native/offline_plan.json'
    conf=read(source(4530,'native','offline_plan.json'))
    require(conf['snapshot']==p['snapshot'],'snapshot')
    prov=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),
              model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4539)
    require(not check_provenance(dict(provenance=prov)),'prov')
    return dict(phase=4540,mode=mode,provenance=prov,scope=SPEC,snapshot=conf['snapshot'],choices=conf['design']['choices'],
        arms=ARMS,controls={str(k):v for k,v in ctrl.items()},donor_order=DKEY,donors=don,items=rows,nominal=power,
        parent=PARENT,code={n:sha(HERE/n) for n in ['p4539_plan.py','p4540_base.py','p4540_cuda.py','p4440_order.py','p4508_local.py','p4469_cuda.py','p4530_base.py']},
        source={k:sha(source(n,st,k))for k,n,st in [('questions.json',4531,'material'),('panel.npz',4534,'pairs')]},
        software=[sys.version,np.__version__])
if __name__=='__main__':
    for phase in ['pilot','eval']:
        r,d=arrange(phase)
        print(phase,len(r),sum(v[2]>=0 for v in d),sum(x['primary']for x in r),controls())
