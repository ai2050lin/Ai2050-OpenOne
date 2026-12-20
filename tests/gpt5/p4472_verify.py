"""Local integrity audit and independent counts from raw measurements, P4472."""
import json,csv
import p4472_causal as c
from p4472_causal import (r,n,ps,np,BASE,read,file_sha,save,check_write,src,parent,need,digest,LS)
def records(mod):
    return [json.loads(x) for x in (mod.D/'case_results.jsonl').read_text('utf8').splitlines()]
def audit_stage(mod):
    folder=mod.ROOT;tag=folder.name
    pf=read(mod.PF)
    need(digest(mod.design()[0])==digest(read(folder/'plan.json'))==pf['plan_sha256'],'frozen '+tag)
    same=any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches'])
    need(not same,'duplicate')
    rec=dict(plan=pf['plan_sha256'],preflight=pf['preflight_id'],receipt=file_sha(mod.PF),
        matches=len(pf['matches']),historical=len(pf['historical_matches']),
        bytes=sum(x.stat().st_size for x in folder.rglob('*') if x.is_file()))
    ix=read(mod.D/'index.json')
    need(ix['run_id'] is None and ix['files']==src.inventory(mod.D) and ix['state']=='completed','inventory '+tag)
    rec.update(index=file_sha(mod.D/'index.json'),state=ix['state'],start=ix['start'],end=ix['end'])
    print(parent.now(),tag,rec['state'],flush=True)
    return rec
def first(raw,q):
    lookup={x:i for i,v in enumerate(q['design']['choices']) for x in v}
    return np.array([[lookup.get(int(v[11]),-1) if v[13]>v[14] else -1 for v in row] for row in raw])
def asfloat(d,name):
    return (np.load(d/(name+'.npy'),mmap_mode='r').view('uint16').astype('uint32')<<16).view('float32')
def check_ranks(rows,group):
    a=np.load(n.D/'layout.npz')
    ti=a['row'];slots=a['slot'];mate=a['mate']
    pairs=[(i,s+64-len(v['ids'])) for i,v in enumerate(rows) for s in v['spans']['P' if v['panel']=='organ' else 'N']]
    need(len(ti)==2992 and pairs==list(zip(ti,slots)) and np.array_equal(ti[mate],ti^1)
         and np.array_equal(slots[mate],slots),'mate')
    need(np.array_equal(mate[mate],np.arange(len(ti))),'reverse')
    report={};checks=read(n.D/'checks.json')
    for l in LS:
        m=asfloat(ps.D,str(l)+'M')
        z=asfloat(n.D,str(l)+'_z')
        dot=np.load(n.D/f'{l}_dot.npy',mmap_mode='r')
        col=np.load(n.D/f'{l}_col.npy')
        norm=np.einsum('ij,ij->i',m[mate]-m,m[mate]-m,dtype='float64')
        need(checks[str(l)]['identical']==m.size,'write count')
        ranks=np.load(r.D/f'rank{l}.npz')
        fixed={k:np.zeros(z.shape[1],dtype=float) for k in ['N','P']}
        aligned=np.zeros((len(ti),5));ix0=np.arange(len(ti))
        for i in range(0,len(ti),96):
            ii=ix0[i:i+96]
            delta=z[mate[ii]]-z[ii];value=delta*dot[ii]
            for name in fixed:
                fixed[name]+=value[group[name+'fit'][ti[ii]]].sum(axis=0,dtype=float)
            V=ranks['V'][ii]
            strength=np.abs(delta)*col
            need(np.all(np.diff(np.take_along_axis(strength,V,1),axis=1)<=0) and
                 np.all(np.diff(np.sort(V,axis=1),axis=1)>0),'order')
            cut=np.take_along_axis(strength,V[:,-1:],1)
            strength[np.arange(len(ii))[:,None],V]=-1
            need((strength<=cut).all(),'top512')
            aligned[ii,0]=value.sum(axis=1,dtype=float)
            aligned[ii,1]=value[:,ranks['N'][:64]].sum(1,dtype=float)
            aligned[ii,2]=np.take_along_axis(value,V[:,:64],1).sum(1,dtype=float)
            aligned[ii,3]=value[:,ranks['P'][:64]].sum(1,dtype=float)
            aligned[ii,4]=value[:,ranks['P'][0]]
        for k,v in fixed.items():need(np.array_equal(np.argsort(-v,kind='stable')[:512],ranks[k][:512]),'fixed rank')
        err=np.linalg.norm(aligned[:,0]-norm)/np.linalg.norm(norm)
        need(err<.01,'units')
        report[str(l)]=dict(error=float(err),unit=int(ranks['P'][0]))
        for name in ['new','Ptest']:
            v=group[name][ti]
            p=aligned[v].sum(0)/norm[v].sum()
            a0=read(r.D/'conclusion.json')[str(l)][name]
            need(np.allclose(p[1:4],[a0['N64'],a0['V64'],a0['P64']],rtol=1e-7),'local')
            report[str(l)][name]=dict(N64=p[1],V64=p[2],P64=p[3],P1=p[4])
        print(parent.now(),'B',l,'rank verified',flush=True)
    return report
def verify():
    check_write(BASE,2**20)
    stages={mod.ROOT.name:audit_stage(mod) for mod in MODS}
    need(stages['native']['index']==r.REF and stages['rank']['index']==c.REF,'parents')
    n.prior()
    q=read(n.D/'questions.json');rows=q['cases']
    need(q==read(ps.D/'questions.json')==n.data(),'selection')
    s=read(c.D/'selection.json')
    groups=r.groups(q,s)
    need(set(s['train']).isdisjoint(s['test']),'train')
    sizes={k:[int(v.sum()),len({rows[i]['pair'] for i in np.where(v)[0]})] for k,v in groups.items()}
    need([sizes[x] for x in ['new','Nfit','Pfit','Ptest','guard']]==[[88,25],[58,17],[84,14],[60,13],[394,64]],'splits')
    ranks=check_ranks(rows,groups)
    records0=records(c);raw=np.load(c.D/'scores.npy');pred=first(raw,q)
    gold=np.array([x['gold'] for x in rows])
    j=np.arange(len(rows));target=gold[j^1]
    need(len(rows)==len(records0) and np.array_equal(pred[:,0],gold),'gold')
    u=asfloat(c.D,'units')
    need(np.array_equal(u[:,0],u[:,13]) and np.array_equal(raw[:,0,:15],np.load(ps.D/'scores.npy')[:,0,:15]),'reset')
    ratio=raw[j,:,target].astype(float)-raw[j,:,gold]
    ref=raw[j^1,0,target].astype(float)-raw[j^1,0,gold]-ratio[:,0]
    shift=ratio-ratio[:,:1]
    for i,x in enumerate(records0):
        need(x['case_id']==rows[i]['case_id'] and x['first']==pred[i].tolist() and x['margin']==shift[i].tolist()
             and x['z']==u[i].tolist() and x['natural']==ref[i],'case')
    result=read(c.D/'conclusion.json')
    for panel,mask in groups.items():
        ids=j[mask]
        for a,arm in enumerate(c.ARMS):
            v=result[panel][arm]
            need(v['damage']==int((pred[ids,a]!=gold[ids]).sum()),'damage')
            if panel=='guard':continue
            success=pred[:,a]==target
            need(v['hit']==sum(success[ids]) and 2*v['both']==sum(success[ids]&success[ids^1]),'hit')
            beta=sum(shift[ids,a]*ref[ids])/sum(ref[ids]**2)
            need(abs(v['beta']-beta)<1e-10,'projection')
    pred0=read(c.D/'predictions.json')
    start=read(c.D/'start.json')
    need(start['predictions']==file_sha(c.D/'predictions.json') and
         stages['causal']['start']<=start['before']<=stages['causal']['end'],'pre')
    bad=groups['guard']&(pred[:,10]!=gold)
    for k,v in pred0.items():
        rank=sorted(j[groups['guard']],key=lambda i:-v['scores'][i])[:100]
        need(rank==v['high'] and sum(bad[rank])==result['risk']['captured'][k],'risk')
    report=dict(stages=stages,prior=n.REF,groups=sizes,ranks=ranks,causal_first=pred.size,
                impact_screen=result['pass_V512'],guard=result['risk'],local_only=True)
    need(stages['causal']['index']==w.REF,'word source')
    import re
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=read(w.D/'words.json')
    cols=[c.ARMS.index(k) for k in w.NAMES]
    actual=[]
    for i,(case,z0) in enumerate(zip(rows,records(w),strict=True)):
        need(case['case_id']==z0['case_id'] and z0['first']==pred[i,cols].tolist(),'name')
        golden=[]
        for k,tokens in enumerate(seq[i]):
            text=tok.decode(tokens,skip_special_tokens=False)
            need(z0['text'][k]==text and tokens[0]==int(raw[i,cols[k],11]),'actual')
            stop=re.search(r'["”\r\n]|<\|',text)
            color=text[:stop.start()].strip().lower() if stop else ''
            if color=='grey':color='gray'
            value=q['design']['colors'].index(color) if color in q['design']['colors'] else -1
            golden.append(value if value==pred[i,cols[k]] else -1)
        need(z0['actual']==golden and golden[0]==gold[i],'complete')
        actual.append(golden)
    actual=np.array(actual)
    count=0
    for name in ['known','organ','guard']:
        for order in ['NP','PN']:groups[name+order]=groups[name]&np.array([v['order']==order for v in rows])
    with (w.D/'pairs.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            k=w.NAMES.index(row['arm']);mask=groups[row['group']];hit=actual[:,k]==target
            need(int(row['n'])==sum(mask) and int(row['hit'])==sum(hit[mask]) and
                 int(row['wrong'])==sum(actual[mask,k]!=gold[mask]) and
                 int(row['bilateral'])==sum(hit[::2]&hit[1::2]&mask[::2]),'words')
            count+=1
    need(count==len(groups)*len(cols),'coverage')
    need(stages['causal']['index']==p.REF,'part source')
    g=read(p.D/'conclusion.json')
    ids=np.where(groups['organ'])[0]
    matrix=np.load(p.D/'scores.npy')
    A=matrix[np.arange(len(ids)),:,target[ids]].astype(float)-matrix[np.arange(len(ids)),:,gold[ids]]
    A-=A[:,:1].copy()
    F=first(matrix,q)
    track=asfloat(p.D,'units')
    need(np.array_equal(matrix[:,:2,:15],raw[ids][:,[0,5],:15]),'part decision')
    need(np.array_equal(track[:,[11,12],0],track[:,[0,1],0]),'factorial')
    for i,x in enumerate(records(p)):
        need(x['case_id']==rows[ids[i]]['case_id'] and x['margin']==A[i].tolist() and
             x['first']==F[i].tolist() and x['z']==track[i].tolist(),'part case')
    for name in ['organ','Pfit','Ptest','PtestNP','PtestPN']:
        mask=groups[name][ids];v=ref[ids][mask]
        for a,arm in enumerate(p.ARMS):
            y=F[:,a]==target[ids]
            need(g[name][arm]['hit']==sum(y&mask) and
                 g[name][arm]['both']==sum(mask[::2]&y[::2]&y[1::2]),'part hits')
            beta=v@A[mask,a]/(v@v)
            need(abs(g[name][arm]['beta']-beta)<1e-10,'part effect')
        for k,d in [('interaction',A[:,1]-A[:,11]-A[:,12]),('loss_control',A[:,14]-A[:,11]),
                    ('cost3274',A[:,1]-A[:,2])]:
            need(abs(g[name][k]['beta']-v@d[mask]/(v@v))<1e-10,'contrast')
    report.update(organ_interventions=F.size,conditional=g['conditional'],isolated=g['isolated'])
    report.update(code=file_sha(n.HERE/'p4472_verify.py'),complete=actual.size,word_rows=count,
                  bytes=sum(item['bytes'] for item in stages.values()))
    out=BASE/'verification.json'
    if not out.exists():save(out,report)
    need(read(out)==report,'receipt')
    print(report['complete'],report['bytes'],file_sha(out))
import p4472_words as w,p4472_parts as p
MODS=[n,r,c,w,p]
if __name__=='__main__':verify()
