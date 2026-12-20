"""Local integrity and direct counting for P4471. Preserve stopped and failed statuses."""
import csv,json,re
import p4471_early as e,p4471_audit as a,p4471_paths as ps,p4471_panel as panel
import p4471_words as w,p4471_match as m
from p4471_early import BASE,check_write,file_sha,digest,need,save,read,src,np,HERE,parent
from tokenizers import Tokenizer
def get(mod):
    with (mod.D/'pairs.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def records(mod):
    return [json.loads(x) for x in (mod.D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
def verify():
    check_write(BASE,2**20)
    stages={}
    for mod in [e,ps,panel,a,w,m]:
        folder=mod.ROOT;tag=folder.name
        pf=read(mod.PF)
        need(digest(mod.design()[0])==digest(read(folder/'plan.json'))==pf['plan_sha256'],'frozen '+tag)
        same=any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches'])
        need(not same,'duplicate')
        rec=dict(plan=pf['plan_sha256'],preflight=pf['preflight_id'],receipt=file_sha(mod.PF),
            matches=len(pf['matches']),historical=len(pf['historical_matches']),
            bytes=sum(x.stat().st_size for x in folder.rglob('*') if x.is_file()))
        if mod==e:
            need(not mod.D.exists() and e.h.REF==file_sha(e.g.BASE/'verification.json') and
                e.h.REF!=file_sha(e.g.D/'index.json'),'precondition')
            rec.update(state='stopped_before_acquisition',reason='P4469 parent vs child index mismatch')
        else:
            ix=read(mod.D/'index.json')
            need(ix.get('run_id') is None and ix['files']==src.inventory(mod.D),'inventory '+tag)
            if mod==ps:need(ix['state']=='failed' and 'first parity' in ix['error'],'strict failure retained')
            else:need(ix['state']=='completed',tag)
            rec.update(index=file_sha(mod.D/'index.json'),state=ix['state'],start=ix['start'],end=ix['end'])
        stages[tag]=rec
        print(parent.now(),tag,rec['state'],flush=True)
    need(file_sha(e.h.BASE/'verified_all.json')==e.REF and file_sha(e.g.BASE/'verification.json')==e.h.REF,'sources')
    rows=read(ps.D/'questions.json')['cases']
    need(rows==e.data()['cases'],'material')
    pe=read(panel.D/'edges.json')
    mixed=[x for x in pe if x['latin'] and x['aliases'] and x['same'] and x['differing']]
    need(len(mixed)==4 and sum('Ranunculus sardous' in [x['A'],x['B']] for x in mixed)==1,'mixed')
    need(len({v[c] for v in mixed if v['genus']=='Rubus' for c in ['A','B']})==3,'rubus overlap')
    original=np.load(ps.D/'scores.npy');late=np.load(m.D/'scores.npy')
    need(np.array_equal(original[:,[0,2],:15],late[:,:2,:15]),'replay')
    table=records(w);tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=read(w.D/'words.json')
    y=np.array([z['gold'] for z in rows]);j=np.arange(len(y));goal=y[j^1]
    def first(x):
        lookup={k:z for z,vals in enumerate(e.data()['design']['choices']) for k in vals}
        return np.array([[lookup.get(int(v[11]),-1) if v[13]>v[14] else -1 for v in row] for row in x])
    f=first(original);ff=first(late)
    cols=[e.ARMS.index(k) for k in w.NAMES]
    words=[]
    for i,(source,z) in enumerate(zip(rows,table,strict=True)):
        need(source['case_id']==z['case_id'] and z['first']==f[i,cols].tolist(),'case')
        result=[]
        for k,tokens in enumerate(seq[i]):
            text=tok.decode(tokens,skip_special_tokens=False)
            need(text==z['text'][k] and tokens[0]==original[i,cols[k],11],'actual')
            term=re.search(r'["”\r\n]|<\|',text)
            value=text[:term.start()].strip().lower() if term else ''
            if value=='grey':value='gray'
            idx=e.HUES.index(value) if value in e.HUES else -1
            result.append(idx if idx==f[i,cols[k]] else -1)
        need(result==z['actual'] and result[0]==source['gold'],'word')
        words.append(result)
    words=np.array(words)
    count=0
    def delta(s):
        mg=s[j,:,goal].astype(float)-s[j,:,y].astype(float)
        return mg-mg[:,0:1]
    ref=(original[j^1,0,goal].astype(float)-original[j^1,0,y])-(original[j,0,goal].astype(float)-original[j,0,y])
    for mod,arr,names,raw in [(a,f,e.ARMS,original),(w,words,w.NAMES,None),(m,ff,m.ARMS,late)]:
        cases=records(mod)
        need(len(cases)==len(rows),'coverage')
        if raw is not None:
            change=delta(raw)
            for i,(x,r) in enumerate(zip(cases,rows,strict=True)):
                need(x['case_id']==r['case_id'] and x['first']==arr[i].tolist() and x['margin']==change[i].tolist(),'recompute')
        for r in get(mod):
            if r['arm'] not in names:continue
            mask=np.array([x['panel']==r['panel'] and r['group'] in ('all',x['order']) for x in rows])
            k=names.index(r['arm'])
            hit=arr[:,k]==goal
            need(int(r['hit'])==int(hit[mask].sum()) and int(r['n'])==int(mask.sum()),'hits')
            need(int(r['wrong' if mod==w else 'damage'])==int((arr[mask,k]!=y[mask]).sum()),'damage')
            if mod==w:
                need(int(r['bilateral'])==int((mask[::2]&hit[::2]&hit[1::2]).sum()),'both')
            elif r['panel']!='same':
                beta=change[mask,k]@ref[mask]/(ref[mask]@ref[mask])
                need(abs(beta-float(r['beta']))<1e-10,'projection')
            count+=1
    report=dict(stages=stages,code=file_sha(HERE/'p4471_verify.py'),local_only=True,
       question_count=len(rows),verified_arm_rows=count,verified_complete_decisions=int(words.size),mixed_edges=len(mixed),
       bytes=sum(z['bytes'] for z in stages.values()))
    out=BASE/'verification.json'
    if not out.exists():save(out,report)
    need(read(out)==report,'receipt')
    print(count,report['bytes'],file_sha(out))
if __name__=='__main__':verify()
