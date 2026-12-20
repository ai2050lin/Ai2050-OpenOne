"""CPU-only P4462 audit of selective write blocking and counts. Uses the already verified parent."""
import p4462_verify as v
import p4462_follow as h
import p4462_follow_score as sc
from p4462_follow import (np,Path,src,read,need,file_sha,digest,check_write,host,a,validate_plan,
                          D,ROOT,ARMS,TESTS,WHITE,PLAN,PF,e,u,w)
tab=v.tab

def checkpoints():
    for layer in range(35,40):
        with np.load(w.D/f'writes{layer}.npz') as f:att,mlp=f['attention'],f['mlp']
        with np.load(D/f'hs{layer+1}.npz') as f,np.load(w.D/f'hs{layer+1}.npz') as g:
            for k in ('unit','control'):
                if layer==35:
                    with np.load(w.D/'hs35.npz') as start:x=start[k]
                else:
                    with np.load(D/f'hs{layer}.npz') as prev:x=prev[k+'_both']
                need(np.array_equal(v.add(v.add(x,att),mlp),f[k+'_both']),'both')
                for arm in [s for s in ARMS if s.startswith(k+'_')]:
                    tag=arm.split('_')[1]
                    if tag=='free':continue
                    aa,mm=TESTS[tag]
                    if min(aa+mm)>layer:need(np.array_equal(g[k],f[arm]),'before '+arm)
            if layer==39:
                with np.load(w.D/'clamped.npz') as ref:need(np.array_equal(f['unit_both'],ref['unit35']),'exact direct')

def assess(q):
    g=tab(D/'groups.csv')
    rec=tab(u.D/'cases.csv')
    sub=np.array([i for i,x in enumerate(rec) if x['kept']=='True' and x['group']!='demo'])
    need(len(sub)==1452 and len(set(rec[i]['first'] for i in sub))==294,'population')
    colors=q['design']['colors']
    ids=q['design']['choices']
    tokens=sum(ids,[])
    mask=np.isin(tokens,ids[WHITE])
    summary=[]
    demo=[]
    highlights=[i for i,x in enumerate(rec) if (x['group']=='fixed' and x['frame']=='old0' and x['order']=='NP'
              and {x['recipient'],x['donor']}=={'peanut','pecan'}) or (x['group']=='demo' and x['frame']=='A' and x['order']=='PN')]
    need(len(highlights)==4,'examples')
    arms={k:u.D/(k+'_logits.npz') for k in w.ARMS+[s+str(j) for s in w.CLAMP for j in range(35,40)]}
    arms.update({s:D/(s+'_logits.npz') for s in ARMS if s not in ('base','unit_free','control_free','unit_both')})
    for name,path in arms.items():
        with np.load(path) as f:s,raw=f['scores'],f['raw'].astype(float)
        w0=raw[:,mask].max(1)
        c0=raw[:,~mask].max(1)
        m=w0-c0
        label=e.color(s,q)
        keep=label==WHITE
        need(np.array_equal(keep,(s[:,13]>s[:,14])&np.isin(s[:,11],ids[WHITE])),'labels')
        for i in highlights:
            demo.append(dict(recipient=rec[i]['recipient'],donor=rec[i]['donor'],order=rec[i]['order'],frame=rec[i]['frame'],
                first=rec[i]['first'],arm=name,W=w0[i],C=c0[i],M=m[i],top=int(s[i,11]),
                hue=colors[label[i]] if label[i]>=0 else ('tie' if s[i,13]==s[i,14] else 'other')))
        if name=='base':baseline=m
        if name=='unit':free=m;success=keep
        if name=='unit35':direct=m
        bad=sub[~keep[sub]]
        summary.append(dict(arm=name,n=len(sub),loss=len(bad),negative=int((m[bad]<0).sum()),
           zero=int((m[bad]==0).sum()),positive=int((m[bad]>0).sum()),tied=int((s[bad,13]==s[bad,14]).sum()),
           distinct_bad=len(set(rec[i]['first'] for i in bad)),delta=float(np.linalg.norm((m-baseline)[sub])/np.sqrt(len(sub))),
           rescued=int((keep[sub]&~success[sub]).sum()) if name!='base' else 0,
           added=int((~keep[sub]&success[sub]).sum()) if name!='base' else 0))
        if name.startswith('unit_'):
            for row in [x for x in g if x['arm']==name and x['subset']=='kept']:
                i=sub if row['group']=='pool' else np.array([k for k in sub if rec[k]['group']==row['group'] and rec[k]['frame']==row['frame']])
                x=(direct-free)[i]
                slope=np.linalg.lstsq(x[:,None],(m-free)[i],rcond=None)[0][0]
                need(np.isclose(slope,float(row['reversal'])) and int(row['losses'])==int((~keep[i]).sum()),'effect')
    src.write_csv(ROOT/'retained.csv',summary)
    src.write_csv(ROOT/'examples.csv',demo)

def main():
    check_write(ROOT,2**30)
    print('P4462 parent verification',flush=True)
    v.main()
    p,q,sel=h.design()
    need(p==read(PLAN) and file_sha(v.ROOT/'verification.json')==h.REF,'parent')
    pf=read(PF)
    need(digest(p)==pf['plan_sha256'] and validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in x['reasons'] and x['state'] in ('running','completed') for x in pf['matches']),'dup')
    host.reviewed(p,ROOT,pf['preflight_id'])
    idx=read(D/'index.json')
    need(idx['files']==src.inventory(D) and idx['state']=='completed' and idx['run_id'] is None,'artifacts')
    rt=read(D/'runtime.json')
    need(rt['snapshot']==q['snapshot'] and rt['plan']==file_sha(PLAN) and rt['receipt']==file_sha(PF),'runtime')
    need(read(v.ROOT/'verification.json')['runs'][-1]['end']<idx['start'],'serial')
    print('P4462 single write restoration and logit tests',flush=True)
    host.write(D,*sc.score(q,sel),first=False)
    checkpoints()
    assess(q)
    a.freeze(ROOT/'verification.json',dict(parent=h.REF,plan=digest(p),id=pf['preflight_id'],preflight=file_sha(PF),
         candidates=len(pf['matches']),historical=len(pf['historical_matches']),start=idx['start'],end=idx['end'],
         status=idx['state'],index=file_sha(D/'index.json'),verified_by=file_sha(Path(__file__)),
         retained=file_sha(ROOT/'retained.csv'),examples=file_sha(ROOT/'examples.csv'),
         scope='exploratory same data, CPU checks on same machine, no registration or upload'))
    print('all verified',file_sha(ROOT/'verification.json'))

if __name__=='__main__':main()
