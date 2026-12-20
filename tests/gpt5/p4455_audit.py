"""CPU-only read-back of P4455 outputs. Post-hoc explanatory rows and frozen cell counts."""
import csv,json
from collections import Counter
import p4455_run as run
from p4455_run import p,src,metrics,D,ROOT,cap,read,file_sha,np,need,freeze,check_write,ARMS
from pathlib import Path

def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def audit():
    check_write(ROOT,64*2**20)
    q=run.review(read(p.PF)['preflight_id'])
    idx=read(D/'index.json')
    need(idx['state']=='completed' and run.inventory()==idx['files'],'panel read-back')
    report,cases=metrics.score(q,D)
    need(read(D/'conclusion.json')==report and [json.loads(x) for x in
         (D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]==cases,'panel full results')
    src.write_csv(D/'cases.csv',cases)
    cols=q['design']['colors']
    ids=q['design']['choices']
    vocab=sum(ids,[])
    mapper={v:col for col,group in zip(cols,ids,strict=True) for v in group}
    group_rows=[]
    observations=[]
    for split,expected in [('discovery',q['cases'][:192]),('evaluation',q['cases'][192:])]:
        root=D/split
        rows=read(root/'questions.json')
        need(expected==rows,'prompt alignment')
        with np.load(root/'before_b33.npz',allow_pickle=False) as f:
            last=f['hidden'][:,-1]
        with np.load(root/'states_32.npz',allow_pickle=False) as f:
            need(np.array_equal(last,f['states'][1,:,-1]),'B33 last position')
        with np.load(root/'states_40.npz',allow_pickle=False) as f, np.load(root/'base.npz',allow_pickle=False) as b:
            need(np.array_equal(f['states'][0,:,-1],b['states'][-1]),'final position')
        tab=[]
        for r in rows:
            tab.append({k:r[k] for k in ['case_id','stage','item','noun','form','order','role','phrase']})
        for arm in ARMS:
            with np.load(root/(arm+'.npz'),allow_pickle=False) as f:
                v=f['raw'].astype(float)
                a=f['scores'].astype(float)
                if arm!='off':
                    prod=cap.to_bits(cap.as_float(f['gate'])*cap.as_float(f['up']))
                    need(np.array_equal(prod,f['product']),'gate multiplication')
                else:need(not f['product'].any(),'off product')
                if arm=='base':
                    gate=f['gate']
                    up=f['up']
                if arm in ('swap_u','swap_g','swap_both'):
                    swap=np.arange(len(rows))^1
                    need(np.array_equal(f['up'],up if arm=='swap_g' else up[swap])
                       and np.array_equal(f['gate'],gate if arm=='swap_u' else gate[swap]),'branch swap')
                if arm=='mean_u':
                    center=cap.to_bits(np.asarray(report['selection']['u_mean']).reshape(-1))
                    need(np.array_equal(f['up'],np.tile(center,len(rows)//8)),'discovery mean')
            for j,tokens in enumerate(ids):
                recovered=np.logaddexp.reduce(v[:,[vocab.index(k) for k in tokens]],axis=1)
                need(max(abs(recovered-a[:,j]))<1e-5,'grouped logit')
            m=np.max(v[:,[mapper[k]=='white' for k in vocab]],axis=1)-np.max(v[:,[mapper[k]!='white' for k in vocab]],axis=1)
            for i,row in enumerate(tab):
                need(a[i,13]>=a[i,14] and a[i,13]>=max(v[i]),'top two')
                tok=int(a[i,11])
                if tok in mapper:need(a[i,13]==v[i,vocab.index(tok)],'native top')
                label=mapper.get(tok,'noncolour') if a[i,13]>a[i,14] else 'tie'
                row[arm]=label
                row[arm+'_M']=m[i]
                if split=='evaluation':
                    need(cases[i][arm+'_answer']==label and cases[i][arm+'_M']==m[i],'arm row')
        observations+=tab
        for phase in ['all','0','1']:
            for order in ['all','NP','PN']:
                for role in [0,1]:
                    pool=[r for r in tab if (phase=='all' or str(r['form'])==phase)
                        and (order=='all' or order==r['order']) and r['role']==role]
                    for code in ['white','other','none']:
                        sub=[r for r in pool if ('white' if r['base']=='white' else 'other' if r['base'] in cols else 'none')==code]
                        for arm in ARMS:
                            loss=[r for r in sub if r[arm]!=r['base']]
                            denom=Counter(r['item'] for r in sub)
                            num=Counter(r['item'] for r in loss)
                            rate=sum(num[i]/n for i,n in denom.items())/len(denom) if denom else None
                            rec=dict(split=split,form=phase,order=order,role=role,baseline=code,arm=arm,
                                n=len(sub),names=len(denom),changed=len(loss),changed_names=len(num),
                                named_rate=rate,changed_to_colour=sum(r[arm] in cols for r in loss),
                                changed_to_tie=sum(r[arm]=='tie' for r in loss),
                                changed_to_noncolour=sum(r[arm]=='noncolour' for r in loss),
                                white_gained=sum(r[arm]=='white' for r in loss))
                            if split=='evaluation' and order=='all' and code!='none':
                                stored=report['strict'][str(role)]['details']['-1' if phase=='all' else phase][code]
                                ref=stored['arms'][arm]
                                need((len(sub),len(denom),len(loss),rec['changed_to_colour'],rec['changed_to_tie'],rec['changed_to_noncolour'])
                                     ==(stored['rows'],stored['names'],ref['lost'],ref['flip'],ref['tie'],ref['other_token']),'counts')
                                need((rate==ref['fraction']) or abs(rate-ref['fraction'])<1e-12,'macro')
                            group_rows.append(rec)
    outputs={'counts.csv':group_rows,'answers.csv':observations}
    for k,items in outputs.items():src.write_csv(ROOT/k,items)
    refs=[src.PLAN,src.PF,src.D/'index.json',p.PLAN,p.PF,D/'index.json',D/'selection.json',D/'conclusion.json',
          *[ROOT/k for k in outputs],src.OUT.parent/'local'/'index.json']
    summary=dict(state='verified local only',no_publication=True,phase=4455,script=file_sha(Path(__file__).resolve()),
        refs={x.relative_to(src.OUT.parent).as_posix():file_sha(x) for x in refs},
        units={'B34':9998,'B33':report['selection']['target']},
        verification='Frozen evaluation scores, raw group and winning tokens, paired interventions, per-name loss by role.',
        white_by_role={k:v['passed'] for k,v in report['strict'].items()},path=report['path_pass'],
        note='No factual labels. Changes are relative to the base, not accuracy. None denotes a non-colour or tie baseline.')
    freeze(src.OUT.parent/'status.json',summary)
    print(len(observations),len(group_rows),summary['units'],summary['white_by_role'],summary['path'])

if __name__=='__main__':audit()
