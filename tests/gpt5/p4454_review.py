"""Join both verified local P4454 runs. Descriptive breakdowns, never revise frozen decisions."""
import json
import p4454_contract as c
import p4454_follow as follow
import p4454_audit as audit
from p4454_metrics import hue
from p4454_contract import read,need,np,file_sha,cap,freeze,Path


def main():
    audit.report()
    q=follow.check_source(read(follow.PF)['preflight_id'])
    idx=read(follow.DEST/'index.json')
    need(idx['files']==follow.inventory() and idx['state']=='completed','follow-up integrity')
    rep,tbl=follow.evaluate(q)
    need(rep==read(follow.DEST/'conclusion.json') and tbl==[json.loads(l) for l in
         (follow.DEST/'case_results.jsonl').read_text(encoding='utf8').splitlines()],'supplement replay')
    p=read(c.DEST/'conclusion.json')
    colours=q['design']['colors']
    choices=q['design']['choices']
    tokens=[v for ids in choices for v in ids]
    rows=q['cases']
    gold=np.array([r['gold'] for r in rows])
    named=gold>=0
    item=np.array([r['item'] for r in rows])
    role=np.array([r['role'] for r in rows])
    ft=np.array([str(r['form'])+str(r.get('role_form',r['form'])) for r in rows])
    focus=np.isin(item,[0,6,9,17])
    with np.load(c.DEST/'natural_b34.npz',allow_pickle=False) as f:
        gate,up,prod=[f[k][0] for k in ('gate','up','product')]
        need(np.array_equal(cap.to_bits(cap.as_float(gate)*cap.as_float(up)),prod),'BF16 natural product')
        zs=[cap.as_float(x[:,9998]) for x in (gate,up,prod)]
    scores,gap,answers,top={},{},{},{}
    for directory,names in [(c.DEST,c.ARMS),(follow.DEST,follow.NAMES[2:])]:
        for name in names:
            with np.load(directory/(name+'.npz'),allow_pickle=False) as f:
                v=f['raw'].astype(float)
                a=f['scores']
            need(np.isfinite(v).all() and np.isfinite(a).all(),'finite')
            for j,ids in enumerate(choices):
                z=np.logaddexp.reduce(v[:,[tokens.index(i) for i in ids]],axis=1)
                need(np.max(abs(z-a[:,j]))<1e-5,'color score')
            scores[name]=a
            gap[name]=v[:,tokens.index(1151)]-v[:,tokens.index(5782)]
            top[name]=np.where(a[:,13]>a[:,14],a[:,11],-1).astype(int)
            answers[name]=hue(a,choices)
    def answer(k,i):
        h=answers[k][i]
        return colours[h] if h>=0 else ('noncolour' if top[k][i]>=0 else 'tie')
    def count(mask):
        return int(np.count_nonzero(mask))
    base=answers['base']
    original=named&(base==gold)
    masks={'all':named,'focus':named&focus,'whole':role==2,'anonymous':item<0}
    for key in ['00','01','10','11']:
        m=named&(ft==key)
        masks[key]=m
        masks[key+'_focus']=m&focus
        masks[key+'_outside_genera']=m&np.array([r['genus'] not in ('Citrullus','Dimocarpus','Malus','Fragaria') for r in rows])
        for col in sorted(set(gold[m])):
            masks[key+'_'+colours[col]]=m&(gold==col)
    for col in sorted(set(gold[named])):
        masks['all_'+colours[col]]=named&(gold==col)
    donor=read(follow.DEST/'reproducibility.json')['donor']
    need(count(named)==320 and np.array_equal(np.array(donor)[donor],np.arange(416)),'opposite parts')
    stats=[]
    for k,ans in answers.items():
        now=named&(ans==gold)
        lost=original&~now
        for label,m in masks.items():
            scored=bool(named[m].all())
            delta=gap[k]-gap['base']
            both=m&m[donor]&(role==0)&named
            pair_ok=now&now[donor]
            pair_was=original&original[donor]
            stats.append(dict(subset=label,arm=k,n=count(m),top_or_tie_changed=count(m&(top[k]!=top['base'])),
                strict_colour=count(m&(ans>=0)),ties=count(m&(top[k]<0)),noncolour=count(m&(top[k]>=0)&(ans<0)),
                correct=count(m&now) if scored else None,
                lost=count(m&lost) if scored else None,gained=count(m&now&~original) if scored else None,
                lost_to_colour=count(m&lost&(ans>=0)) if scored else None,
                lost_to_tie=count(m&lost&(top[k]<0)) if scored else None,
                lost_to_noncolour=count(m&lost&(ans<0)&(top[k]>=0)) if scored else None,
                objects_with_loss=len(set(item[m&lost])) if scored else None,
                pairs=count(both) if count(both) else None,both=count(both&pair_ok) if count(both) else None,
                pairs_lost=count(both&pair_was&~pair_ok) if count(both) else None,
                pairs_gained=count(both&~pair_was&pair_ok) if count(both) else None,
                mean_change=float(delta[m].mean()),rms_change=float(np.mean(delta[m]**2)**.5),
                rms_to_joint_swap=float(np.mean((gap[k][m]-gap['both'][m])**2)**.5)))
            s=stats[-1]
            if label in rep['stats'] and k in follow.NAMES:
                v=rep['stats'][label][k]
                need(all(s[t]==v[t] for t in ('correct','lost','gained')) and
                     abs(s['rms_to_joint_swap']-v['rms_to_both'])<1e-10,'follow-up counts')
            if label in rep['stats'] and k in c.ARMS:
                for t in ('correct','lost','gained','both','pairs_lost','pairs_gained'):
                    need(s[t]==sum(p['counts'][label[0]+'_'+label[1]+'_'+o][k][t] for o in ['NP','PN']),'base counts')
    pairs=[]
    for key,entry in rep['conditions'].items():
        a=p['cases'][key]
        i,j,l,h=a['rows']
        signed=[float((gap['off'][idx]-gap['base'][idx])*w) for idx,w in zip([i,j,l,h],[1,-1,-1,1])]
        need(sum(signed)==a['I']['off']-a['I']['base'],'exact four-term change')
        pairs.append(dict(key=key,A=rows[i]['noun'],B=rows[l]['noun'],A_skin=signed[0],minus_A_flesh=signed[1],
            minus_B_skin=signed[2],B_flesh=signed[3],delta=sum(signed),fraction=a['fraction'],
            **{k:v for k,v in entry.items() if k!='I'},**{'I_'+k:v for k,v in entry['I'].items()}))
    table=[]
    for i,r in enumerate(rows):
        data=dict(case_id=r['case_id'],noun=r['noun'],stage=r['stage'],frame_phrase=ft[i],order=r['order'],
                  part=r['phrase'],gold=colours[gold[i]] if named[i] else 'unscored',
                  gate=float(zs[0][i]),up=float(zs[1][i]),product=float(zs[2][i]))
        for k in ['base','off','off7339','off15287','drop3','keep9998','keep7339','keep15287','gate','up','both','drop51','rescue']:
            data[k+'_answer']=answer(k,i)
            data[k+'_top']=top[k][i]
            data[k+'_G']=gap[k][i]
        table.append(data)
    export={'effects.csv':stats,'follow_contrasts.csv':pairs,'responses.csv':table}
    files={k:audit.export(k,v) for k,v in export.items()}
    refs=[c.PF,c.PLAN,follow.PF,follow.PLAN,c.DEST/'index.json',follow.DEST/'index.json',c.OUT/'audit.json']
    proof=dict(phase=4454,scope=c.SCOPE,state='verified locally on same material and device',unique_inputs=len(rows),
        named_parts=count(named),unique_arms=len(scores),primary=p['primary'],primary_passed=p['passed'],
        followup={k:sum(x[k] for x in pairs if x['primary']) for k in ('matched','rescue')},
        references={str(x.relative_to(c.OUT).as_posix()):file_sha(x) for x in refs},tables=files,
        note='00/11 legacy, 01/10 crossed, first digit instruction plus suffix, second part wording. '
             'Ties lack a strict winner. Pair means both parts correct at fixed order within one item. '
             'Subgroups including reference white are descriptive. Replays not independent samples.',
        script=file_sha(Path(__file__).resolve()))
    freeze(c.OUT/'status.json',proof)
    print(proof['followup'],files)


if __name__=='__main__':main()
