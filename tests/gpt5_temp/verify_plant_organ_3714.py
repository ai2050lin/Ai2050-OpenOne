"""Independent formula audit and export of signed contributions of the frozen small groups."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
import plant_organ_colour_communities as m


def main():
    groups=m.read(m.OUT/'groups.json')['communities']
    qs={q['case_id']:q for q in m.lines(m.SRC/'questions.jsonl')}
    old={r['case_id']:r for r in m.lines(m.SRC/'case_results.jsonl')}
    cases={r['case_id']:r for r in m.lines(m.OUT/'case_results.jsonl')}
    registered=m.read(m.OUT/'conclusion.json')
    design=m.read(m.OUT/'protocol.json')['analysis']['selection']
    choices=design['palette']
    ids=sorted(set(sum(choices,[])))
    inds=[[ids.index(i) for i in group] for group in choices]
    weights=m.matrix('lm_head.weight',ids)*m.matrix('model.norm.weight')
    member_ids=sorted(set(sum(groups,[])))
    down=m.matrix('model.layers.39.mlp.down_proj.weight')[:,member_ids]
    eps=m.read(m.MDL/'config.json')['rms_norm_eps']
    rows={}
    for stage in ('discovery','held'):
        with np.load(m.SRC/(stage+'-B39.npz')) as f:
            selected=[i for i,s in enumerate(f['ids'].tolist()) if qs[s]['task']=='colour']
            a=m.unpack(f['a'][selected][:,member_ids])
            x=m.unpack(f['post'][selected])
            for j,i in enumerate(selected):
                key=str(f['ids'][i])
                q=qs[key]
                s=x[j]@weights.T/np.sqrt(np.mean(x[j]**2)+eps)
                v=np.array([logsumexp(s[grp]) for grp in inds])
                v-=v.mean()
                rows[stage,q['family_id'],q['mode'],q['frame'],q['part']]=(key,a[j],x[j],v)
    training=[]
    for (stage,genus,mode,frame,part),u in rows.items():
        if (stage,mode,frame,part)==('discovery','common',0,'fruit'):
            f=rows[stage,genus,mode,frame,'flower']
            native=np.subtract(old[u[0]]['color_scores'],old[f[0]]['color_scores'])
            training.append((u[1]-f[1],native-native.mean()-(u[3]-f[3])))
    mean_a=np.mean([a for a,_ in training],axis=0)
    offset=np.mean([o for _,o in training],axis=0)
    signed=[]
    pred_error=0.
    n=0
    for (stage,g,mode,frame,part),u in rows.items():
        if part!='fruit':
            continue
        f=rows[stage,g,mode,frame,'flower']
        mid=(u[2]+f[2])/2
        rms=np.sqrt(np.mean(mid**2)+eps)
        scores=weights@mid/rms
        weighted=np.stack([softmax(scores[idx])@weights[idx] for idx in inds])
        jac=(weighted-(weighted@mid)[:,None]*mid[None]/(len(mid)*rms**2))/rms
        jac-=jac.mean(0)
        vals=(jac@down)*(u[1]-f[1]-mean_a)
        ids_pair=[f[0],u[0]]
        signed.append(dict(stage=stage,genus=g,mode=mode,frame=frame,source_ids=ids_pair,
            signed_by_colour={c:[float(vals[i,member_ids.index(unit)]) for unit in groups[i]] for i,c in enumerate(m.COLORS)}))
        if stage=='held':
            rec=cases['|'.join(map(str,(g,mode,frame)))]
            assert rec['source_ids']==ids_pair
            pred_error=max(pred_error,float(np.abs(rec['predictions']['post']-(u[3]-f[3]+offset)).max()))
            n+=1
    assert n==88 and len(signed)==176 and pred_error<1e-9
    for tag,cell in registered['panels'].items():
        sel=[r for r in cases.values() if f"{r['mode']}-{r['frame']}"==tag]
        for method,stats in cell['metrics'].items():
            z=np.array([r['predictions'][method] for r in sel])
            y=np.array([r['native_target'] for r in sel])
            assert np.isclose(np.abs(z-y).mean(),stats['mae'],rtol=0,atol=1e-11)
        for colour,gr in cell['graph'].items():
            g=set(gr['members'])
            if g:
                obs=sum((k:=len(g&set(r['top_events'][colour])))*(k-1)//2 for r in sel)
                assert obs==gr['observed']
    m.write_jsonl(m.OUT/'signed-group-attributions.jsonl',signed)
    m.save(m.OUT/'verification.json',dict(held_pairs=n,source_pairs=len(signed),max_post_prediction_error=pred_error,
        checked_group_counts=44,checked_mae_cells=16,signed_columns_by_colour=dict(zip(m.COLORS,groups))))
    print(n,len(signed),pred_error,flush=True)


def archive():
    cli=m.Client(m.CENTER,token_file=m.TOKEN_FILE)
    prior=m.read(m.OUT/'server-receipt.json')
    m.save(m.OUT/'initial-receipt.json',prior) if not (m.OUT/'initial-receipt.json').exists() else None
    entries=m.read(m.OUT/'archive-files.json')['files']
    needed={'signed-group-attributions.jsonl':'derived','verification.json':'reproducibility','verification-script.py':'script'}
    m.shutil.copyfile(Path(__file__),m.OUT/'verification-script.py')
    spec={'schema':'research_test_files.v1','files':entries+[dict(path=n,role=r,retention='core') for n,r in needed.items()]}
    path=m.OUT/'verified-files.json'
    m.save(path,spec)
    receipt=cli.submit(prior['run_id'],path,'completed','同一次归档补齐冻结组逐成员的带符号归因与本机独立原值复算；没有新增原模型样本。',prior['manifest_sha256'])
    m.save(m.OUT/'server-receipt.json',receipt)
    m.readback(m.Center(m.CENTER,m.TOKEN_FILE),m.OUT,prior['run_id'],receipt)
    print('Read back',len(receipt['artifacts']),receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive()
    else:
        with threadpool_limits(limits=4):
            main()
