"""Retest the observed pre-name discrepancy with fixed positions and two padding layouts."""
import argparse
import os
from pathlib import Path
import sys
import subprocess
from time import monotonic

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import free_red_white_alias_onset as old
from green_source_shape_technical import (CENTER,MDL,TOKEN_FILE,Center,Client,GpuLease,assert_closed,bounded_engine,
    checked_dir,digest,file_sha,read,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=old.HERE
OUT=HERE/'result/free_red_white_aligned_prefix_v1'
SCRIPT=HERE/'free_red_white_aligned_prefix.py'
METHOD='free-red-white-aligned-prefix.v1'
LIMIT=150
RULE=dict(
    exposure='Identical eight Nandina prompts from failed primary study. No new material exposed. Use additional 48 previously opened, training-disjoint genera only with exactly equal full token lengths, same real frame/organ and both aliases cue-free.',
    layout='Single GPU lease and one weight load per block. Process two batches of the same eight prompts, each with tensor width 208. Within each frame place both names at the same physical start as the longer name previously used. Shift all starts three columns left for layout 2. Use actual last nonpadding token and actual position_ids in both. No extra generated tokens. Max 150s GPU process.',
    technical='At each of the 41 boundaries require bit-identical before-name vector of the two different names with identical prefix in each layout. Require same-organ-prefix controls across flower/fruit for the first three readout sites, and exact equality to the previous native fields for original long-name rows whose layout is unchanged. Report actual first-token agreement for every arm, do not score a Nandina colour-switch demonstration unless both layouts reproduce both original first tokens. Cross-layout discrepancies are reported. No revised bit tolerance.',
    index='Five previously frozen readout positions. For index case first three consecutive layer boundaries where common-minus-Latin red/white direct margin >=0.5 in BOTH layouts; first boundary from which common>=.25 and Latin<=-.25 throughout in BOTH. Record source amounts, technical layout change on the same text, excursions, both frames and fruit. Never call this a layer of storage.',
    transfer=old.RULE['prediction']+' Additionally use equal full prompt token length and equal name token length to remove the observed padding confound. Insufficient strata stay missing; no pooled claim. All unequal-length cases retained as excluded and raw trajectories available in prior archive. All predictive gates otherwise unchanged.',
    baseline='Directions trained only from equal-layout, cue-free discovery alias pairs with final abs(delta)>=.5 in each organ/frame. Before evaluating any supplemental prediction, report actual fit size; require >=3 qualifying training genera and a majority direction (ties predict a half). Require 12 eligible evaluation genera and both direction counts >=3, in addition to inherited accuracy, gain and corrected sign test. No substitutions for omitted shape/copying or documentation.',
    resource='Approved under user delegated bounded routine research. Prior failed attempt used 29.6s. Combining that attempt and this maximum remains within 180s. Closed private center. No additional neural intervention.')


def launch():
    checked_dir(OUT,256*2**20,operation='前缀等位的红白复核')
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    assert not (OUT/'run-location.json').exists()
    assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
    previous=read(old.OUT/'run-location.json')
    record=Path(previous['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=cli.request('/runs/'+previous['run_id']+'/receipt?verify=true')
    assert receipt['receipt_sha256']==read(old.OUT/'technical-failure-receipt.json')['receipt_sha256']
    files={a['name']:a['sha256'] for a in receipt['artifacts']}
    assert all(file_sha(work/n)==files[n] for n in ('native.npz','questions.jsonl','conclusion.json','protocol.json'))
    plan=read(work/'protocol.json');acq=plan['acquisition']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    for root in (old.SRC,old.EXTRA,old.base.OUT,old.base.prior.OUT):
        selected=plan['analysis']['selection']['inputs'][root.name]
        old.base.parent(cli,root,list(selected['files']))
    qs=lines(work/'questions.jsonl');write_questions(OUT/'questions.jsonl',qs)
    sha=file_sha(OUT/'questions.jsonl');assert sha==file_sha(work/'questions.jsonl')
    policy=dict(rule=RULE,original_run=previous,source_sha=receipt['receipt_sha256'],source_fields=files['native.npz'],
                budget_seconds=LIMIT,method=METHOD,deps={p.name:file_sha(p) for p in (SCRIPT,old.SCRIPT,old.HTML)},search=file_sha(OUT/'centre-search.json'))
    save(OUT/'proposal.json',policy)
    code=file_sha(SCRIPT)
    plan.update(title='南天竹红白换名效应与前缀的双布局校准',objective=RULE['index'],principle=RULE['layout'],
        criteria=RULE['technical']+' '+RULE['transfer']+' '+RULE['baseline'],
        alternatives='Absolute column in the padded attention tensor, alias identity, word length, organ priors and later generic selection.',
        hypothesis='With two different, internally aligned layouts a real name-dependent red/white signal survives and a frozen direction transfers.',
        acquisition=acq|dict(code_sha256=code,entrypoint_sha256=code,environment_sha256=digest(old.layers.runtime_identity()),
                 generation=dict(script_args=['worker'],greedy_steps=1,batch=8,width=208,padding='two aligned fixed starts per frame')),
        analysis=dict(method_version=METHOD,selection=policy,code_sha256=code,scoring_sha256=digest(RULE),
                      required_artifact_roles=['questions','case_results','results','native_field','reproducibility','log']),entrypoint_sha256=code)
    validate_plan(plan);save(OUT/'protocol.json',plan);save(OUT/'preflight.json',cli.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=.75,
       archive_decision='new_acquisition',archive_reason='原题两名称左填充错开三列，同前缀技术失败；固定列并以再移动三列的布局复核，单模型单次加载。',
       archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return old.layers.routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def collect(work,qs):
    import torch as t
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    start=monotonic()
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            batches=[]
            bits=lambda x:x.contiguous().view(t.uint16).cpu().numpy()
            for shift in (0,3):
                ids=t.full((8,208),m.tok.pad_token_id,dtype=t.long,device='cuda');valid=t.zeros_like(ids,dtype=t.bool)
                starts=[];sites=[]
                for i,q in enumerate(qs):
                    n=len(q['input_ids'])
                    s=208-max(len(v['input_ids']) for v in qs if v['frame']==q['frame'])-shift
                    starts.append(s);ids[i,s:s+n]=t.tensor(q['input_ids'],device='cuda');valid[i,s:s+n]=True
                    sites.append([s+j for j in q['sites']])
                place=t.tensor(sites,device='cuda');row=t.arange(8,device='cuda')[:,None]
                pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                h=m.decoder.embed_tokens(ids);native=np.empty((8,41,5,5120),dtype='<u2')
                native[:,0]=bits(h[row,place])
                batches.append(dict(h=h,place=place,field=native,pos=pos,starts=starts,
                       mask=valid[:,None,None,:]&t.ones((208,208),device='cuda',dtype=t.bool).tril()))
            for b in range(40):
                with m.block(b) as layer:
                    for batch in batches:
                        h=batch['h'];q,k,v=m.qkv(layer,h,m.rope(h,batch['pos']));o=m.attention(layer,q,k,v,batch['mask'])
                        if b==39:
                            post=h+layer.self_attn.o_proj(o.reshape_as(h).contiguous())
                            batch['pre']=bits(post[row[:,0],batch['place'][:,-1]])
                        h=m.residual(layer,h,o);batch['field'][:,b+1]=bits(h[row,batch['place']]);batch['h']=h
                if b%5==0 or b==39:progress('Two aligned prefix layouts',b+1,40,start,m)
            for j,b in enumerate(batches):
                logits=m.logits(b['h'][row[:,0],b['place'][:,-1]].contiguous())
                np.savez_compressed(work/f'layout-{j}.npz',ids=[q['case_id'] for q in qs],hs=b['field'],pre=b['pre'],
                                    starts=b['starts'],first=logits.argmax(-1).tolist(),logits=logits[:,[1151,5782]].float().cpu().numpy())
        finally:m.close()


def make_pair(a,b,v1,v2,sites,cohort):
    mask=lambda r:r['actual_input'].replace('\nPlant: '+r['display']+'.','\nPlant: <name>.')
    assert mask(a)==mask(b) and a['refs']==b['refs']
    return dict(cohort=cohort,genus=a['genus'],taxon=a['noun'],frame=a['frame'],part=a['part'],
          ids=[r['case_id'] for r in (a,b)],prompts=[r['actual_input'] for r in (a,b)],answers=[r['answer'] for r in (a,b)],
          names=[r['display'] for r in (a,b)],first=[r['first'] for r in (a,b)],refs=a['refs'],sites=sites,latin=v1.T.tolist(),common=v2.T.tolist())


def evaluate(work,qs):
    src={r['case_id']:r for r in lines(old.base.prior.OUT/'questions.jsonl')}
    w=old.base.organ.matrix('lm_head.weight',[1151,5782])*old.base.organ.matrix('model.norm.weight')
    w=w[0]-w[1];eps=read(MDL/'config.json')['rms_norm_eps']
    decode=lambda a:old.decode(a,w,eps)
    previous=Path(read(Path(read(old.OUT/'run-location.json')['record'])/'review.json')['scratch'])
    with np.load(previous/'native.npz',allow_pickle=False) as orig:
        ref=orig['hs'];reference_first=orig['first']
    by={(q['frame'],q['part'],q['mode']):i for i,q in enumerate(qs)}
    layouts=[];technical=[]
    for layout in (0,1):
        with np.load(work/f'layout-{layout}.npz',allow_pickle=False) as z:
            assert z['ids'].tolist()==[q['case_id'] for q in qs]
            field=z['hs'];first=z['first'];pre=decode(z['pre']);starts=z['starts'];raw=z['logits']
        sameprefix=0;sameorgan=0;overlap=0
        for (k,p,m),i in by.items():
            if m=='latin':
                j=by[k,p,'common'];assert starts[i]==starts[j]
                assert qs[i]['input_ids'][:qs[i]['sites'][0]+1]==qs[j]['input_ids'][:qs[j]['sites'][0]+1]
                sameprefix+=int(np.array_equal(field[i,:,0],field[j,:,0]))
                if layout==0:overlap+=int(np.array_equal(field[i],ref[i]))
            if p=='flower':
                j=by[k,'fruit',m];sameorgan+=int(np.array_equal(field[i,:,:3],field[j,:,:3]))
        value=decode(field)
        stat=dict(layout=layout,prefix_pairs_exact=sameprefix,organ_pairs_exact=sameorgan,unchanged_long_exact=overlap if layout==0 else None,
                  first_equal=int(np.sum(first==reference_first)),starts=starts.tolist(),
                  native_margin_max_error=float(np.max(abs(value[:,-1,-1]-(raw[:,0]-raw[:,1])))))
        stat['passed']=sameprefix==sameorgan==4 and (layout!=0 or overlap==4)
        layouts.append((value,first,pre));technical.append(stat)
    if not all(t['passed'] for t in technical):
        write_questions(work/'case_results.jsonl',technical);save(work/'conclusion.json',dict(technical=technical,passed=False,reason='aligned prefix calibration failed'));return
    rows=[];index_summary=[]
    for (k,p,m),i in sorted(by.items()):
        if m!='latin':continue
        j=by[k,p,'common']
        prefix_signs={}
        match=all(v[1][t]==reference_first[t] for v in layouts for t in [i,j])
        for site,name in enumerate(old.SITES):
            higher=np.logical_and.reduce([v[0][j,:,site]-v[0][i,:,site]>=.5 for v in layouts])
            both=np.logical_and.reduce([(v[0][j,:,site]>=.25)&(v[0][i,:,site]<=-.25) for v in layouts])
            prefix_signs[name]=dict(first_three=next((h for h in range(39) if np.all(higher[h:h+3])),None),
                      persistent_separation=next((h for h in range(41) if np.all(both[h:])),None))
        for num,(v,f,pre) in enumerate(layouts):
            row=make_pair(src[qs[i]['case_id']],src[qs[j]['case_id']],v[i],v[j],old.SITES,f'index/layout{num}')
            row.update(layout=num,actual_first_in_layout=[int(f[i]),int(f[j])],pre_b39=[float(pre[i]),float(pre[j])],robust_onsets=prefix_signs)
            rows.append(row)
        index_summary.append(dict(part=p,frame=k,first_answers_reproduced=bool(match),onsets=prefix_signs,
                   layout_difference_max_by_site=np.max(abs((layouts[0][0][j]-layouts[0][0][i])-(layouts[1][0][j]-layouts[1][0][i])),axis=0).tolist()))
    old_pairs=[r for r in lines(old.base.OUT/'case_results.jsonl') if r['cohort']=='discovery']
    with np.load(old.SRC/'discovery-B39.npz',allow_pickle=False) as z:dy=dict(zip(z['ids'].tolist(),decode(z['y'])))
    prior={}
    for p in ('flower','fruit'):
        for k in (0,1):
            ds=[dy[b]-dy[a] for r in old_pairs for a,b in [r['ids']] if (r['part'],r['frame'])==(p,k)
                and len(src[a]['input_ids'])==len(src[b]['input_ids']) and src[a]['length']==src[b]['length'] and abs(dy[b]-dy[a])>=.5]
            prior[f'{p}/{k}']=dict(n=len(ds),sign=float(np.sign(sum(np.sign(ds)))))
    save(work/'matched-discovery.json',prior)
    ext={q['case_id']:q for q in lines(old.EXTRA/'questions.jsonl') if q['cohort']=='new'}
    answers={r['case_id']:r for r in lines(old.EXTRA/'case_results.jsonl')}
    values={}
    for shard in sorted(old.EXTRA.glob('fields-*.npz')):
        with np.load(shard,allow_pickle=False) as z:
            ids=z['case_ids'].tolist()
            if not any(c in ext for c in ids):continue
            vs=decode(z['hs']);positions=z['sites']
            for j,c in enumerate(ids):
                if c not in ext:continue
                assert c not in values and positions[j].tolist()==ext[c]['sites'] and src[c]['input_ids']==ext[c]['input_ids']
                assert src[c]['generated']==answers[c]['generated'] and src[c]['first']==answers[c]['first']
                values[c]=vs[j]
    lookup={(src[c]['genus'],src[c]['part'],src[c]['frame'],src[c]['mode']):c for c in ext}
    assert len(values)==len(lookup)==384 and len({g for g,_,_,_ in lookup})==48
    assert {g for g,_,_,_ in lookup}.isdisjoint(r['genus'] for r in src.values() if r['cohort'] in ('held','discovery'))
    for (g,p,k,m),a in sorted(lookup.items()):
        if m!='latin':continue
        b=lookup[g,p,k,'common'];sa,sb=src[a],src[b]
        assert values[a][0,-1]==values[b][0,-1]
        row=make_pair(sa,sb,values[a],values[b],old.SITES[2:],'extra')
        row['same_lengths']=len(sa['input_ids'])==len(sb['input_ids']) and sa['length']==sb['length']
        row['name_cues']=[r['hints']+r['explicit_hues'] for r in (sa,sb)]
        rows.append(row)
    panels={}
    for p in ('flower','fruit'):
        for k in (0,1):
            entries=[r for r in rows if (r['cohort'],r['part'],r['frame'])==('extra',p,k)]
            assert len(entries)==48
            clean=[r for r in entries if not any(r['name_cues'])]
            chosen=[r for r in clean if r['same_lengths']];eligible=[]
            for r in chosen:
                d=np.subtract(r['common'][-1],r['latin'][-1])
                if abs(d[-1])>=.5:eligible.append((r,d))
            y=np.array([np.sign(d[-1]) for _,d in eligible]);pr=np.array([np.sign(d[32]) for _,d in eligible])
            base=prior[f'{p}/{k}'];s=base['sign']
            sc=lambda sign:np.where(sign==0,.5,(sign==y).astype(float))
            acc=sc(pr);ctrl=sc(s);diff=acc-ctrl
            n=int(sum(diff!=0));wins=int(sum(diff>0));pv=min(1.,4*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
            sufficient=base['n']>=3 and len(y)>=12 and min(sum(y>0),sum(y<0))>=3
            rate=float(acc.mean()) if len(y) else None;gain=float(diff.mean()) if len(y) else None
            panels[f'{p}/{k}']=dict(clean=len(clean),equal_len=len(chosen),eligible=len(y),positive=int(sum(y>0)),baseline_fit=base,
                  accuracy=rate,gain=gain,adjusted_p=pv if sufficient else None,adequate=bool(sufficient),
                  passed=bool(sufficient and rate>=.75 and gain>=.1 and pv<=.05),
                  swaps=sum(set(a.strip().lower() for a in r['answers'])=={'red','white'} for r in chosen),
                  changed_words=sum(r['answers'][0]!=r['answers'][1] for r in chosen))
    write_questions(work/'case_results.jsonl',rows)
    save(work/'conclusion.json',dict(technical=technical,index=index_summary,panels=panels,passed=all(c['passed'] for c in panels.values())))
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    # Include measured layout and signal unavailable for the unequal-length comparison explicitly in the selector.
    html=old.HTML.read_text(encoding='utf8').replace('[r.names[1],r.part,r.frame+1]',"[r.names[1],r.part,r.frame+1,r.layout===undefined?(r.same_lengths&&!r.name_cues.some(a=>a.length)?'等长':'仅原场'):'布局 '+(r.layout+1)]")
    html=html.replace("r.first[i]","(r.actual_first_in_layout||r.first)[i]")
    (work/'replay-3d.html').write_text(html.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',old.json.dumps(rows,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')


def main():
    action=sys.argv[1]
    if action=='launch':return launch()
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS']);plan=read(OUT/'protocol.json')
    assert file_sha(Path(__file__))==plan['entrypoint_sha256'] and file_sha(qp)==plan['dataset']['questions_file_sha256']
    assert file_sha(old.HTML)==plan['analysis']['selection']['deps'][old.HTML.name] and file_sha(old.SCRIPT)==plan['analysis']['selection']['deps'][old.SCRIPT.name]
    qs=lines(qp)
    if action=='capture':collect(work,qs);return
    assert action=='worker'
    files=[]
    def keep(n,role):
        files.append(dict(path=n,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=files))
    for n in ('centre-search.json','proposal.json'):
        old.shutil.copyfile(OUT/n,work/n);keep(n,'reproducibility')
    print('Two aligned layouts 0/40, 8 original prompts, hard limit 150s.',flush=True)
    start=monotonic();subprocess.run([sys.executable,'-B','-u',__file__,'capture'],timeout=LIMIT,check=True);elapsed=monotonic()-start
    for k in (0,1):keep(f'layout-{k}.npz','native_field')
    print(f'GPU worker closed after {elapsed:.1f}s. Checking identical prefixes and archived comparison taxa.',flush=True)
    with threadpool_limits(limits=4):evaluate(work,qs)
    for n,role in [('matched-discovery.json','reproducibility'),('replay-3d.html','derived')]:
        if (work/n).exists():keep(n,role)
    summary=read(work/'conclusion.json');summary['gpu_worker_seconds']=elapsed;save(work/'conclusion.json',summary)
    print('Finished technical audit.',flush=True)


if __name__=='__main__':raise SystemExit(main())
