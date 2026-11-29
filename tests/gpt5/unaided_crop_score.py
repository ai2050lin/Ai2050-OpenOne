import shutil
import subprocess
import numpy as np
from unaided_crop_flesh import MODEL,ROOT,COLORS,read,save,lines,write_lines,file_sha
from unaided_bilingual_score import extract


def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    p=read(w/'protocol.json');meta=read(w/'native.json');qs=lines(w/'questions.jsonl')
    ans={r['case_id']:r for r in lines(w/'native-answers.jsonl')};fs={};dims=0
    for n,h in meta['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            as_fp=lambda x:(x.astype(np.uint32)<<16).view(np.float32)
            logits=as_fp(d['logits']);s=(as_fp(d['before20'])+as_fp(d['write20'])).view(np.uint32)
            assert np.array_equal(((s+0x7fff+((s>>16)&1))>>16).astype(np.uint16),d['after20']);dims+=s.size
            for j,cid in enumerate(d['ids'].tolist()):
                assert np.isfinite(logits[j]).all() and logits[j].argmax()==ans[cid]['generated_ids'][0]
                fs[cid]={k:float(logits[j,ix].max()) for k,ix in zip(COLORS,p['analysis']['selection']['choices'],strict=True)}
    assert len(fs)==len(qs)==len(ans)==20 and dims==20*4*5120
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short','--untracked-files=no'],cwd=ROOT)),
              model_revision=meta['weights'],model_path=str(MODEL),seed=3208)
    rows=[]
    shades={'henry':{'cream','cream-white','creamy white','yellow-white','off-white','pale yellow'},'spell':{'cream','cream-white','creamy white','yellow-white','off-white','pale yellow'},
            'molly':{'dark purple','deep purple','dark blue','almost black'}}
    for q in qs:
        cid=q['case_id'];r=ans[cid];tokens=r['generated_ids']
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert r['eos']==(tokens[-1] in meta['eos']) and r['output']==tok.decode(tokens[:-1] if r['eos'] else tokens,skip_special_tokens=False)
        assert r['first_text']==tok.decode(tokens[:1],skip_special_tokens=False)
        hue,lang,reason=extract(r['output'],r['eos']);basic=hue if lang=='English' else None
        rows.append({k:q[k] for k in ('case_id','id','frame','noun','family_id','expected','role','stage','entity')}|r|dict(basic=basic,format_reason=reason,
               correct=(basic==q['expected']) if q['expected'] else None,reference_shade=r['eos'] and r['output'].strip().strip('.').strip().lower() in shades.get(q['id'],set()),
               scores=fs[cid],provenance=prov))
    by={(r['id'],r['frame']):r for r in rows};cells=[]
    for crop,a,b,g,c,alias,source in [('potato','ken','molly','potato','pctrl','code','ken'),('sweet potato','bea','henry','sweet','sctrl','spell','henry')]:
        for f in (0,1):
            x,y,cat,sub,rename,orig=[by[k,f] for k in (a,b,g,c,alias,source)]
            good=lambda z:bool(z['eos'] and z['basic'] is not None)
            named_hits=int(x['correct'])+int(y['correct'])
            bare_hits=sum(cat['basic']==k['expected'] for k in (x,y))
            checks=dict(format=all(good(r) for r in (x,y,cat)),both_named=named_hits==2,better=(named_hits-bare_hits)/2>=.5,
                  exception_vs_controls=bool(good(y) and y['correct'] and good(cat) and good(sub) and y['basic'] not in (cat['basic'],sub['basic'])))
            target=y['expected'];other=x['expected'];gap=lambda z:z['scores'][target]-z['scores'][other]
            cells.append(dict(crop=crop,frame=f,named_hits=named_hits,bare_hits=bare_hits,checks=checks,passed=all(checks.values()),
                    alias_same_and_correct=bool(orig['correct'] and rename['correct']),rare=target,comparison=other,
                    rare_vs_common={r['id']:gap(r) for r in (x,y,cat,sub,rename)},rare_minus_control=gap(y)-gap(sub)))
    write_lines(w/'case_results.jsonl',rows);save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],provenance=prov,cases=len(rows),crop_pairs=2,
        new_free_generations=20,eos=sum(r['eos'] for r in rows),cells=cells,behaviour_pass=all(r['passed'] for r in cells),eligible_for_intervention=False,
        enough_independent_pairs=False,interventions=0))
    save(w/'validation.json',dict(tokenizations=len(qs),free_answers_and_end_verified=len(qs),full_vocab_first_argmax=len(fs),native_b20_coordinates=dims,
        common_physical_start=meta['start'],limitations='All four canonical entities belong to two crops. No head or single MLP unit measured.'))
    roles={n:'native_field' for n in meta['files']};roles.update({'native.json':'reproducibility','validation.json':'evidence','native-answers.jsonl':'evidence','sources.json':'evidence'})
    for n in ('history.json','registration.json','preflight.json'):roles[n]='reproducibility'
    for n in p['analysis']['selection']['dependencies']:
        src=ROOT/n;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    print('Checked raw answers, logits, all primary cells:',[x['passed'] for x in cells],flush=True)
