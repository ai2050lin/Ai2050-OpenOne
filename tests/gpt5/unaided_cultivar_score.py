import shutil
import subprocess

from unaided_bilingual_score import extract
from unaided_cultivar_parts import COLORS,ENTRY,ROOT,MODEL,TEST,RULE,read,save,lines,write_lines

SHADES={'brown':('greenish brown','light brown','tan'), 'green':('medium green','bright green','light green'),
        'yellow':('medium yellow','golden yellow','golden','gold'), 'red':('deep red','dark red','bright red')}


def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    native=read(w/'native.json');assert native['exact']
    qs=lines(w/'questions.jsonl');data=lines(w/'native-answers.jsonl')
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short','--untracked-files=no'],cwd=ROOT)),
        model_path=str(MODEL),model_revision=native['weights'],seed=3206)
    rows=[]
    for q,r in zip(qs,data,strict=True):
        ids=r['generated_ids'];end=ids[-1] in native['eos'];s=tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)
        assert s==r['output'] and end==r['eos'] and q['case_id']==r['case_id']
        hue,lang,why=extract(s,end);basic=hue if lang=='English' else None
        simple=s.strip().casefold().strip('.').strip().replace('-',' ')
        target=q['expected'];values=dict(zip(COLORS,r['scores'],strict=True))
        qualifiers=SHADES.get(target,())
        subtype='truncated' if not end else ('basic' if basic else 'listed shade' if simple in qualifiers else
            'other/compound/expanded response')
        rows.append(dict(case_id=q['case_id'],noun=q['noun'],subject=q['id'],family=q['family_id'],part=q['part'],frame=q['frame'],
            expected=target,output=s,generated_ids=ids,eos=end,basic=basic,kind=subtype,listed_shade=simple in qualifiers and end,
            strict=(basic==target) if target is not None else None,scores=values,first_id=r['first_id'],first_text=r['first_text'],
            margin=values[target]-max(v for k,v in values.items() if k!=target) if target else None,provenance=prov))
    by={(r['subject'],r['part'],r['frame']):r for r in rows};frames=[]
    for f in (0,1):
        cells=[r for r in rows if r['frame']==f and r['expected']]
        hit=sum(r['strict'] for r in cells);assert len(cells)==6
        s_only=sum(by['kiwi' if r['family']=='kiwi' else 'berry',r['part'],f]['basic']==r['expected'] for r in cells)
        bare=sum(by['fruit',r['part'],f]['basic']==r['expected'] for r in cells)
        gg=lambda name:by[name,'outer flesh',f]['scores']['green']-by[name,'outer flesh',f]['scores']['yellow']
        delta=gg('hayward')-gg('hort')
        gates={'natural_end':sum(r['eos'] for r in cells)/6>=.9,'format':sum(bool(r['basic']) for r in cells)/6>=.85,
            'all_kiwi':all(r['strict'] for r in cells if r['family']=='kiwi'),'both_berry':all(r['strict'] for r in cells if r['family']=='strawberry'),
            'beats_species':(hit-s_only)/6>=.25,'beats_unnamed':(hit-bare)/6>=.25,'colour_margin':delta>=1}
        frames.append(dict(frame=f,n=6,strict=hit,species=s_only,unnamed=bare,D=delta,gates=gates))
    previous=[r for r in lines(TEST/'case_results.jsonl') if r['noun']=='kiwi']
    assert len(previous)==4
    write_lines(w/'case_results.jsonl',rows);save(w/'old-kiwi.json',previous)
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],objective=RULE['scope'],provenance=prov,
        cases=len(rows),eos=sum(r['eos'] for r in rows),strict_format=sum(r['basic'] is not None for r in rows),frames=frames,
        passed=all(all(f['gates'].values()) for f in frames),crop_families=2,interventions=0))
    roles={'old-kiwi.json':'evidence','native-answers.jsonl':'evidence','sources.json':'evidence','native.json':'reproducibility',
        'history.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'}
    roles.update(dict.fromkeys(native['files'],'native_field'))
    for n in read(w/'protocol.json')['analysis']['selection']['dependencies']:
        source=ROOT/n if '/' in n else ENTRY.with_name(n)
        shutil.copyfile(source,w/source.name);roles[source.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in roles.items()]))
    print('Scored',len(rows),'complete or explicitly truncated generations.',frames,flush=True)
