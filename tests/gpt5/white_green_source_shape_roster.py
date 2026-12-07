"""Prepare discovery-only white comparison and inventory fresh-to-design green material."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode

from colour_community_coverage_audit import OUT as PRIOR, ATLAS, BEHAVIOR, SHAPE, PALETTE, stream
from green_source_shape_behavior import FRAMES, ARMS
from green_source_shape_technical import MDL, CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan, write_questions
from frozen_request_capacity import taxonomy, name_key


OUT = PRIOR.parent/'white_green_source_shape_roster_v1'
RUN = 'qwen14-white-green-source-shape-roster-v1'
METHOD = 'qwen14-white-green-source-shape-roster.v1'
RULES = {'white':'Use independently referenced white discovery objects, first prefer a qualifying old shape-by-name and two-frame same recall token; none are new independent confirmation.',
         'green':'Exclude every Phase 3689 noun, first sense and direct parent as a green rediscovery pair. Exposed old Atlas material remains discovery only.',
         'qualify':'Exactly two archived name-only frames; same actual color word and native token; >=.60 modal share in same reference color. Family-disjoint by exact noun, first noun sense and direct parent; no colour cues. Validate two English frames by tokenizer geometry.',
         'controls':'Four arms recall, copy, shape and gray archive foil. Equal total, terminal token, noun positions and attribute position, R/S differ at attribute token only, C/foil differ at archive-value token only.',
         'geometry_only':True,'maximum_per_colour':48}


def prepare(archive):
    query=[]
    for f,t in (('method',METHOD),('q','同词白色'),('q','档案抄白'),('q','同词绿色'),('q','white')):
        p=archive.request('/runs?'+urlencode({f:t,'limit':200}))
        if p['total']!=len(p['items']):
            raise ValueError('Incomplete archive search')
        query.append({'term':t,'ids':[r['id'] for r in p['items']]})
    if query[0]['ids']:
        raise ValueError('Exact material audit already registered')
    files={PRIOR:('protocol.json','conclusion.json','case_results.json','questions.jsonl'),BEHAVIOR:('protocol.json','materials.json','conclusion.json'),
           ATLAS:('protocol.json','case_results.jsonl'),SHAPE:('protocol.json','questions.jsonl','native-answers.jsonl')}
    verified={d.name:parent_receipt(archive,d,names) for d,names in files.items()}
    assert verified[PRIOR.name]['status']=='current_center_verified'
    save(OUT/'centre-search.json',{'queries':query,'parents':verified})
    plan=read(PRIOR/'protocol.json')
    if file_sha(MDL/'tokenizer.json')!=plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer differs')
    plan.update(title='白色同词对照题单与绿色独立补料的分词预查',objective='把十一色资料盘点落实为可执行的白色发现题与绿色补料容量。',
        principle='复用旧外部参照、已开放首词和物名形状对照，先找真实等长的四臂材料。',
        hypothesis='白色已测家族可组成同词回忆、抄写和形状对照的独立发现题单。',
        alternatives='分词或家族冲突压缩名单，或者已测常识回答不转移到新句式。',criteria=RULES['qualify'])
    selection={'parents':verified,'rules':RULES}
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(selection),selection=selection)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check=archive.preflight(plan)
    source=verified[PRIOR.name]['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Expected archive lineage missing')
    save(OUT/'preflight.json',check)
    reg=archive.start(check,RUN,'analysis_only','白色机制比较的部署前材料准备；同词绿色不复开失败门。',source)
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def build(tok,noun,colour,frame,phrases):
    template=FRAMES[frame]
    packet={}
    for arm in ARMS:
        attr='shape' if arm=='shape' else 'color'
        slot={'copy':colour,'foil':'gray'}.get(arm,'pending')
        prompt=template.format(noun=noun,slot=slot,scope=phrases[arm in ('copy','foil')],attr=attr)
        chat=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        start=chat.index(noun,chat.index('catalogue' if frame==0 else 'Catalogue'))
        span=[i for i,(a,b) in enumerate(x.offset_mapping) if a<start+len(noun) and b>start]
        attrs=[i for i,v in enumerate(x.input_ids) if tok.decode([v]).strip()==attr]
        if len(attrs)!=1:
            return None
        packet[arm]={'prompt':prompt,'input_ids':x.input_ids,'noun_span':span,'attribute_position':attrs[0],
                     'expected':{'recall':colour,'copy':colour,'foil':'gray','shape':None}[arm]}
    if len({len(r['input_ids']) for r in packet.values()})!=1 or len({r['input_ids'][-1] for r in packet.values()})!=1:
        return None
    if len({(tuple(r['noun_span']),r['attribute_position']) for r in packet.values()})!=1:
        return None
    diffs=lambda a,b:[i for i,(x,y) in enumerate(zip(packet[a]['input_ids'],packet[b]['input_ids'])) if x!=y]
    if diffs('recall','shape')!=[packet['recall']['attribute_position']] or len(diffs('copy','foil'))!=1:
        return None
    return packet


def audit():
    from transformers import AutoTokenizer

    tok=AutoTokenizer.from_pretrained(MDL,local_files_only=True,trust_remote_code=False)
    primary,_,taxonomy_ids=taxonomy()
    prior=read(BEHAVIOR/'materials.json')
    old_nouns={r['noun'] for r in prior['families']}
    old_senses={r['family'] for r in prior['families']}
    old_parents={p for sid in old_senses for p in taxonomy_ids[sid][1]}
    bins=defaultdict(list)
    for r in read(PRIOR/'case_results.json')['paired_open_noun_rows']:
        if r['same_reference'] and r['color'] in ('white','green'):
            bins[r['color']].append(r)
    records=[]
    manifest=[]
    summary={}
    for c in ('white','green'):
        blocked=Counter()
        taken=set()
        for r in sorted(bins[c],key=lambda r:(not r['shape_by_name'],digest([c,r['noun'],r['family_id']]))):
            noun=r['noun']
            sid=primary.get(noun.replace(' ','_'))
            parents=taxonomy_ids[sid][1] if sid in taxonomy_ids else ()
            family={f'noun:{noun}',f'sense:{sid}'} | {f'parent:{p}' for p in parents}
            word_cue=any(re.search(rf'\b{w}\b',noun) for w in PALETTE+['grey'])
            packets=[]
            if word_cue:
                state='explicit_colour_cue'
            elif sid is None or not parents:
                state='sense_or_family_missing'
            elif c=='green' and (noun in old_nouns or sid in old_senses or bool(set(parents)&old_parents)):
                state='used_in_green_phase_3689_or_direct_family'
            elif taken&family:
                state='shares_a_prioritized_family'
            else:
                packets=[build(tok,noun,c,i,tuple(phrases)) for i,phrases in enumerate(prior['wordings'])]
                state='ready' if all(packets) and all(len(x['input_ids'])+12<=96 for m in packets for x in m.values()) else 'layout_ineligible'
            if state=='ready' and blocked['ready']==48:
                state='reserve_geometry_eligible'
            blocked[state]+=1
            records.append(r|{'sense':sid,'parents':list(parents),'screen':state})
            if state=='ready':
                taken|=family
                for frame,packet in enumerate(packets):
                    for arm,x in packet.items():
                        manifest.append({'case_id':f'{c}-{sid}-{frame}-{arm}','colour':c,'family_id':sid,'frame':frame,'arm':arm,'noun':noun}|x)
        summary[c]={'archive_eligible':len(bins[c]),'counts':dict(blocked),'with_shape_by_name':sum(r['color']==c and r['screen']=='ready' and r['shape_by_name'] for r in records)}
    write_questions(OUT/'discovery-roster.jsonl',manifest)
    save(OUT/'case_results.json',{'candidates':records})
    save(OUT/'conclusion.json',{'summary':summary,'material_sha256':file_sha(OUT/'discovery-roster.jsonl'),
         'behavior_observations_added':0,'model_forwards':0,'gpu_seconds':0,'pinned':'Discovery roster only, pending new execution approval and independent sense review.'})
    print(summary,flush=True)


def main():
    checked_dir(OUT,96*2**20,operation='白绿同词发现材料预查')
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('Verified open archive metadata and local tokenizer only.\n',encoding='utf-8')
    files={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','runtime.log':'log'}
    files.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json','discovery-roster.jsonl'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in files.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(
        RUN,manifest,'completed','完成独立颜色材料容量预审；只做了 CPU 词义与分词检查。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
