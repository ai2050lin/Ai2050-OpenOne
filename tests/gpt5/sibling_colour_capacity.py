"""Find archived free responses and bound discovery capacity using genuine first tokens."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
import hashlib
import json
import shutil
import sys
from io import BytesIO

import numpy as np

from within_class_colour import (COLORS, OUT as SIB, SOURCE, ROOT, WN_SHA, Client, checked_dir,
    digest, file_sha, read, rows, save, taxonomy, validate_plan, write_lines)

OUT=SIB.parent/'sibling_colour_completion_capacity_v1'
ENTRY=ROOT/'tests/gpt5/sibling_colour_capacity.py'
METHOD='vg-sibling-complete-colour-capacity.v1'
WHY='对照片实物的已匹配发现物名，首次核查同一输入是否存有完整续写，以原生首 token 给两类相反行为的整对容量建立可证上界，再决定是否需要生成。'
RULE=dict(material='Only published discovery sister pairs in within_class_color_v1; use original material IDs and WordNet-3.0 taxonomy. Restrict both to artifact.n.01 or animal.n.01 via ordinary hypernyms. Omit plant and plant_part ancestry if present. Interpret only these two identifiable categories. Never use reserve outputs or holdout crop/species. Externally referenced pairs also require >=5 photos per child in the discovery audit. Membership and axes are independent of Qwen outputs. Classify modal colour from the original training photographs; one disjoint pair per direct parent. Report shared vs different child modal, distinct parents sharing modal colours, image-weighted label fractions and ambiguous instances. Does not identify a particular image colour. Local CPU only for the capacity analysis; under 192 MiB new disk. No new model generation or intervention in this protocol.',
    inventory='Query all accessible registered runs with exact source model snapshot via pagination; check tokenizer, receipt and available questions bytes. Disambiguate identical questions by exact native input token IDs, raw non-chat prefix, and source case ID or object identity when available. Accept equivalent question rows with same token IDs even if renamed, but report differing prompt text if present. Look up original result rows for exact matches, never infer completion from a one-token field. Search all target matches only in available nonsealed records (do not parse reserve outcomes). Verify artifact SHA and length; report missing or unreadable files and scope. Other panels with model-identified real nonplant inputs, multiple frames and fixed part/instance tracked via metadata and previous reports; changed attribute/location and supplying factual rows do not constitute rephrases. Document unindexed/private-unavailable data. Parent first-token equivalence and completeness are independent.',
    label='A complete answer must be a single English basic colour after stripping whitespace and folding ASCII case; grey=gray. Must have generation to EOS, ID sequence, original unrestricted top token and original bare prompt. Retain extra prose, multiple colours, punctuation, EOS/truncation/unknown separately. First-token bound: canonical ASCII colour spellings can only extend an initial token if it is empty whitespace or it starts that spelling after leading whitespace; an entire spelling may already have trailing whitespace. Initial special tokens incompatible with any nonempty answer. Use casefold and remove grey alias only after prefix comparison. Decode tokenizer and validate first tokens from parent. Uninspectable decoding, byte fallback or ambiguous special identity: unconstrained upper bound. Each admissible set is NECESSARY not sufficient for an exact complete word. Propagate missing stop status as missing. Parent is one greedy step, not a complete response.',
    capacity='For four slots A0 B0 A1 B1, name pattern requires A0=A1 and B0=B1, A!=B. Wording pattern requires A0=B0 and A1=B1, frame0!=frame1. Count actual and possible independent direct parents per pattern, across all 11 colours and separately predetermined white/yellow. Missing completion -> unknown, never failure. Report per-pattern upper bounds via intersections of possible per-slot colours; exhaustive equivalent enumeration for validation. Discovery gate >=8 in EACH pattern on same panel, >=26 eligible distinct families (the earlier .35/discordance .40 precision screen), plus sufficient distinct families to support both without double-counting; max-flow equivalent feasible disjoint assignments. If upper bound below either threshold, completed wider sampling of the SAME exact prompts cannot meet that gate at the named original precision/decoding. Preserve ceiling conditions, endpoint format, lack of independent confirmations. When all upper bounds pass but measured cases missing, preregister new greedy continuation separately with exact original geometry and top token before interpreting; no recapture of full residuals. Else do not launch GPU just for this endpoint. Continuous margin must be a separate prospective hypothesis.')


def suite():
    matched=read(SIB/'matching-before-outcomes.json')
    pairs=[p for p in matched['pairs'] if p['stage']=='discovery']
    idx,syn,_,_=taxonomy()
    @lru_cache(None)
    def ancestors(off):
        return {off}.union(*(ancestors(k) for k in syn[off][1]))
    allowed={idx['artifact.n.01'],idx['animal.n.01']}
    banned={idx[x] for x in ('plant.n.02','plant_part.n.01') if x in idx}
    records={}
    for line in (SIB/'case_results.jsonl').open(encoding='utf8'):
        if '"stage":"discovery"' not in line.replace(' ',''):continue
        r=json.loads(line)
        if r.get('stage')=='discovery' and 'photo_images' in r:records[r['id'],r['frame']]=r
    chosen=[];report=[]
    for p in pairs:
        children=[p['a'],p['b']]
        trees=[ancestors(idx[s]) for s in children]
        sizes=[records[s,0]['photo_images'] for s in children]
        reason='outside frozen artifact/animal scope' if any(not t&allowed or t&banned for t in trees) else 'under 5 photos' if min(sizes)<5 else ''
        report.append(dict(**p,reason=reason,images=sizes))
        if not reason:chosen.append(p)
    allowed_ids={records[s,f]['case_id'] for p in chosen for s in (p['a'],p['b']) for f in (0,1)}
    qs=[q for q in rows(SIB/'questions.jsonl') if q['case_id'] in allowed_ids]
    assert len(qs)==4*len(chosen)==len(allowed_ids)
    return chosen,report,qs,records,{s:matched['available'][s] for p in chosen for s in (p['a'],p['b'])}


def history(token):
    checked_dir(OUT,192*2**20,operation='物名原题完整作答档案查重')
    cl=Client(token_file=token);src=read(SOURCE/'protocol.json')['acquisition']
    near=[]
    for key,val in [('method',METHOD),('q','同类物名'),('q','完整续写'),('q','真实照片'),('q','真实旗'),('q','真实品系')]:
        result=cl.request('/runs?'+urlencode({key:val,'limit':14}))
        near.append(dict(query=val,total=result['total'],hits=[r['id'] for r in result['items']]))
    if near[0]['total']:raise ValueError('This analysis has already been registered')
    records=[];off=0
    while True:
        result=cl.request('/runs?'+urlencode(dict(snapshot=src['model_snapshot'],limit=25,offset=off)))
        records.extend(result['items']);off+=len(result['items'])
        if off>=result['total']:break
        if not result['items']:raise ValueError('Incomplete catalog pagination')
    def details(r):
        obj=r if 'plan' in r and 'receipt' in r else cl.request('/runs/'+r['id'])
        p=obj['plan'];a=p['acquisition'];ack=obj.get('receipt') or {}
        files=[dict(name=f['name'],role=f['role'],sha=f['sha256'],size=f['size']) for f in ack.get('artifacts',[]) if f['role'] in ('questions','case_results') and f.get('availability')=='uploaded']
        return dict(id=r['id'],title=p['title'],tokenizer=a['tokenizer_sha256'],precision=a.get('precision'),
            generation=a.get('generation'),state=obj['state'],dataset=p['dataset']['id'],receipt=ack.get('receipt_sha256'),
            qsha=p['dataset'].get('questions_file_sha256'),method=p['analysis']['method_version'],files=files)
    with ThreadPoolExecutor(max_workers=3) as pool:catalog=list(pool.map(details,records))
    assert len({r['id'] for r in catalog})==result['total']
    parents={}
    for tag,d,rid,names in [('pairs',SIB,read(SIB/'closeout.json')['run'],['matching-before-outcomes.json','questions.jsonl','case_results.jsonl','conclusion.json','protocol.json']),
        ('native',SOURCE,read(SOURCE/'conclusion.json')['run'],['questions.jsonl','case_results.jsonl','protocol.json'])]:
        ack=cl.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
        hashes={f['name']:f['sha256'] for f in ack['artifacts'] if f['name'] in names}
        assert set(hashes)==set(names) and all(file_sha(d/n)==h for n,h in hashes.items())
        parents[tag]=dict(id=rid,receipt=ack['receipt_sha256'],files=hashes)
    save(OUT/'history.json',dict(queries=near,snapshot=src['model_snapshot'],catalog=catalog,parents=parents,coverage=result.get('coverage'),why=WHY))
    print('Registered snapshot records',len(catalog),'parents verified',len(parents),flush=True)


FLAG=OUT.parent/'routine-work/run-f9uw9t77'
FLAG_ID='routine-run-f9uw9t77-1795725799423009500'
FLAG_RULE='Independent secondary fixed-part panel: only pre-matched disjoint pairs in the discovery group of Phase 3148 upper hoist corner. Two original name-only frames asking the same region, no diagram or records in input. Inspect those archived completions and count both pairs and independent design families, never pool with the primary WordNet parents. List unpaired discovery inputs as exclusions. Actual format and EOS checked from generated IDs including tokenizer identity. No new matching from answer labels.'


def flag_rows(name):
    with (FLAG/name).open(encoding='utf8') as stream:
        for line in stream:
            if '"discovery/' not in line:continue
            r=json.loads(line)
            if r.get('stage')=='discovery' and r.get('pair'):yield r


def freeze(token):
    h=read(OUT/'history.json');c=Client(token_file=token)
    assert file_sha(SIB/'wordnet.zip')==WN_SHA
    flag=next(r for r in h['catalog'] if r['id']==FLAG_ID)
    ack=c.request('/runs/'+FLAG_ID+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==flag['receipt']
    for f in flag['files']:assert file_sha(FLAG/f['name'])==f['sha']
    pairs,log,qs,_,_=suite()
    fs=list(flag_rows('questions.jsonl'))
    save(OUT/'material.json',dict(discovery=log,eligible=pairs,wordnet=WN_SHA,flags_source=FLAG_ID,
        flags=sorted({q['pair'] for q in fs}),unpaired_flag_note='Only original discovery pairs are eligible'))
    write_lines(OUT/'questions.jsonl',[q|dict(panel='photo') for q in qs]+[q|dict(panel='flag') for q in fs])
    old=read(SIB/'protocol.json');code=file_sha(ENTRY);sha=file_sha(OUT/'questions.jsonl')
    deps={n:file_sha(ENTRY.with_name(n)) for n in ('within_class_colour.py','real_object_color_material.py')}
    rule=RULE|dict(secondary=FLAG_RULE)
    sel=dict(rules=rule,history=file_sha(OUT/'history.json'),material=file_sha(OUT/'material.json'),deps=deps,wordnet=WN_SHA)
    p=old|dict(title='两物名与两问法能否给出相反的完整颜色词？非植物照片兄弟类的原题容量与固定旗角复核',
        objective=WHY,principle=RULE['label'],criteria=RULE['capacity'],hypothesis='既有原前缀对两种互斥的完整作答模式均保留足够家族。',
        alternatives='只改分差、完整词受第一个 token 限制、类先验、稳定错误或同一设计家族反复出现。',execution_args=['analyse'],entrypoint_sha256=code,
        dataset=old['dataset']|dict(id=METHOD,case_count=len(qs)+len(fs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([q['case_id'] for q in qs+fs]),exposure=RULE['material']+' '+FLAG_RULE),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=code,scoring_sha256=digest(rule),
            required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    src=h['parents']['pairs']['id'];assert any(m['run_id']==src and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'sibling-capacity-'+digest(p)[:18],'analysis_only',WHY,src)
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print('Frozen',reg['id'],len(qs),len(fs),flush=True)


def local_candidates():
    by_size=defaultdict(list)
    for directory in [ROOT/'tests/gpt5/result',ROOT/'tests/glm5/result']:
        for pattern in ('questions.jsonl','case_results.jsonl'):
            for path in directory.rglob(pattern):by_size[path.stat().st_size].append(path)
    return by_size


def exact_archive(h,qs,token):
    cl=Client(token_file=token)
    catalog=h['catalog'];tsha=read(SOURCE/'protocol.json')['acquisition']['tokenizer_sha256']
    lookup={tuple(q['input_ids']):q for q in qs};texts={q['prompt']:q for q in qs}
    assert len(lookup)==len(texts)==len(qs)
    cache=local_candidates();shas={}
    def payload(f):
        for path in cache[f['size']]:
            if path not in shas:shas[path]=file_sha(path)
            if shas[path]==f['sha']:return path.read_bytes()
        with cl.http.open(Request(cl.base+'/api/test-archive/objects/'+f['sha'],headers=cl.auth),timeout=45) as response:
            raw=response.read()
        assert len(raw)==f['size'] and hashlib.sha256(raw).hexdigest()==f['sha']
        return raw
    leads={(','.join(map(str,key[:5]))+',').encode() for key in lookup}
    phrases={s.split(':')[0].encode() for s in texts}
    omit={b'reserve',b'confirm',b'lockbox',b'lockbox_frame',b'confirmation'}
    def sealed(line):
        return any(b'"'+k+b'":"'+v+b'"' in line for k in (b'stage',b'cohort',b'split') for v in omit)
    inspections={};examined={};audits=[];answers=defaultdict(list);unavailable=[]
    for r in catalog:
        if r['tokenizer']!=tsha:
            audits.append(dict(run=r['id'],state='tokenizer mismatch'));continue
        groups=defaultdict(list)
        for f in r['files']:groups[f['role']].append(f)
        fq=groups['questions']
        if not fq:
            audits.append(dict(run=r['id'],state='no published question artifact',run_state=r['state']));continue
        assert len(fq)==1
        sha=fq[0]['sha']
        if sha not in inspections:
            found={};parsed=0;unknown=0
            for line in payload(fq[0]).splitlines():
                compact=line.replace(b' ',b'')
                if sealed(compact):continue
                if not (any(x in line for x in phrases) or any(x in compact for x in leads)):continue
                rd=json.loads(line);parsed+=1
                seq=rd.get('input_ids');canon=rd.get('actual_input',rd.get('prompt',rd.get('input')))
                target=lookup.get(tuple(seq)) if isinstance(seq,list) and all(isinstance(i,int) for i in seq) else None
                if not target:
                    if canon in texts and seq is None:unknown+=1
                    continue
                if rd.get('noun') and rd['noun'].casefold()!=target['noun'].casefold():continue
                if isinstance(canon,str) and canon!=target['prompt']:continue
                qid=rd.get('case_id')
                if isinstance(qid,str):found[qid]=target['case_id']
            inspections[sha]=[found,parsed,unknown]
        matched,parsed,unknown=inspections[sha]
        status=dict(run=r['id'],question_sha=sha,matching=len(matched),text_only=unknown,
            method=r['method'],generation=r['generation'],state='compared')
        audits.append(status)
        if not matched:continue
        if not groups['case_results']:
            unavailable.append(r['id']);continue
        for rf in groups['case_results']:
            cachekey=(rf['sha'],sha)
            if cachekey not in examined:
                hits=defaultdict(list)
                for line in payload(rf).splitlines():
                    if sealed(line.replace(b' ',b'')):continue
                    if b'"case_id"' not in line:continue
                    # Read the case identity before interpreting any result fields.
                    import re
                    key=re.search(rb'"case_id"\s*:\s*"([^"]+)"',line)
                    if not key:continue
                    cid=key.group(1).decode('utf8')
                    if cid not in matched:continue
                    row=json.loads(line);hit={k:row[k] for k in ('generated_ids','tokens','eos','output','text','answer','first_token_id','top','raw_id','raw_token') if k in row}
                    if 'generated_ids' not in hit and 'tokens' not in hit:
                        hit['reason']='no generated sequence'
                    hits[matched[cid]].append(hit)
                examined[cachekey]=hits
            for cid,entries in examined[cachekey].items():
                for e in entries:answers[cid].append(dict(run=r['id'],result_sha=rf['sha'],data=e))
    save(OUT/'catalog-audit.json',dict(runs=audits,distinct_questions=len(inspections),matched_result_artifacts=len(examined),
        matches_without_results=unavailable,coverage='published compatible-snapshot corpus; exact exposed inputs and accessible question files only'))
    return answers


def canonical(s):
    t=s.strip().lower()
    return 'gray' if t=='grey' else t if t in COLORS else None


def allowed(token,tok):
    if token in tok.all_special_ids:return []
    s=tok.decode([token],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if '\ufffd' in s or not s:return list(COLORS)
    s=s.lstrip().lower()
    return [c for c in COLORS if any(a.startswith(s) or (s.startswith(a) and not s[len(a):].strip()) for a in ([c,'grey'] if c=='gray' else [c]))]


def complete(row,first,tok):
    seq=row.get('generated_ids',row.get('tokens'))
    if not isinstance(seq,list) or not seq or not all(type(t)==int for t in seq) or seq[0]!=first:return None
    if row.get('eos') is not True or seq[-1] not in {tok.eos_token_id,151645,151643}:return None
    text=tok.decode(seq[:-1],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    observed=row.get('output',row.get('text',row.get('answer')))
    if not isinstance(observed,str) or text.strip()!=observed.strip():return None
    return dict(ids=seq,text=text,colour=canonical(text))


def possible(sets):
    a,b,c,d=map(set,sets)
    def distinct(p,q):return any(i!=j for i in p for j in q)
    return dict(name=distinct(a&c,b&d),frame=distinct(a&b,c&d))


def summarize(groups):
    result={}
    for panel in ('photo','flag'):
        selected=[g for g in groups if g['panel']==panel];summary={}
        for axis,colors in [('all',set(COLORS)),('white_yellow',{'white','yellow'})]:
            count={}
            for basis in ('actual','upper'):
                eligible=[g for g in selected if basis=='upper' or all(r['completion'] is not None for r in g['cases'])]
                pats=defaultdict(set);names=Counter()
                for g in eligible:
                    sets=[set(r['possible'])&colors for r in g['cases']]
                    options=possible(sets)
                    g[axis+'_'+basis]=options
                    for k,v in options.items():
                        if v:pats[k].add(g['family']);names[k]+=int(v)
                union=len(pats['name']|pats['frame']);distinct=len({g['family'] for g in selected})
                count[basis]=dict(measured_pairs=len(eligible),families=distinct,eligible_families=len({g['family'] for g in eligible}),
                    name_pairs=names['name'],frame_pairs=names['frame'],name_families=len(pats['name']),frame_families=len(pats['frame']),
                    union=union,both_eight_disjoint=min(len(pats['name']),len(pats['frame']))>=8 and union>=16,
                    pass_gate=distinct>=26 and min(len(pats['name']),len(pats['frame']))>=8 and union>=16)
            summary[axis]=count
        result[panel]=summary
    return result


def analyse(token):
    from transformers import AutoTokenizer
    from deploy.test_archive_client import runtime_identity
    checked_dir(OUT,192*2**20,operation='非植物物名发现材料核算')
    h=read(OUT/'history.json');p=read(OUT/'protocol.json');sel=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(OUT/'history.json')==sel['history'] and file_sha(OUT/'material.json')==sel['material']
    assert read(OUT/'registration.json')['state']=='running'
    qs=rows(OUT/'questions.jsonl');assert file_sha(OUT/'questions.jsonl')==p['dataset']['content_sha256']
    for tag,d in [('pairs',SIB),('native',SOURCE)]:
        assert all(file_sha(d/k)==v for k,v in h['parents'][tag]['files'].items())
    assert file_sha(SIB/'wordnet.zip')==WN_SHA and all(file_sha(ENTRY.with_name(n))==s for n,s in sel['deps'].items())
    original=read(SOURCE/'protocol.json')['acquisition']
    tokdir=ROOT/'models/hf/Qwen3-14B';assert file_sha(tokdir/'tokenizer.json')==original['tokenizer_sha256']
    tok=AutoTokenizer.from_pretrained(tokdir,local_files_only=True)
    primary=[q for q in qs if q['panel']=='photo'];secondary=[q for q in qs if q['panel']=='flag']
    pairs,_,_,sr,meta=suite()
    print('Checking archived inputs for',len(primary),'public discovery photo questions',flush=True)
    found=exact_archive(h,primary,token)
    out=[];pair_for={s:p for p in pairs for s in (p['a'],p['b'])}
    for q in primary:
        assert tok(q['prompt'],add_special_tokens=False).input_ids==q['input_ids']
        s=q['family_id'];r=sr[s,q['frame']];top=r['raw_id'];ids=q['case_id'];candidate=allowed(top,tok)
        assert tok.decode([top])==r['raw_token']
        sources=[];variants={}
        for item in found[ids]:
            d=item['data'];v=complete(d,top,tok)
            if v:
                variants[tuple(v['ids'])]=v;sources.append(item['run'])
        assert len(variants)<=1
        completion=next(iter(variants.values()),None)
        if completion and completion['colour']:assert completion['colour'] in candidate
        options=([completion['colour']] if completion['colour'] else []) if completion else candidate
        peer=pair_for[s]
        out.append(dict(case_id=ids,panel='photo',pair=peer['parent'],family=peer['parent'],member=s,name=q['noun'],frame=q['frame'],
            reference=meta[s]['modal'],train_images=meta[s]['train_images'],train_mass=meta[s]['train_mass'],held_images=r['photo_images'],
            held_mass=r['photo_mass'],strict=peer['strict'],top=top,raw_token=r['raw_token'],input=q['prompt'],input_ids=q['input_ids'],
            complete_sources=sources,matched_runs=sorted({v['run'] for v in found[ids]}),completion=completion,prefix_options=candidate,possible=options,
            missing=None if completion else '原前缀缺少经 EOS 和生成 ID 核对的完整续写'))
    flags={r['case_id']:r for r in flag_rows('case_results.jsonl')}
    for q in secondary:
        r=flags[q['case_id']];top=r['first_token_id'];v=complete(r,top,tok)
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and r['noun']==q['noun']
        opts=allowed(top,tok)
        if v and v['colour']:assert v['colour'] in opts
        out.append(dict(case_id=q['case_id'],panel='flag',pair=q['pair'],family=q['family_id'],member=q['code'],name=q['noun'],frame=q['frame'],
            reference=q['expected'],input=q['actual_input'],input_ids=q['input_ids'],top=top,raw_token=tok.decode([top]),
            matched_runs=[FLAG_ID],complete_sources=[FLAG_ID] if v else [],completion=v,prefix_options=opts,
            possible=([v['colour']] if v['colour'] else []) if v else opts,source_ids=r['generated_ids'],source_output=r['output'],eos=r['eos'],
            missing=None if v else '截断或缺少可复核的结束符'))
    combined=defaultdict(list)
    for r in out:combined[r['panel'],r['pair']].append(r)
    groups=[]
    for (panel,pair),rs in sorted(combined.items()):
        rs.sort(key=lambda x:(x['frame'],x['member']))
        assert len(rs)==4 and rs[0]['member']==rs[2]['member'] and rs[1]['member']==rs[3]['member'] and len({r['family'] for r in rs})==1
        groups.append(dict(panel=panel,pair=pair,family=rs[0]['family'],cases=rs))
    summary=summarize(groups)
    write_lines(OUT/'case_results.jsonl',out)
    write_lines(OUT/'pairs.jsonl',[g|dict(cases=[r['case_id'] for r in g['cases']]) for g in groups])
    rep=dict(run=read(OUT/'registration.json')['id'],state='completed',source=h['parents']['pairs']['id'],flags_source=FLAG_ID,capacity=summary,
        cases=len(out),photo_complete=sum(r['completion'] is not None for r in out if r['panel']=='photo'),
        flag_complete=sum(r['completion'] is not None for r in out if r['panel']=='flag'),new_forwards=0)
    save(OUT/'conclusion.json',rep);save(OUT/'reproducibility.json',dict(runtime=runtime_identity(),source_receipts={k:v['receipt'] for k,v in h['parents'].items()},
        entry=file_sha(ENTRY),tokenizer=original['tokenizer_sha256'],wordnet=WN_SHA,analysis_only=True))
    text=json.dumps(summary,ensure_ascii=False)
    (OUT/'output.log').write_text(text+'\n',encoding='utf8');print(text,flush=True)


if __name__=='__main__':
    {'history':history,'freeze':freeze,'analyse':analyse}[sys.argv[1]](sys.argv[2])
