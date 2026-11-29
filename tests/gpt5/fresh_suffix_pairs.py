"""Freeze novel, position-matched real identities and measure two specified source heads."""
from collections import Counter,defaultdict
from functools import partial
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import gzip,json,math,os,re,sys
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from flower_rectangle_qwen import B,P,S,versions as old_versions
from flower_rectangle_material import MAT,REF,Client,read,rows,save,file_sha,digest,checked_dir,write_lines,COLORS,validate_plan,runtime_identity
from tools.power_analysis import check_phase

RESULT=ROOT/'tests/gpt5/result'
D=RESULT/'fresh_suffix_pairs_v1'
ENTRY=ROOT/'tests/gpt5/fresh_suffix_pairs.py'
METHOD='fresh-corroborated-name-suffix.v1'
WHY='用新属、未用种加词和新句式前瞻检验 B37/H26，从相同后继位置分解单个 V、注意力及向颜色词的有符号投影；同时核验照片同类异色的材料上界。'
FRAMES=[
    'The inventory entry for {name} describes a living plant in bloom. An illustrator needs the usual visible hue of the open blossoms in daylight. Which basic colour should the illustrator enter?',
    'The species name {name} appears in a field notebook. A reader asks about the typical colour of its open flowers when viewed in daylight. Which basic colour would you give?',
    'At a botanical exhibition {name} has a label giving only its scientific name. To complete a caption for its open flowers in daylight, what basic colour would be typical?',
    'A specimen of {name} grows in an outdoor collection. A catalogue requests one basic colour for the usual appearance of its open blossoms in daylight. Which colour belongs there?']
RULE=dict(
    material='Use prior eligibility crosswalk, require >=2 listed sources reporting the same unique basic flower colour. Exact same epithet, different genera of identical Qwen token length, unique genera and epithets across all new pairs. Exclude previously prepared model taxa, genera and epithets in local plant question archives (including unopened); no claim about pretraining or disjoint botanical families. Build different-reference and same-reference pairs, matched on absolute position, total length and identical input outside genus. Select up to 32 independent pairs per stratum per stage by seeded deterministic packing; retain coverage. Independent unit is an unrepeated genus pair, not a prompt. Baselines genus, exact epithet, global colour and character-trigram nearest other species from the same archive excluding all focal identities.',
    photo='From the 4312 photo-sense source records, drop prior prepared senses or synonyms, missing immediate parent and unstable or sparse photo colours exactly as archived; a SECOND alias is not required. Give a generous upper bound on remaining same-parent/different-colour pairs before single-name ambiguity, new term exposure, token alignment or scoring. Do not relax old gates.',
    measure='At the first answer token save B28/H6 and B37/H26 grouped attention mass and raw mass-weighted V for genus, shared epithet, first post-name token and next token. Predict value sensitivity at B37/H26 exceeding the B0 equal-token precision check; separately for distinct documented colours, plug only the donor post-name V at recipient probability into the local O matrix. Score expected donor minus recipient colour direction by a first-order residual readout with native final RMSNorm and pooled spellings; freeze direction to >0 on >50% of all paired directions in each wording. Compare with a next-token control. This terminal linear approximation omits intervening blocks and does not establish causality. Save full B39 G/U/A, native output, all tokens through EOS/cap.',
    gate='At least 26 independent different-reference pairs per tested stage, projected McNemar delta .35, discordance .40 at alpha .05 gives >=.80 design power. Investigative measurement on any available discovery material. Both wordings independently require >=90% formatted, >=70% exact free colour on different pairs, >=60% of pairs both correct, mean advantage >.10 vs EACH external baseline with 99% simultaneous family-bootstrap lower bound above zero, and >50% positive proper margins at both names. Same-colour pairs report stability. Only open confirmation if discovery clears every behaviour requirement and confirmation has power. An intervention additionally requires confirmation, positive prospective directional scores at both wordings exceeding adjacent-source control, fresh donor/recipient margin and dose matching, real BF16 native recovery. If no identifiable truth contrast, retain all errors and withhold edits. Do not use this behaviour to establish endogenously chosen colour mechanism.',
    bounds='Reference sources may share provenance. No calibrated novel sampling of all species. Source value/position may carry spelling or broad identity. Never treat archived responses or probabilities as independent labels.')


def versions():
    return old_versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def history(token):
    checked_dir(D,2*2**30,operation='新实物名称及相同后继词的正式查重')
    cl=Client(token_file=token)
    matches=[]
    for k,q in [('method',METHOD),('q','后继'),('q','属名'),('q','同上位词'),('q','同类异色'),('q','新俗名')]:
        found=cl.request('/runs?'+urlencode({k:q,'limit':40}))
        matches.append(dict(q=q,n=found['total'],items=[{x:i.get(x) for x in ('id','reason','state')} for i in found['items']]))
    assert matches[0]['n']==0
    parents={}
    for k,path in [('photo',RESULT/'dual_name_identity_colour_v1/closeout.json'),('candidate',RESULT/'colour_name_suffix_value_v1/closeout.json'),('material',MAT.parent/'material-receipt.json')]:
        ack=read(path)
        server=cl.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert server['receipt_sha256']==ack['receipt'] and server['readback_verified'] and not server['missing_core_roles']
        parents[k]=dict(run=ack['run'],receipt=ack['receipt'],files={r['name']:r['sha256'] for r in server['artifacts']})
    save(D/'history.json',dict(matches=matches,parents=parents,increment=WHY))
    print([(r['q'],r['n']) for r in matches],flush=True)


def old_names():
    genera,epithets=set(),set()
    hashes={}
    for p in sorted((RESULT/'routine-work').glob('*/questions.jsonl')):
        proto=p.parent/'protocol.json'
        if not proto.exists():continue
        contract=read(proto)
        if 'Qwen3-14B' not in contract.get('acquisition',{}).get('model_id',''):continue
        touched=False
        for r in rows(p):
            for key in ('taxon','noun','name','scientific','species'):
                name=r.get(key)
                if not isinstance(name,str) or not re.fullmatch('[A-Z][a-z]+ [a-z][a-z-]+',name):continue
                g,e=name.split();genera.add(g);epithets.add(e);touched=True
            if r.get('genus') and isinstance(r['genus'],str):genera.add(r['genus']);touched=True
        if touched:hashes[p.parent.name]=file_sha(p)
    return genera,epithets,hashes


def material(tok,hist):
    from sklearn.feature_extraction.text import TfidfVectorizer
    cross=MAT/'source-crosswalk.jsonl.gz'
    assert file_sha(cross)==hist['parents']['material']['files'][cross.name]
    photo=RESULT/'dual_name_identity_colour_v1/case_results.jsonl'
    assert file_sha(photo)==hist['parents']['photo']['files'][photo.name]
    groups=defaultdict(list)
    for r in rows(photo):
        if r['domain']=='photos' and all(a=='fewer than two unambiguous photo-attested names' for a in r['reasons']):
            groups[r['group']].append(r)
    pg={k:len({r['expected'] for r in v}) for k,v in groups.items()}
    og,oe,hashes=old_names()
    by=defaultdict(list);donors={};filtered=Counter()
    with gzip.open(cross,'rt',encoding='utf8') as f:
        for line in f:
            name,ok,refs=json.loads(line)
            if ok!='eligible':continue
            vals={v for v in refs.values() if v}; assert len(vals)==1
            colour=vals.pop(); donors[name]=colour
            g,e=name.split()
            if g in og or e in oe:continue
            if sum(bool(v) for v in refs.values())<2:continue
            by[e].append(dict(name=name,g=g,e=e,refs=refs,colour=colour))
    lengths={g:len(v) for g,v in zip(sorted({r['g'] for rs in by.values() for r in rs}),
        tok([' '+g for g in sorted({r['g'] for rs in by.values() for r in rs})],add_special_tokens=False).input_ids,strict=True)}
    pool=defaultdict(list)
    for e,rs in by.items():
        for a,b in combinations(sorted(rs,key=lambda r:r['name']),2):
            if lengths[a['g']]!=lengths[b['g']]:continue
            kind='same' if a['colour']==b['colour'] else 'different'
            pool[kind].append((digest([3184,a['name'],b['name']]),a,b))
    for k in pool:pool[k].sort(key=lambda row:row[0],reverse=True)
    used=set(); pairs=[];total={k:len(v) for k,v in pool.items()}
    for i in range(64):
        for k in ('different','same'):
            while pool[k]:
                key,a,b=pool[k].pop()
                terms={a['g'],b['g'],a['e']}
                if terms.isdisjoint(used):
                    used.update(terms); n=filtered[k];filtered[k]+=1
                    pairs.append(dict(family=key[:18],stage=('discovery','confirm')[n%2],kind=k,members=[a,b]));break
    target={a['name'] for pair in pairs for a in pair['members']}
    donor_names=sorted(donors.keys()-target);global_c=Counter();gc=defaultdict(Counter);ec=defaultdict(Counter)
    for name in donor_names:
        g,e=name.split();c=donors[name];gc[g][c]+=1;ec[e][c]+=1;global_c[c]+=1
    tf=TfidfVectorizer(analyzer='char',ngram_range=(3,3),dtype=np.float32)
    mat=tf.fit_transform(donor_names)
    def mode(c):return min(COLORS,key=lambda w:(-c[w],w))
    for pair in pairs:
        for r in pair['members']:
            j=int((mat@tf.transform([r['name']]).T).argmax())
            r['spelling_donor']=donor_names[j]
            r['baselines']=dict(global_mode=mode(global_c),genus=mode(gc[r['g']] or global_c),
                epithet=mode(ec[r['e']] or global_c),spelling=donors[donor_names[j]])
    return pairs,dict(prior_inputs=hashes,prior_genera=len(og),prior_epithets=len(oe),
        botanical_pair_pool=total,selected=dict(filtered),photo_eligible_senses=sum(map(len,groups.values())),
        photo_parents=len(pg),photo_different_parent_upper_bound=sum(n>=2 for n in pg.values()),
        photo_parent_detail={k:[r['entity'] for r in v] for k,v in groups.items()})


def freeze():
    from transformers import AutoTokenizer
    checked_dir(D,2*2**30,operation='冻结完整作答、同时读属名和后继位置')
    hist=read(D/'history.json')
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    pairs,audit=material(tok,hist); qs=[]
    for pair in pairs:
        for fr in (0,1):
            probes=[]
            for a in pair['members']:
                prompt=FRAMES[fr+2*int(pair['stage']=='confirm')].format(name=a['name'])+'\nGive one lowercase English basic colour word only, without punctuation.'
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(a['name'],chat.index(prompt));end=start+len(a['name'])
                def positions(l,h):return [k for k,(b,e) in enumerate(seq.offset_mapping) if b<h and e>l]
                g=positions(start,start+len(a['g']));e=positions(start+len(a['g'])+1,end)
                assert not set(g)&set(e) and e[-1]+2<len(seq.input_ids)-1
                probes.append(dict(case_id=f"{pair['stage']}/{pair['family']}/{fr}/{a['name']}",family_id=pair['family'],
                    stage=pair['stage'],kind=pair['kind'],frame=fr,cohort=pair['stage'],noun=a['name'],part='open flower',
                    position='last prompt token',source='scientific name only',card=None,color=a['colour'],expected=a['colour'],
                    baselines=a['baselines'],spelling_donor=a['spelling_donor'],refs=a['refs'],prompt=prompt,actual_input=chat,
                    input_ids=list(seq.input_ids),regions=[g,e,[e[-1]+1],[e[-1]+2]]))
            a,b=probes
            assert a['regions']==b['regions'] and len(a['input_ids'])==len(b['input_ids'])
            assert all(i in a['regions'][0] or u==v for i,(u,v) in enumerate(zip(a['input_ids'],b['input_ids'])))
            qs.extend(probes)
    save(D/'material.json',dict(audit=audit,pairs=pairs))
    save(D/'rules.json',RULE)
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');v=versions()
    p=read(MAT.parent/'plan.json');width=16*math.ceil((max(len(q['input_ids']) for q in qs)+S.CAP)/16)
    sel=dict(versions=v,material=file_sha(D/'material.json'),history=file_sha(D/'history.json'),rules=RULE,
        batch=8,width=width,choices=p['analysis']['selection']['choices'],
        power={s:check_phase(.35,sum(r['stage']==s and r['kind']=='different' for r in pairs),.40) for s in ['discovery','confirm']})
    plan=p|dict(title='新实存学名的相同后继词：分源值能否预报真正颜色',objective=WHY,
        principle=RULE['measure'],criteria=RULE['gate'],hypothesis='当真实参考色改变，后继值的局部写入会提高供体参考色的竞争优势。',alternatives=RULE['bounds'],
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=p['dataset']|dict(id=METHOD,case_count=len(qs),questions_file_sha256=h,content_sha256=h,split_manifest_sha256=digest(pairs),exposure=RULE['material']),
        acquisition=p['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=h,inputs_sha256=digest([r['input_ids'] for r in qs]),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),
            generation=dict(script_args=['collect'],batch=8,width=width,greedy=True,max_new_tokens=S.CAP,thinking=False),
            capture=dict(layers=[0,28,37,39],readouts=['answer','genus','shared epithet','first and second post-name tokens'],boundary=RULE['measure'])),
        analysis=dict(method_version=METHOD,code_sha256=digest(v),scoring_sha256=digest(RULE),selection=sel,required_artifact_roles=['questions','case_results','results','native_field','evidence']))
    validate_plan(plan);save(D/'plan.json',plan)
    print('Frozen',len(qs),'questions',sel['power'],audit['photo_different_parent_upper_bound'],flush=True)


HEADS=((0,26),(28,6),(37,26))


def measure(engine,questions,settings,work):
    t=engine.t
    count=len(questions)
    mass=np.zeros((count,3,4),np.float32)
    weighted=np.zeros((*mass.shape,128),np.float32)
    values=np.zeros((count,3,2,128),np.float32)
    weights={}
    original_forward=S.forward
    def capture(m,active,generated,first):
        if not first:return original_forward(m,active,generated,first)
        original_qkv=m.qkv
        calls=0
        batches=math.ceil(count/S.BATCH)
        def observe(layer,x,angles):
            nonlocal calls
            block,batch=divmod(calls,batches);calls+=1
            q,k,v=original_qkv(layer,x,angles)
            for hi,(which,h) in enumerate(HEADS):
                if which!=block:continue
                start=batch*S.BATCH;group=active[start:start+S.BATCH];n=len(group)
                if batch==0:
                    weights[hi]=layer.self_attn.o_proj.weight[:,128*h:128*(h+1)].detach().float().cpu().numpy()
                key=k[:n,h//m.groups].float();val=v[:n,h//m.groups].float()
                score=(q[:n,h,-1:].float()*key).sum(-1)*128**-.5
                pad=t.tensor([S.WIDTH-len(r['input_ids']) for r in group],device=x.device)
                prob=score.masked_fill(t.arange(S.WIDTH,device=x.device)[None]<pad[:,None],-t.inf).softmax(-1)
                masks=np.zeros((n,4,S.WIDTH),np.float32)
                for j,r in enumerate(group):
                    for role,ids in enumerate(r['regions']):masks[j,role,np.asarray(ids)+S.WIDTH-len(r['input_ids'])]=1
                mask=t.from_numpy(masks).to(x.device)
                local=mask*prob[:,None]
                mass[start:start+n,hi]=local.sum(-1).cpu().numpy()
                weighted[start:start+n,hi]=(local@val).cpu().numpy()
                values[start:start+n,hi]=(mask[:,2:]@val).cpu().numpy()
            return q,k,v
        with patch.object(m,'qkv',observe):result=original_forward(m,active,generated,first)
        assert calls==40*batches
        return result
    with patch.object(S,'forward',capture):native,records,b39=S.strict_generate(engine,questions,settings,work)
    choices=settings['choices'];tokids=sorted(set(sum(choices,[])))
    lm=engine.model.lm_head.weight[tokids].float()
    gain=engine.decoder.norm.weight.float()
    gradients=[]
    for c in native:
        length=len(c['rows']);y=c['y'][:length].cuda().float()
        norm=(y.square().mean(-1,keepdim=True)+engine.decoder.norm.variance_epsilon).rsqrt()
        logits=engine.logits(c['y'].cuda())[:length,tokids].float()
        directions=[]
        for j,row in enumerate(c['rows']):
            def readout(colour):
                ix=[tokids.index(v) for v in choices[COLORS.index(colour)]]
                return logits[j,ix].softmax(0)@lm[ix]
            neighbour=questions[(len(gradients)+j)^1]
            assert row['family_id']==neighbour['family_id'] and row['frame']==neighbour['frame']
            directions.append((readout(neighbour['expected'])-readout(row['expected']))*gain)
        d=t.stack(directions)
        grad=norm*(d-y*(d*y).mean(-1,keepdim=True)*norm.square())
        gradients.extend(grad.cpu().numpy())
    grad=np.stack(gradients);out=np.stack([weights[i] for i in range(3)])
    for i,(q,r) in enumerate(zip(questions,records,strict=True)):
        other=i^1
        projections={}
        for hi,role in [(1,0),(2,2),(2,3)]:
            if role==0:
                z=weighted[other,hi,role]-weighted[i,hi,role]
            else:
                z=mass[i,hi,role]*(values[other,hi,role-2]-values[i,hi,role-2])
            delta=out[hi]@z
            projections[str(role)]=dict(dose=float(np.linalg.norm(delta)),linear_donor_margin=float(grad[i]@delta) if q['kind']=='different' else None)
        word=r['output'].casefold().strip() if r['eos'] else None
        r.update({k:q[k] for k in ('stage','kind','baselines','refs')})
        r.update(word='gray' if word=='grey' else word,donor=questions[other]['noun'],donor_color=questions[other]['expected'],
            v_distance=[float(np.linalg.norm(values[other,h,0]-values[i,h,0])) for h in range(3)],
            projections=projections)
    filename=questions[0]['cohort']+'-heads.npz'
    np.savez_compressed(work/filename,ids=[q['case_id'] for q in questions],mass=mass,z=weighted,v=values,o=out,gradient=grad)
    return records,[b39,filename]


def evaluate(records):
    frames=[]
    for fr in (0,1):
        rr=[r for r in records if r['frame']==fr and r['kind']=='different']
        same=[r for r in records if r['frame']==fr and r['kind']=='same']
        n=len(rr)//2
        pairs=[rr[i:i+2] for i in range(0,len(rr),2)]
        assert n and len(rr)==2*n and all(a['donor']==b['noun'] for a,b in pairs)
        advantages=np.asarray([[np.mean([int(r['correct'])-int(r['expected']==r['baselines'][k]) for r in pair]) for k in rr[0]['baselines']] for pair in pairs])
        sampled=np.random.default_rng(3184).integers(n,size=(10000,n))
        lower=float(np.quantile(advantages[sampled].mean(1).min(1),.01))
        both=sum(a['correct'] and b['correct'] for a,b in pairs)
        formatted=sum(r['word'] in COLORS for r in rr)
        correct=sum(r['correct'] for r in rr)
        def positive(r):return r['color_scores'][COLORS.index(r['expected'])]>r['color_scores'][COLORS.index(r['donor_color'])]
        margins=sum(positive(a) and positive(b) for a,b in pairs)
        means=dict(zip(rr[0]['baselines'],advantages.mean(0).tolist()))
        criteria=dict(power=check_phase(.35,n,.40)['pass'],size=n>=26,format=formatted>=.9*len(rr),
            correct=correct>=.7*len(rr),both=both>=.6*n,baselines=min(means.values())>.10 and lower>0,margin=margins>.5*n)
        frames.append(dict(frame=fr,n=n,formatted=formatted,correct=correct,both=both,both_margins=margins,
            baseline_advantage=means,simultaneous_lo=lower,same_n=len(same)//2,
            same_answer=sum(a['word']==b['word'] and a['word'] in COLORS for a,b in zip(same[::2],same[1::2])),
            same_both_correct=sum(a['correct'] and b['correct'] for a,b in zip(same[::2],same[1::2])),
            positive_suffix=sum(r['projections']['2']['linear_donor_margin']>0 for r in rr),
            positive_adjacent=sum(r['projections']['3']['linear_donor_margin']>0 for r in rr),
            b0_equal=sum(r['v_distance'][0]==0 for r in rr),b37_changed=sum(r['v_distance'][2]>r['v_distance'][0] for r in rr),
            criteria=criteria,passed=all(criteria.values())))
    return dict(frames=frames,passed=all(f['passed'] for f in frames))


def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='新属花色自由作答与原生读写来源')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);rid=read(qp.parent/'review.json')['server_run_id']
    assert s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256']
    assert file_sha(D/'material.json')==s['material'] and file_sha(D/'history.json')==s['history']
    P.checked_model_snapshot();art={'sources.zip':'reproducibility','material.json':'evidence','history.json':'reproducibility'}
    for n in ['material.json','history.json']:(w/n).write_bytes((D/n).read_bytes())
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
    rec=[];rep=dict(run=rid,state='running',gates={})
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'BATCH',s['batch']),patch.object(S,'WIDTH',s['width']):
        m=Engine()
        try:
            for st in ['discovery','confirm']:
                if st=='confirm' and not (rep['gates']['discovery']['passed'] and s['power'][st]['pass']):break
                group=[q for q in qs if q['stage']==st];stage=[]
                for i in range(0,len(group),96):
                    batch=[q|dict(cohort=f'{st}-{i}') for q in group[i:i+96]]
                    r,files=measure(m,batch,s,w);stage.extend(r);rec.extend(r);art.update(dict.fromkeys(files,'native_field'));flush()
                    print(st,len(stage),'/',len(group),flush=True)
                rep['gates'][st]=evaluate(stage);flush()
        finally:m.close()
    measured=len(rec);seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','noun','expected','frame','stage','family_id','kind','refs')}|dict(missing='发现组自由作答行为门未通过，保留组未开封。'))
    rep.update(state='completed',prepared=len(qs),measured=measured,unopened=len(qs)-measured,intervention='Not run; a separate intervention freeze with matching and verification is required.')
    flush()


if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'collect':collect}[sys.argv[1]]()
