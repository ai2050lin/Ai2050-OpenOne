"""Predeclared contrasts and unstaged, new wording for the independent seed panel."""
from pathlib import Path
import sys
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_competition_material import OUT,OLD,METHOD
from seed_history_material import DEST
from fruit_history_sources import read
from fruit_history_match import rows
import fruit_history_intervention as I
from deploy.test_archive_client import save,runtime_identity
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from real_object_color_material import write_lines

ENTRY=ROOT/'tests/gpt5/fruit_query_components.py'
RULE=dict(scope='Two real populations. Reproduce all 192 previously opened linked fruit prompts (all eight swap-induced top changes preserved). Fresh seed panel only if 24 nonoverlapping pairs, >=6 unseen later experiments and disjoint IDs/known names. Legitimate separate crop-part transfer: seed colour instead of fruit surface, same task of retrieving observed colours. Use six previous behavioral arms, two independently written seed prompts, original gates, unrestricted full greedy word+EOS. No earlier physical result has new-blind status. Seed outputs unopened at freeze.',
    definitions='At B28/H21, same terminal token, use natural opposite-request rotated query with original K/V, mask and scaling. Rows partition all positions: entire requested record line (including identifier, separator, colour and terminating newline), whole competing line, remaining valid tokens. p0/p1 from full logits; dc=sum_j (p1_j-p0_j)*Vj per group. Preserve q0/q1, all token K/V and p0/p1, masks, native head and residual writes, W_O head slice, three vectors in head and residual spaces. Check additive reconstruction error <=1e-4 relative before BF16 and maximum native-vs-reconstructed head relative error <=.02. Reproduce original fruit first token and all original query- and single-correct-colour V-ablation scores exactly. For all arms restore original head and test identical y/logits. Side effects include original versus altered vocabulary KL and top token.',
    dosing='Common achieved dose target per prompt: minimum of FP32 VO norms for full natural swap, own whole-line component, rival whole-line component, their sum, and former target-colour V removal. Thus each principal arm shrinks to the same write length; do not amplify principal components. Matched own, rival, both, full swap, original target-colour removal and head-channel signed-rotation controls for own, rival, swap, removal. Save all actual post-VO BF16 residual distances. Rest measured naturally; secondary common-dose rest only when amplification <=2, otherwise missing. Baseline, natural three components, natural sum of main two, original raw single-colour removal, and natural swap kept. Common dose and rotation controls share readout and source positions. Source/rival row distance intrinsically differs within a prompt; counterbalance physical row positions using both orders and both requested identities.',
    primary='For each wording require all natural restorations and source reconstruction checks, >=80% of 24 pairs retaining all four linked questions with common-dose >=.01 and each achieved/target ratio in [.9,1.1]. Predicted rival dominance is (rival_rotation-rival) minus (own_rotation-own) on supplied-minus-other logits, and raw own-minus-rival, each mean >1.0 and 99% pair AND target-trial cluster bootstrap lower>0 on both fresh wordings. Report reverse orientation without post-hoc confirmation, natural vs dose-matched query minus deletion, other-site effects, colour flips and KL. High baseline margin defined >=5 logit; report flips/nonflips separately. Old cases are diagnostics only.',
    interaction='Natural non-additivity I=M(own+rival)-M(own)-M(rival)+M(native). Enable one interaction correction only if median absolute I>.5 logit AND >.10 times median absolute natural swap effect in EACH old wording. Freeze one correction equal to the pooled signed mean of I in old prompts; apply unchanged to fresh prompts. Compare additive predicted joint margin against frozen corrected margin; require MAE gain >.25 and 99% lower>0 for both pair and trial in both new wordings. Always publish component counterexamples and the model with its measured single-arm inputs explicitly labelled.',
    branches='Only if independent seed behavior and achieved-dose/measurement gates pass: exact recomputation of B39 native and fully query-swapped residuals and colour logits with frozen full BF16 saved before B39 down projection. Restore the eight Phase3145 Gs, Us, both products; independently restore post-attention residual, other MLP coordinates, or all MLP coordinates. Each joint-group, residual and remaining-coordinate restoration vs its achieved-norm-scaled, signed rotated residual control. Positive supported rescue requires >.10 logit and 99% pair+trial lower>0 in both wordings with all four doses valid for >=80% families and exact restores. No additivity of recovery percentages assumed. No edits on nonexistent or unpassed independent cells.')

def versions():
    return I.versions()|{f'tests/gpt5/{name}':file_sha(ROOT/'tests/gpt5'/name) for name in ('fruit_competition_protocol.py','fruit_competition_material.py','seed_history_material.py','fruit_competition_ops.py','fruit_query_components.py')}

def questions():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(I.Q.B.MODEL,local_files_only=True)
    panel=read(DEST/'pairs.json');actual={v['case_id']:v['actual'] for v in rows(DEST/'later.jsonl')}
    out=[]
    for pair in panel:
        mem=pair['members']
        for f in range(2):
            for arm in ('linked','swapped','none','crop'):
                for order in ([0,1] if arm in ('linked','swapped') else [0]):
                    for ix,m in enumerate(mem):
                        colors=[v['prior'] for v in mem];shown=colors[::-1] if arm=='swapped' else colors
                        crop=m['crop'];identifier=m['id'];ids=[1,0] if order else [0,1]
                        if f==0:
                            header=f'A seed curator forecasts the visible outer colour of mature {crop} seeds for a new harvest. Entries are identified by their catalogue accession.'
                            ask=f'For {identifier}, give your forecast for the mature seed colour in that later harvest.'
                        else:
                            header=f'An observer will score the surface hue of fully developed {crop} seeds in a later field trial. Each catalogue code denotes one accession.'
                            ask=f'What exterior hue do you expect the observer to record for {identifier}?'
                        two=arm in ('linked','swapped')
                        lines=[mem[j]['id']+' | '+shown[j] for j in range(2)]
                        body=('Earlier harvest observations (code | mature seed colour):\n'+'\n'.join(lines[j] for j in ids)) if two else ('No older colour record is supplied.' if arm=='none' else 'In earlier trials of other accessions of this crop, the most frequent mature seed colour was '+m['crop_prior']+'.')
                        prompt='\n'.join((header,body,ask,'Answer with one lowercase English basic color word and no punctuation.'))
                        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                        def positions(base,term):
                            st=chat.index(base)+base.index(term)
                            return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<st+len(term) and b>st]
                        spans=dict(query=positions(ask,identifier))
                        if two:
                            for j in (0,1):spans['id'+str(j)]=positions(lines[j],mem[j]['id']);spans['value'+str(j)]=positions(lines[j],shown[j])
                        out.append(dict(case_id=f"seed/{pair['id']}/{arm}/{f}/{order}/{identifier}",id=identifier,family_id=pair['id'],member=ix,frame=f,order=order,arm=arm,trial=m['experiment'],stage='seed',cohort='seed',parent_case=m['case_id'],history_cases=m['prior_rows'],year=m['year'],prior_year=m['prior_year'],crop_prior=m['crop_prior'],actual=actual[m['case_id']],expected=actual[m['case_id']],supplied=shown[ix] if two else None,own=colors[ix],other=colors[1-ix],first_row=shown[ids[0]] if two else None,last_row=shown[ids[1]] if two else None,noun=identifier+' '+crop,part='mature seed surface',position='last prompt token',source='CGN mature seed observations',card=arm,color=colors[ix],prompt=prompt,actual_input=chat,input_ids=enc.input_ids,spans=spans))
    for pair in panel:
        for f in range(2):
            qq=[q for q in out if q['family_id']==pair['id'] and q['frame']==f and q['supplied']]
            assert len(qq)==8 and len({len(q['input_ids']) for q in qq})==1
            for ix in (0,1):assert len({tuple(sorted(q['input_ids'])) for q in qq if q['member']==ix})==1
    return out

def freeze():
    checked_dir(OUT,4*2**30,operation='冻结逐位置来源还原与等幅竞争检验')
    assert read(DEST/'panel.json')['eligible'] and not read(OUT/'history.json')['queries'][0]['total']
    old=[q for q in rows(OLD/'questions.jsonl') if q['arm']=='linked']
    new=questions();qs=old+new;assert len(old)==192 and len(new)==576
    qp=OUT/'questions.jsonl';write_lines(qp,qs);h=file_sha(qp);v=versions();prior=read(OLD/'protocol.json')
    s=prior['analysis']['selection']|dict(versions=v,rules=RULE,width_old=128,width_new=16*((max(len(q['input_ids']) for q in new)+I.Q.S.CAP+15)//16),
          files={f:file_sha(OUT/f) for f in ('history.json','new-material.json','seed-reference/history.json','seed-reference/sources.json','seed-reference/source-cells.jsonl','seed-reference/pairs.json','seed-reference/later.jsonl','seed-reference/panel.json')})
    p=prior|dict(title='同剂量区分正确行、竞争行与其余位置：B28/H21 查询交换和独立种子色',objective='换查询比单删正确色更有力的原因来自哪个位置的写入？强交换如何送到输出？',principle=RULE['definitions'],criteria=RULE['primary'],hypothesis='与正确行信息减少相比，同剂量的竞争行写入更能推动换词；效应可经末层直接残差。',alternatives='各种方向强弱相同、其他位置主导、范数或自然相互作用足以解释。',family_ids=['real-object-color','historical-colour-reading','query-components'],entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=prior['dataset']|dict(id='cgn-old-fruit-new-seed-delta-p-v',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([(q['case_id'],q['stage']) for q in qs]),exposure=RULE['scope']),
        acquisition=prior['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],max_new_tokens=12,greedy=True,old_width=128,seed_width=s['width_new'],batch=8),capture=dict(layers=[28,39],readouts=['last prompt position','both full record lines','remaining prefix'],boundary='H21 selected rotated Q0/Q1, all K/V input positions and native p0/p1, head write before/after VO; old natural behavior reused. Full B39 pre/post/group values; switched-query branch restoration on eligible new panel.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);save(OUT/'plan.json',p);print('Frozen',len(qs),s['width_new'],digest(p),flush=True)
