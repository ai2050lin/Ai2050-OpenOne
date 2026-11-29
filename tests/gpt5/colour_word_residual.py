"""Archive protocol for conditional word-centering of repeatable MLP activations."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from colour_unit_community import BASE,ROOT,Client,checked_dir,digest,file_sha,lines,read,save,validate_plan,write_lines

PARENT=BASE/'epithet_wording_repeat_v1'
OUT=BASE/'colour_word_residual_v1'
TITLE='扣除同一答词的典型活动后，物种对的末层变化还能重现多少'
METHOD='qwen14b-crosswording-conditional-activation-residual.v1'
WHY='在既有192条留出比较中，用独立家族估计问法与真实首词条件均值，分别检验典型活动差与剩余活动差的复现，并与词频配平的伪标签比较。'
RULE=dict(
    material='Exact parent 3234, its 1152 open questions, first generated step and A before B39 down projection at last input token. 48 quartets of four species, six wordings. Fixed F1 and F2 donor mean, F3-F6 confirm targets, unchanged 192 contrasts from 24 families. No locked material. Preserve native input, generated IDs, exact first token (including noncolour or prefix token), complete answer, reference, donor keys and source hashes.',
    means='Estimate A means exclusively on 24 discovery families. For each site use the mean of within-family means, each eligible independent family one vote. Main hierarchy: (exact frame, original first ID) with >=4 contributing families, else exact first ID pooled across all six frames with >=4 families, else frame mean. Word-only control: token pooled then frame. Frame-only constant cancels on oriented within-frame contrast. For estimating donor scales in discovery, exclude the entire current family from every mean/support used for its endpoints; all held rows use only discovery. Record scope, support and exact mean key. Fully supported subgroup requires all 10 endpoint occurrences (target, both own donor frames and both peer donor frames) use frame+word. Minimum 12 eligible held families, 24 contrasts and 3 frames for a separate well-supported claim.',
    equation='C=mu(right)-mu(left), T=raw A(right)-A(left), R=T-C. Average two donor R vectors in F1/F2. Predict target R from same/other genus donor with one common scalar per method calibrated on discovery F3,F4 and clipped [0,1.5], as in 3234. Zero residual and unscaled residual arms. Also score full raw T vs C alone, C+predicted R, and indicative C target vs average donor C (same and peer). Report matched direction, raw-unit RMSE and extreme unit actual/predicted plus target/donor support. A target C computed from actual target words is available only retrospectively. No inference that residual removes all output preferences.',
    controls='Family-block shuffles: 19 fixed-point-free permutations from numpy default_rng(3235), lexicographically sorted discovery families, no duplicate permutation. Reassign all 4 species x 6 frame training label blocks by the same family permutation; preserves every frame/token frequency and number of distinct contributing families and the internal wording repetitions. Leave held evaluation token IDs unchanged for the lookup. Refit means and slopes per permutation. Store assignment, scale, per-edge mean-only RMSE and adjusted own/peer errors; treat 19 shuffles as a conditional comparison, not 19 extra samples. Compare mean-only RMSE with the per-edge average shuffled mean-only loss, frame-only and word-only. Also report average shuffled residual advantage and range.',
    tests='192 edges, average within each family then across 24. Primary residual claim: true-word adjusted scaled own beats both adjusted peer and zero residual, >=5% RMSE reduction and simultaneous one-sided family bootstrap lower >0 for both, positive against both individually in each F3-F6 and >=20 held families per frame. Secondary validity of subtraction: true-word mean-only forecast of RAW change vs zero and average shuffled mean-only forecast improves >=5% and simultaneous lower bounds >0 for both. Paired bootstrap 10000 families seed 3235; Bonferroni .0125 one-sided per comparison across 4. Directly quote the parent raw gap, compare Gadj = residual_peer_loss - residual_own_loss to parent Graw = raw_peer_loss - raw_own_loss in absolute raw activation units; report paired family 95% interval for Gadj/Graw using positive denominators and their count. This descriptive ratio is not fraction of memory or mediated variance. Report word-only and frame-only analogs; strict parent 4 edges/1 family, changing-word subsets and missing/fallback counts. Gate on all-ten-exact subgroup uses >=12 families/24 edges/3 frames, >=5% gain vs peer and one-sided .05 lower >0. Retain original 24 independent physical-pair criterion. No model forward or interventions.')
FILES=['questions.jsonl','case_results.jsonl','pairs.jsonl','native.npz','conclusion.json','fit.json','frozen-forecasts.jsonl','protocol.json']

def history(token):
    checked_dir(OUT,600*2**20,operation='扣除同词均值后的跨问法激活复现')
    c=Client(token_file=token);lookup=[]
    for field,q in [('method',METHOD),*(('q',q) for q in ['同词均值','去均值','剩余激活','同首词','同一答词','共同归因','读出敏感度','末层激活差','种加词','六个问法','严格匹配'])]:
        r=c.request('/runs?'+urlencode({field:q,'limit':80}));lookup.append(dict(query=q,total=r['total'],hits=[(v['id'],v['plan']['title']) for v in r['items']]))
    parents={}
    for d in [PARENT,BASE/'colour_word_communities_v1',BASE/'colour_activation_readout_v1',BASE/'epithet_early_pair_v1']:
        old=read(d/'closeout.json');ack=c.request('/runs/'+old['run']+'/receipt?verify=true');files={v['name']:v['sha256'] for v in ack['artifacts']}
        assert ack['readback_verified'] and old['receipt']==ack['receipt_sha256'] and files==read(d/'readback.json')
        parents[d.name]=dict(run=old['run'],receipt=old['receipt'],files=files)
    save(OUT/'history.json',dict(queries=lookup,parents=parents,increment=WHY))
    print([(r['query'],r['total']) for r in lookup],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    src=h['parents'][PARENT.name];assert all(file_sha(PARENT/n)==src['files'][n] for n in FILES)
    old=read(PARENT/'protocol.json');shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    sha=file_sha(OUT/'questions.jsonl');assert sha==old['dataset']['questions_file_sha256']
    code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in ['colour_residual_fit.py','colour_residual_evaluate.py','epithet_repeat_score.py','colour_community_fields.py']}
    p=old|dict(title=TITLE,objective=WHY,principle=RULE['equation'],criteria=RULE['tests'],
        hypothesis='扣除发现家族的问法与首词典型活动后，同一真实物种对的跨问法激活差仍有可复现增益。',
        alternatives='共同选词的典型活动、属名和种加词的词形、连续词表置信度或问法偏好。',
        entrypoint_sha256=code,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,revision=sha,exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
            selection=dict(rules=RULE,parents={k:s['receipt'] for k,s in h['parents'].items()},deps=deps,history=file_sha(OUT/'history.json')),
            required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    r=c.start(pf,'word-residual-'+digest(p)[:18],'analysis_only',WHY,src['run']);save(OUT/'registration.json',r)
    shutil.copyfile(__file__,OUT/'test.py');print(r['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from colour_residual_fit import run
        p=read(OUT/'protocol.json');assert (OUT/'registration.json').exists() and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items());run(p)
