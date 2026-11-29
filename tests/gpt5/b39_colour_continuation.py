"""Register the exposed green/gray first-step interventions and their missing continuations."""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from deploy.test_archive_client import Client, save, runtime_identity
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha, digest, validate_plan

D=ROOT/'tests/gpt5/result/b39_colour_continuation_v1'
R=D.parent
METHOD='unaided-b39-first-step-colour-continuation.v1'
TITLE='只在首步改变 B39 后，物名续文会改报颜色还是只推迟报色'
WHY='复用暴露的39个物义两问法的首步干预；首次沿这些实际首词分支保留后续自然贪心原文、逐词和截断，区分真实改色与格式变化。'
FILES={'native':('routine-work/run-7tfvu44i','routine-run-7tfvu44i-1795708025384067000'),
       'overlap':('routine-work/run-oncw5p51','routine-run-oncw5p51-1795713620047359800'),
       'dose':('routine-work/run-bt3tadh4','routine-run-bt3tadh4-1795713963849275400')}
RULE=dict(population='All and only 78 exposed historical photo-name questions, 39 repeated senses. Bare completion prompts, zero options and no colour clue. Compare within each parent run and prompt, not independent families or real-object memory.',
    design='Parent native, explicit physical restoration, 32-unit suppression, signed rotation, dose-matched decoy; all historical last-layer shared/exclusive/control arms of both overlap and common-dose. Earlier B29 edits, head controls and downstream rescue after head change have altered caches and are outside the first-step-only B39 hypothesis; preserve their metadata and missing reason. Report parent dose flags; no pooling of regimens. Main comparison 32-unit suppression vs own rotation with native and decoy benchmarks.',
    generate='Same snapshot and tokenizer, BF16 CUDA. Replay clean fixed [12,64] first step and verify all 11 archived scores (1e-5 absolute tolerance), native top, restoration and saved activation values. Reuse original verified first-step arm with stored argmax and exact prompt; an edit strictly downstream of all prefix KV cannot change later computation conditional on same first ID. Deduplicate exactly per question/first ID. For step 2 onward recompute full real unmodified prefix with 12x64 left-padded BF16 (extend only if necessary); raw tokens up to and including EOS, maximum 32 new tokens. No forced subsequent answers. Stop affected cases on calibration failure.',
    metrics='Record raw text with word boundaries and first explicit affirmative colour separate from any mention. Primary outcome is difference in colour assigned by first complete affirmative answer clause on arms versus native; same colour later, alternative colour, not comparable, response truncated before usable clause and no colour separate. Bare narrative completions can have an identifiable first clause before EOS/budget; score full-response conservative EOS-only parser separately. Never treat punctuation alone as semantic change. Report all competing colour mentions and ambiguity. Unit is sense; two frames repeated. Matched pairs only for comparisons; retain excluded ones and reasons. If fewer than 12 independent senses change first token per comparison, report counts/descriptive bounds only. No unattended extrapolation from exposed old cases.',
    controls='No links to unverified real-instance colour. No new weight fitting or selection; reuse old geometry/calibration and actual dose, reference only for scoring. Simple comparison uses first-token label. Independent token review of hill, gravel and all first-token divergences. Stable shared first IDs do not count as new causal replications.')

def read(path):
    return json.loads(path.read_text('utf8'))

def rows(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]

def write_rows(path,data):
    with path.open('w',encoding='utf8') as f:
        for row in data:
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')

def search(token):
    checked_dir(D,512*2**20,operation=TITLE)
    client=Client(token_file=token)
    result=[]
    for field,term in [('method',METHOD)]+[('q',x) for x in ('绿灰','报色','完整回答','首步干预','物名续文','末层选词','照片物类','多步自由生成')]:
        q=client.request('/runs?'+urlencode({field:term,'limit':100}))
        result.append(dict(field=field,term=term,total=q['total'],items=[(v['id'],v['plan']['title']) for v in q['items']]))
    parents={}
    for k,(sub,rid) in FILES.items():
        w=R/sub
        proof=client.request('/runs/'+rid+'/receipt?verify=true')
        assert proof['readback_verified']
        remote={v['name']:v['sha256'] for v in proof['artifacts']}
        for n in ('case_results.jsonl','questions.jsonl','protocol.json','conclusion.json'):
            assert file_sha(w/n)==remote[n]
        parents[k]=dict(run=rid,receipt=proof['receipt_sha256'],files=remote,work=sub,generation=read(w/'protocol.json')['acquisition']['generation'])
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(), queries=result,parents=parents,prior=read(R/'apple_cut_time_v1/next-history.json'),new_validation=WHY))
    print([(v['term'],v['total']) for v in result],flush=True)

def register(token):
    from b39_continuation_frame import frame
    h=read(D/'history.json')
    assert h['queries'][0]['total']==0 or (D/'registration.json').is_file()
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'])
    qs,inventory=frame()
    write_rows(D/'questions.jsonl',qs)
    save(D/'frame.json',inventory)
    versions={f:file_sha(ROOT/f) for f in ['tests/gpt5/'+x for x in ('b39_colour_continuation.py','b39_continuation_frame.py','b39_continuation_run.py','b39_continuation_arms.py','b39_continuation_score.py','unaided_colour_answer_parser.py','real_object_color_atlas.py')]+['tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']}
    base=read(R/FILES['native'][0]/'protocol.json')
    key=file_sha(D/'questions.jsonl');entry=versions['tests/gpt5/b39_colour_continuation.py']
    plan=base|dict(title=TITLE,objective=WHY,criteria=RULE['metrics'],alternatives=RULE['controls'],principle=RULE['generate'],hypothesis='部分首步改词会改变回答最先肯定的颜色，部分只改变标点和报色位置。',entrypoint_sha256=entry,execution_args=['collect'],
       dataset=base['dataset']|dict(id=METHOD,revision='1',case_count=len(qs),questions_file_sha256=key,content_sha256=key,exposure=RULE['population'],split_manifest_sha256=file_sha(D/'frame.json')),
       acquisition=base['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=key,code_sha256=digest(versions),entrypoint_sha256=entry,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],batch=12,width=64,greedy=True,max_new_tokens=32),capture=dict(layers=[39],targets=[],readouts=['prompt last token','generated step'],boundary=RULE['generate'])),
       analysis=dict(method_version=METHOD,selection=RULE|dict(versions=versions,receipts=[a['receipt'] for a in h['parents'].values()]),code_sha256=digest(versions),scoring_sha256=versions['tests/gpt5/b39_continuation_score.py'],required_artifact_roles=['native_field','questions','case_results','results']))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert all('same_analysis_key' not in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'b39-continuation-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='collect':
        from b39_continuation_run import collect
        collect()
    else:
        {'search':search,'register':register}[sys.argv[1]](sys.argv[2])
