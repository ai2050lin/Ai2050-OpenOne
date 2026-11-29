"""Register a discovery-only cross-frame transfer analysis on existing native fields."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

from unaided_colour_answer_audit import PARENT, OUT as AUDIT, ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan

OUT = AUDIT.parent/'unaided_colour_position_transfer_v1'
ENTRY = Path(__file__).resolve()
SCORE = ENTRY.with_name('unaided_position_score.py')
METHOD = 'unaided-coda-native-cross-frame-position-transfer.v1'
WHY = '用同一物名、同一原生轨迹检验具体颜色在读完物名、读到属性、标点及答前的跨句式可读性，以及问颜色相对问形状新增的信息。'
RULES = {
    'scope':'Discovery only, all 20 known families and 80 original trials of the registered pilot. No held-out corpus, new inference, causal claim, or behavioral promotion. Predict CoDa modal colour, including on the shape arm.',
    'fit':'At each site, train only on colour prompts of the other frame excluding the entire held family. Use the same training center, L2 normalization, intercept and dual ridge lambda=1 for both arms at that site. All 11 classes, fixed order, no answer tokens or held labels as inputs. Leave all families in, even singletons. Preserve signed class scores, argmax and ties.',
    'baselines':'Training label frequency; same coarse category (fallback prior); top 5 character-trigram Jaccard neighbors (tie by noun); mean subject-span static embedding and last subject token embedding. Add 16 independent per-family random sign masks, shared over arms and frames, preserving raw norms, same decoder and layer/site. Average control score operators. Seeds 3198 and 193198.',
    'metric':'For each question use the true-colour score minus the mean of ten alternatives. These are linear decoder scores, not probabilities. Aggregate once per held family per frame. Report top1 and ties separately. Align both requests and noun prefixes bitwise.',
    'primary':'At B39 each of the three post-noun sites must exceed its corresponding shape arm, colour at the noun, all five simple controls and its randomized control. Statistic per site is the minimum mean advantage over these contrasts and both frame directions. Test the best qualifying site with max-over-three statistic calibrated by 1999 whole-family colour-label permutations, recomputing all linear fits including priors. Require positive advantage and adjusted p<=.05; controls and thresholds frozen. Compare noun to baselines separately as a descriptive measure; before/write/after B20 are descriptive, no site selection for confirmation.',
    'validation':'Recompute primary predictions with independent feature-space centering and dual ridge solves bypassing the Gram implementation. Preserve all disagreements, unseen classes, and recorded outputs. Native colour and shape fields at the noun and their predictions must coincide. Known behavior and independent-material gates remain binding for subsequent causal experiments.'
}

def history(token):
    checked_dir(OUT, 300*2**20, operation='复用无档案四位置原生轨迹')
    c=Client(token_file=token)
    queries=[]
    for k,v in [('method',METHOD),('q','无档案'),('q','属性请求'),('q','读完物名')]:
        rows=c.request('/runs?'+urlencode({k:v,'limit':30}))
        queries.append(dict(term=v,total=rows['total'],items=[(r['id'],r['plan']['title']) for r in rows['items']]))
    receipts={}
    for directory in [PARENT,AUDIT,AUDIT.parent/'unaided_name_colour_memory_v1',AUDIT.parent/'unaided_colour_shape_request_v1']:
        ack=read(directory/'closeout.json')
        server=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert server['readback_verified'] and not server['missing_core_roles'] and server['receipt_sha256']==ack['receipt']
        hashes={a['name']:a['sha256'] for a in server['artifacts']}
        names=['conclusion.json','case_results.jsonl']
        if directory==PARENT:
            names+=['questions.jsonl','protocol.json','native.json','view-check.json','物品原值-3D.html',*read(PARENT/'native.json')['files']]
        assert all(file_sha(directory/n)==hashes[n] for n in names)
        receipts[ack['run']]={'receipt':ack['receipt'],'hashes':{n:hashes[n] for n in names}}
    save(OUT/'history.json',dict(queries=queries,receipts=receipts,parent=read(PARENT/'closeout.json')['run'],increment=WHY))
    print([(q['term'],q['total']) for q in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json')
    assert h['queries'][0]['total']==0
    base=read(PARENT/'protocol.json')
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    analytical=base['analysis']|dict(method_version=METHOD,code_sha256=digest([file_sha(ENTRY),file_sha(SCORE)]),
        scoring_sha256=digest(RULES),selection=dict(rules=RULES,score=file_sha(SCORE),history=file_sha(OUT/'history.json')),
        required_artifact_roles=['questions','case_results','results','evidence'])
    plan=base|dict(title='无档案物体典型色在提问前后的跨句式读出',objective=WHY,principle=RULES['fit'],
        hypothesis='问颜色后出现可跨物名和句式预测具体典型色的增量。',alternatives=RULES['baselines'],
        criteria=RULES['primary'],analysis=analytical,entrypoint_sha256=file_sha(ENTRY),execution_args=['analyse'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert any(r['run_id']==h['parent'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert all('same_analysis_key' not in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'unaided-position-'+digest(plan)[:18],'analysis_only',WHY,h['parent'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from unaided_position_score import analyse
        analyse()
