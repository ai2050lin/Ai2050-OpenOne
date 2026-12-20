"""New, colour-free paired prompts for the behavioral prediction. No assigned truth labels."""
import re
import p4455_source as src
from p4455_source import c,read,save,file_sha,digest,need,np,Path,parent,cap,check_write,freeze,BASE
from p4454_contract import validate_plan,Client,runtime_identity
from tokenizers import Tokenizer
PILOT=BASE/'p4455'/'panel'/'local'
PILOT_INDEX='8cee36a64140994522f36c86bd3d9198d78622d7c1663c333ab50927b4e89884'
ROOT=BASE/'p4455'/'panel2'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
D=ROOT/'local'
SOURCE='4126a0d91feac45632bb5c552bb4d86b03441a847773a11568d7c1ac4529e935'
SCRIPTS=[Path(__file__).resolve(),*[c.HERE/('p4455_'+s+'.py') for s in ['source','run','scores']],*c.CODE]
# Separate ingredients or conventional food names. None are P4440 names. No real-world colour labels.
DEV=[
 'coconut','cauliflower','chestnut','bamboo shoot','beetroot','zucchini','mushroom','turnip',
 'taro','fig','plum','guava','olive','walnut','celery stalk','roasted coffee bean',
 'hard-boiled egg','baked cheesecake','croissant','dumpling','macaron','marshmallow','bagel','sausage']
TEST=[
 'mango','avocado','passion fruit','persimmon','star fruit','dates','sapodilla','jackfruit',
 'gooseberry','currant','cranberry','raspberry','mulberry','durian','prickly pear fruit','breadfruit',
 'garlic clove','onion','leek','ginger root','lotus root','carrot','cassava','water chestnut',
 'asparagus spear','fennel bulb','okra pod','artichoke','edamame pod','corn kernel','pea','lentil',
 'peanut','pistachio','cashew','hazelnut','pecan','macadamia nut','sunflower seed','sesame seed',
 'brie cheese','mozzarella ball','feta cheese','gouda cheese','rice ball','sugar cube','ice cube','tofu block',
 'powdered doughnut','steamed bun','rice cake','sourdough loaf','plain cracker','pretzel','waffle','pancake',
 'chocolate truffle','vanilla ice cream sandwich','yogurt coated raisin','cream puff','cinnamon roll','meringue cookie','marzipan','mochi',
 'fish ball','crab stick','scallop','shrimp','salmon fillet','lobster tail','oyster','squid ring',
 'roast beef','grilled chicken breast','pork chop','bacon strip','meatball','ham slice','sushi roll','spring roll']
# Ambiguous/variable objects are retained. Unit of resampling is the named food.
TEXT=[
 ('Give the typical color of the requested part of this food in one English word.\n','Food','Part',('outer surface','interior'),'\nThe answer is "'),
 ('For the food specified below, give the usual color of the indicated region in one English word.\n','Food','Part',('outside','inside'),'\nThe answer is "')]
ARMS=['base','sham','off','off7339','off15287','swap_u','swap_g','swap_both','mean_u','b33_off',
      'b33_rescue_u','b33_only_u','match0','match1','match2','match3']
SCOPE='New model-behaviour panel. No normative truth, edit, centre archival or persistent changes.'
RULE=('One local Qwen3-14B CUDA BF16 SDPA, seed 4440. All last prompt positions; batch 8, width 64, fixed prefix. '
      '24 discovery and 80 other food names disjoint from P4440 (lexical split, no genus or world truth claim). '
      'All names x two orders x two new quoted frames x two roles. No colour choices or gold in prompts. '
      'First run discovery only. Stop if unique colour first token <65% overall or <50% either frame. '
      'Freeze selection on discovery before processing other names. Never exclude test failures. '
      'Repeat B34 9998 off, matched legacy 7339 and 15287 separately, test intensity match ratios [0.8,1.25] again. '
      'Skin/interior exchange of 9998 gate, up input and both; same role mean up from discovery only. '
      'For B33 MLP compute a_j = pooled discovery inverse RMS of B34 post * dot(gamma34*Wup34[9998], Wdown33[:,j]); '
      'rank by positive covariance share of a_j*z33_j in role differences of u34 centered over items per frame/order. '
      'Pick one largest positive. Four controls by nearest absolute log ratio of RMS(z33)*norm(Wdown33) on discovery. '
      'B33 product off, same off with original u34 restored, and B33 intact with only induced u34. '
      'Exact sham and earlier positions. Distinguish direct projection, real u34 response, rescue and full first token. '
      'Primary response: 48 colour logits M=max(white tokens)-max(other colour tokens). Also strict full first-token hue. '
      'Test preregistered predictions on evaluation only. Define retention cohorts using baseline unique colour by model. '
      'Analyse loss of same colour incl non-colour and tie separately, flip, raw and equal-name, frames and order. '
      'At least 12 distinct names per white/other x interior/exterior cell, >=50% unique hue each test frame. '
      'White-selective for role if mean per-name white loss minus other >=0.20, paired name-bootstrap percentile '
      '95% lower >0, positive difference in both frames, white loss exceeds both single matched controls by >=0.10 '
      'and both controls in range on discovery; otherwise retain component results only. 4000 resamples seed 4455. '
      'If both roles pass, white effect not confined to interiors; no negative inference from low power. '
      'Compare M shift predictors fit discovery only: constant, frame/order/part, B34 natural -z times one scalar '
      'with intercept; no test intervention used as input. Report RMSE, compare all and separate frame. '
      'B33 pathway candidate passes if 4/4 control energies in range and centered paired covariance share of measured '
      'u_base-u_b33off >=.10 and exceeds max absolute control share +.02 on evaluation in both frames. '
      'For delta M from B33, require u-rescue RMS and u-only error RMS each <=0.70 x original RMS per frame and '
      'original RMS>=0.25. Report full token damage independently. No threshold revisions. '
      'Restored exact product, inner/outer factor donor involution, identity of all unrequested product entries. '
      'Record all layer states at four positions in natural pass, B33 input, native B33 and B34, all final states. '
      'Resources 2700 s, 7 GiB D disk, 12 GiB free dedicated, 9 GiB RAM+commit, low-water abort. No upload. '
      'Revision after discovery-only gate failure 43/96 in frame 1. No evaluation data seen. Replace frame 1; '
      'reuse original frame 0 discovery states through B33 input. Require identical base scores for unchanged prompts.')

def questions():
    old=c.questions()
    md=parent.MDL
    snap=old['snapshot']
    need(file_sha(md/'tokenizer.json')==snap['hashes']['tokenizer.json'],'tokenizer')
    tok=Tokenizer.from_file(str(md/'tokenizer.json'))
    names=DEV+TEST
    need(len(DEV)==24 and len(TEST)==80 and len(set(names))==104 and
         set(names).isdisjoint(r['noun'] for r in old['cases']),'lexical split')
    cases=[]
    color=old['design']['colors']
    for i,name in enumerate(names):
        for f,(start,N,P,parts,end) in enumerate(TEXT):
            for order in ('NP','PN'):
                for r,part in enumerate(parts):
                    text=start
                    offsets={}
                    for k in order:
                        label,value=(N,name) if k=='N' else (P,part)
                        text+=label+':\n'
                        offsets[k]=len(text),len(text)+len(value)
                        text+=value+'\n'
                    text=text[:-1]+end
                    t=tok.encode(text,add_special_tokens=False)
                    spans={k:[j for j,(u,v) in enumerate(t.offsets) if u<b and v>a] for k,(a,b) in offsets.items()}
                    need(tok.decode(t.ids)==text and len(t.ids)<=64 and
                         set(re.findall('[a-z]+',text.lower())).isdisjoint(color),'prompt')
                    for k,(a,b) in offsets.items():
                        need(tok.decode([t.ids[j] for j in spans[k]])==text[a:b],'span')
                    pos=[spans[k][-1] for k in order]+[max(spans['N']+spans['P'])+1,len(t.ids)-1]
                    need(pos==sorted(set(pos)) and max(pos)<64,'visibility')
                    cases.append(dict(case_id=f'{i}:{f}:{order}:{r}',item=i,form=f,order=order,role=r,phrase=part,
                         noun=name,stage='discovery' if i<len(DEV) else 'evaluation',text=text,ids=t.ids,spans=spans,pos=pos))
    need(len(set(r['text'] for r in cases))==832,'duplicate')
    return dict(cases=cases,snapshot=snap,design={k:old['design'][k] for k in ('colors','choices')})

def plan(q):
    need(file_sha(src.D/'index.json')==SOURCE and read(src.D/'index.json')['state']=='completed','P4455 source')
    need(file_sha(PILOT/'index.json')==PILOT_INDEX and read(PILOT/'index.json')['state']=='failed'
         and not (PILOT/'evaluation').exists(),'pilot identity')
    scripts={f.name:file_sha(f) for f in SCRIPTS}
    p=read(c.PLAN)
    acq=p['acquisition']
    acq.update(code_sha256=digest(scripts),entrypoint_sha256=scripts['p4455_run.py'],environment_sha256=digest(runtime_identity()),
          inputs_sha256=digest([r['ids'] for r in q['cases']]),questions_file_sha256=digest(q),
          capture=dict(layers=list(range(41)),targets=['B34/U9998','B34/U7339','B34/U15287'],readouts=['noun','part','newline','answer'],
              boundary='No colour given, final position only for interventions. Natural 4-position field. All 17408 B33 and B34 MLP units recorded. B33 target and controls frozen by discovery rule.',
              arms=ARMS,batch=8,pad=64))
    p.update(title='P4455 新物名下 B33 单元到 B34 上投影 9998 的因果路径与白色回答',objective='区分仅内部效应和共有白色读出。',
      hypothesis='9998 关闭在内外部均选择性损伤白色首词，B33 的一列能经该上投影解释下游改变。',
      principle='新物名先发现再冻结，原生单元关闭、匹配对照、上投影单独恢复和复现。',
      alternatives='部位偏差、格式、普遍降分、其他通道或同幅扰动。',criteria=RULE,
      family_ids=['p4455-food-region-natural-v1'],
      dataset=dict(id='p4455-food-paired',revision='v2',case_count=832,content_sha256=digest(q),exposure=SCOPE,
         questions_file_sha256=digest(q),split_manifest_sha256=digest([(x['case_id'],x['stage'],x['noun']) for x in q['cases']])),
      analysis=dict(method_version='p4455-white-path-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(scripts=scripts,source=SOURCE,pilot=PILOT_INDEX,arms=ARMS),required_artifact_roles=['case_results','native_field']))
    validate_plan(p)
    return p
