import sys, time, json, traceback, shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)

"""CPU audit of exposed Qwen unaided colour targets and same-colour protection. No new model observations."""
import re
import numpy as np
from tools.provenance import provenance
from collections import Counter



LEXICON="""limousine|豪华轿车|artifact
coal|煤炭|material
computer monitor|电脑显示器|artifact
tuxedo|男士晚礼服|artifact|sense
crow|乌鸦|animal
penguin|企鹅|animal|pattern
raven|渡鸦|animal
television|电视机|artifact
tire|轮胎|artifact
remote control|遥控器|artifact
swimming pool|游泳池|place
blueberry|蓝莓|produce|cue
football|美式橄榄球|artifact|sense
burrito|墨西哥卷饼|food
nut (food)|坚果|food
camel|骆驼|animal
cattle|牛群|animal|sense
chocolate|巧克力|food
box|盒子|artifact|sense
coffee|咖啡|food
baseball glove|棒球手套|artifact
scorpion|蝎子|animal
tea|茶|food|sense
taco|墨西哥玉米卷|food
violin|小提琴|artifact
wood|木材|material
soil|土壤|material
deer|鹿|animal
hedgehog|刺猬|animal
coconut|椰子|produce
sandwich|三明治|food
wrench|扳手|artifact
rhinoceros|犀牛|animal
koala|考拉|animal
nail (construction)|铁钉|artifact
steel|钢材|material
wolf|狼|animal
chisel|凿子|artifact
elephant|大象|animal
cucumber|黄瓜|produce|cue
spinach|菠菜|produce
lime (fruit)|莱姆果|produce|cue
christmas tree|圣诞树|plant
zucchini|西葫芦|produce
asparagus|芦笋|produce
emerald|祖母绿|material|cue
grasshopper|蚱蜢|animal
houseplant|室内盆栽|plant
herb|香草植物|plant|sense
artichoke|洋蓟|produce
crocodile|鳄鱼|animal
palm tree|棕榈树|plant|cue
pea|豌豆|produce
broccoli|西兰花|produce
watermelon|西瓜|produce
willow|柳树|plant
pumpkin|南瓜|produce
carrot|胡萝卜|produce
basketball (ball)|篮球|artifact
flamingo|火烈鸟|animal
grape|葡萄|produce
blood|血液|material
beet|甜菜|produce
fire extinguisher|灭火器|artifact
raspberry|树莓|produce
stop sign|停车标志|artifact|sense
tomato|番茄|produce
ruby|红宝石|material|cue
cherry|樱桃|produce
ketchup|番茄酱|food
snowman|雪人|artifact
washing machine|洗衣机|artifact
bone|骨头|material
popcorn|爆米花|food
wedding dress|婚纱|artifact
whiteboard|白板|artifact|cue
egg|鸡蛋|food|sense
volleyball (ball)|排球|artifact
paper towel|厨房纸巾|artifact
pillow|枕头|artifact
saucer|茶碟|artifact
ivory|象牙|material|cue
golf ball|高尔夫球|artifact
lighthouse|灯塔|artifact
milk|牛奶|food
plate|盘子|artifact
polar bear|北极熊|animal
snow|雪|material
salt|食盐|food
sugar|食糖|food
cream|奶油|food|cue
rice|米饭|food|sense
toilet|马桶|artifact
toilet paper|卫生纸|artifact
hand dryer|干手机|artifact
tooth|牙齿|material
garlic|大蒜|produce
swan|天鹅|animal
diaper|尿布|artifact
flour|面粉|food
light bulb|灯泡|artifact
marshmallow|棉花糖|food|sense
bee|蜜蜂|animal|pattern
rubber ducky|橡皮鸭|artifact
corn|玉米|produce
tennis ball|网球|artifact
mustard (food)|芥末酱|food|sense
lemon|柠檬|produce|cue
banana|香蕉|produce
canary|金丝雀|animal|cue
butter|黄油|food|cue
pineapple|菠萝|produce"""
def review(src,f):
    data=read(src/'objects.json')
    lex={line.split('|')[0]:(line+'|').split('|')[1:4] for line in LEXICON.splitlines()}
    pool={r['noun']:r for r in data['objects'] if r['status']=='strict'}
    assert set(pool)==set(lex) and len(lex)==112
    table=[]
    for word,(zh,kind,flag) in lex.items():
        r=pool[word]
        literal=bool(re.search('红|橙|黄|绿|青|蓝|紫|黑|白|棕|灰|粉|褐',zh) or any(c in word for c in data['colors']))
        if literal:flag='cue'
        row=dict(noun=word,zh=zh,kind=kind,review=flag or 'primary',contains_colour=literal,
                 prior_fail=not r['retained']['cut@40'],label=r['label'],id=r['family'],prior_cases=r['cases'],
                 human_share=r['human_share'],original_split=r['split'])
        table.append(row)
        for case in r['cases']:print(json.dumps(dict(case_id=case,review=row['review'],id=r['family']),ensure_ascii=False),file=f)
    for r in data['objects']:
        if r['status']!='strict':
            for case in r['cases']:print(json.dumps(dict(case_id=case,review='prior_excluded',id=r['family'])),file=f)
    out=dict(rows=table,colors=data['colors'],exposure='P4438 old object set; bilingual labels curated here. Prior cut failures are fixed before new prompts.',
        limits='Typical appearance of the whole only. One bilingual candidate per English noun. Flags are conservative manual exclusions, not semantic validation.')
    save(OUT/'names.json',out)
    stats=Counter()
    subset={r['id']:r for r in table if r['review']=='primary'}
    with (OUT/'hard.jsonl').open('w',encoding='utf8') as h:
        for line in (src/'guards.jsonl').read_text(encoding='utf8').splitlines():
            x=json.loads(line)
            if x['pool']!='strict' or x['A'] not in subset or x['B'] not in subset:continue
            stats['pairs_times_target']+=1
            if not (x['global_A_only'] or x['global_B_only']):
                stats['hard']+=1
                print(json.dumps(dict(x,a_name=subset[x['A']]['noun'],b_name=subset[x['B']]['noun'])),file=h)
    step('names',1,1)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_material'),
        flags=dict(Counter(r['review'] for r in table)),labels=dict(Counter(r['label'] for r in subset.values())),
        old_losses=sum(r['prior_fail'] for r in subset.values()),stats=dict(stats),limits=out['limits'])

def main():
    global OUT
    src=BASE/'p4438/guards'
    OUT=BASE/'p4439'/'material'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='P4439 无给色物名逐义筛查和跨名称失色预测登记'
    crit='Archive curation of all 112 candidates, disclose colour strings and ambiguous senses. Preserve P4438 cut@40 failure as a frozen prediction. No new forward, no hypothesis test.'
    plan.update(title=title,objective=title,criteria=crit,
        hypothesis='物名字面和歧义可能污染同色保护库。',principle='按冻结翻译和词形筛查，保留扰动前预测。',alternatives='跨语言含义变化和多色物体。',
        analysis=dict(method_version='p4439-material-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['derived','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4439-material-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','补充逐物义中文名、色词歧义标记和跨名称读取风险预测，复用旧分数排除同色偏置可过条件。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.jsonl','conclusion.json','case_results.jsonl','objects.json','guards.jsonl']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(src,f)
        json.dumps(report,allow_nan=False)
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.jsonl':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','names.json':'derived','hard.jsonl':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
