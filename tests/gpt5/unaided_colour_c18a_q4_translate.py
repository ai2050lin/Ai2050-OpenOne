"""
Step C18a: sentence-level translation mechanism CALIBRATION (baseline round, no E-set credit).
C16 (Phase 3808) proved property-value-level cross-lingual re-keying: zh and en surface keys
are aliases to the same KV content, readout maps to the question-language word pool. This
round lifts the aliasing question to SENTENCE-LEVEL translation:
  factor (direction): z2e (source zh, slot "English: The ___") vs e2z (source en, slot "中文：___")
  factor (frame): F0 location / F1 container / F2 quality / F3 possession
Arms: 2 (z2e, e2z), rows/arm = 64 object-pairs x 4 frames = 256; total 512 rows. Scoring pool
= 128 entries (64 en + 64 zh), ALL single tokens verified against the Qwen3-4B tokenizer
(round1 19 clean pairs + round2 80 clean pairs, dedup, first 64; multi-token pairs excluded -
the C17b pool-dilution lesson). win = target-language object word; wrong = source-language
object word (COPY error: emitting the source token instead of translating).
No blocking arms (pure baseline calibration; causal round C18b preregistered to block the
source-object span KV read vs an inert-span control, contingent on this round).

Main judgement (preregistered, research/gpt5/docs/COLOUR_C18A_Q4_TRANSLATE_PREREG_v1.md):
  TRANSLATION-CALIBRATED: min(acc(z2e),acc(e2z)) >= 0.60 AND paired-margin Pearson rho
      (z2e vs e2z, object#frame content-key pairing) >= 0.30 -> freeze C18b causal round.
  TRANSLATION-WEAK-ALIAS: anchor passes but rho < 0.30 -> behaviour fine, cross-direction
      consistency weak; C18b design must not assume aliasing.
  NULL-BASELINE-ABSENT: anchor < 0.60 (R-MET-55 family; gaps/rho unreadable).
  TECH-FAIL: wiring gates. Calibration rounds earn no E-set credit (prereg section 5;
      stop-loss: C18 calibration budget = 3 rounds, then channel suspended).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic,monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_batch_layout as previous

RESULT=REPO/'tests/gpt5/result'
FIXED = RESULT / 'unaided_colour_c13_q4_bands_v1'  # 4B 结构继承基底（acquisition 骨架）
MDL4=REPO/'models/hf/qwen3-4b'   # C8/C17b 同源 4B 快照（引擎 kv_bf_qwen4.FOLDER 同源）
assert (MDL4/'tokenizer.json').is_file()
OUT = RESULT / 'unaided_colour_c18a_q4_translate_v1'
SMOKE = REPO / 'tests/gpt5_temp/unaided_colour_c18a_smoke'
SYNTHETIC = REPO / 'tests/glm5_temp/unaided_c18a_selftest'
REH = REPO / 'tests/gpt5_temp/unaided_colour_c18a_rehearsal'
SCRIPT = Path(__file__).resolve()
METHOD = 'unaided-colour-c18a-q4-translate.v1'
RUN = 'unaided-colour-c18a-q4-translate-v1'
BATCH = 12
WIDTH = 192
LAYERS = 36  # Qwen3-4B
SEED = 2026120808
BOOT = 2000
CAP = 1200  # 512 行 @B12；C17b 标定外推 <120s；launch 门=smoke 秒数 < CAP*0.5
# 64 个中英名词对（双语实测单 token：round1 19 对 + round2 80 对去重取前 64；硬编码，freeze 断言）
PAIRS = tuple([
    ('apple','苹果'),('banana','香蕉'),('grape','葡萄'),('lemon','柠檬'),('tiger','老虎'),
    ('rabbit','兔子'),('panda','熊猫'),('river','河流'),('garden','花园'),('bridge','桥'),
    ('planet','行星'),('castle','城堡'),('pepper','辣椒'),('pilot','飞行员'),('lawyer','律师'),
    ('singer','歌手'),('temple','寺庙'),('harbor','港口'),('anchor','锚'),
    ('dog','狗'),('cat','猫'),('bird','鸟'),('fish','鱼'),('horse','马'),('cow','牛'),
    ('pig','猪'),('lion','狮子'),('wolf','狼'),('bear','熊'),('fox','狐狸'),('snake','蛇'),
    ('duck','鸭'),('goose','鹅'),('frog','青蛙'),('whale','鲸'),('tree','树'),('flower','花'),
    ('book','书'),('cup','杯子'),('box','盒子'),('door','门'),('key','钥匙'),('clock','钟'),
    ('chair','椅子'),('bed','床'),('ship','船'),('train','火车'),('car','汽车'),('moon','月亮'),
    ('star','星星'),('sun','太阳'),('cloud','云'),('rain','雨'),('snow','雪'),('fire','火'),
    ('water','水'),('lamp','灯'),('knife','刀'),('spoon','勺'),('shell','贝壳'),('sword','剑'),
    ('drum','鼓'),('bell','铃'),('pearl','珍珠'),
])
assert len(PAIRS) == 64 and len({p[0] for p in PAIRS}) == 64 and len({p[1] for p in PAIRS}) == 64
# 计分池：64 en + 64 zh（全部实测单 token）。变量名沿用引擎的 COLORS（=池名列表）。
COLORS = [f'en:{e}' for e, _ in PAIRS] + [f'zh:{z}' for _, z in PAIRS]
assert len(COLORS) == 128 and len(set(COLORS)) == 128
N_OBJ = 64
# 4 帧：源句谓词（目标语言侧槽位脚手架恒定，谓词信息只在源句——因果可见性 AGENTS.md §4.10）
ZH_PRED = ('在桌子上。', '在篮子里。', '很新鲜。', '是我的。')
EN_PRED = (' is on the table.', ' is in the basket.', ' is fresh.', ' is mine.')
FRAMES = (0, 1, 2, 3)
GROUPS = ('z2e', 'e2z')
WINDOWS = {}
BLOCK_ARMS = ()
SMOKE_GROUPS = tuple(range(len(GROUPS)))  # 2 臂全覆 smoke/rehearsal（512 行，门全 exercised）
MATERIAL_TAG = 'unaided-colour-c18a-q4-translate.material.v1'
RAND_TAG = 'colour-c18a-random|not-' + MATERIAL_TAG
THRESHOLDS = dict(sham=.02, alpha=.05, base_gate=.60, gap=.15, resid=.05, share=.10, headcol=.35,
                  t_rho=.30)

RULE = dict(
    question='(句子级翻译机制校准轮，Qwen3-4B 纯基线) C16 证属性值级跨语言重键（KV 别名）。本轮升到句子级翻译：2 臂（z2e/e2z）× 4 帧，行/臂=64 对象×4 帧=256，总 512 行。计分池 128 项（64 en+64 zh 全单 token，实测筛选）。win=目标语言对象词，wrong=源语言对象词（copy 错误）。主判：锚硬门 min acc≥0.60 且跨方向配对 margin Pearson ρ（对象#帧内容键）≥0.30 → TRANSLATION-CALIBRATED（冻结 C18b 因果轮：阻断源对象 span KV vs 惰性对照）；锚过 ρ<0.30 → TRANSLATION-WEAK-ALIAS；锚败→NULL-BASELINE-ABSENT；技术门败→TECH-FAIL。校准轮不占 E 名额；止损：C18 预算 3 轮（预注册 §5）。',
    material='64 中英名词对（PAIRS 硬编码，双语实测单 token，freeze 断言）；4 帧 ZH_PRED/EN_PRED 硬编码（位置/容器/品质/领属）；z2e prompt=把下面的句子翻译成英文：\\n{zh}{zhp}\\nEnglish: The ___；e2z prompt=Translate the sentence into Chinese:\\nThe {en}{enp}\\n中文：___。2 臂 × 64 × 4=512 行；case_id 全隔离；MATERIAL_TAG=unaided-colour-c18a-q4-translate.material.v1。单模型 Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，36 层，C17b 同快照同引擎族）。',
    layout='2 组臂各自成组（每组 256 行），逐组批前向（批 12、宽 192）。无阻断臂（纯基线校准）。读出方向=池内 128 个 token id 集 mean 输入嵌入行单位化（自包含）。行为终点=末位池化 argmax（acc/copy_rate）与逐帧 acc 剖面；跨方向一致性=conf margin（S[win]−max other）按对象#帧配对 Pearson ρ（主判之一）；双投影终点=源对象位与末位各 36 层 × 128 方向投影全曲线（D25）。',
    arms='2 臂：z2e/e2z（方向因子；帧为臂内因子）。R-MTH-41：行字段显式（group,noun_span），4 帧内 z2e vs e2z logits 差>0（family#frame 内容键配对，禁索引直配）；布局同一性断言（同 direction×frame×object 臂 input_ids 逐位同源）。',
    endpoints='行为终点：acc（argmax==win）、copy_rate（argmax==wrong，直抄不译）、逐帧 acc 剖面（2 方向×4 帧）。跨方向一致性：配对 margin Pearson ρ（主判之一）。投影终点：源对象位+末位逐层 128 方向投影全曲线（源位投影检验"源位是否已携带目标映射"，D25）。锚硬门：min acc≥0.60（R-MET-55 族）。判据优先级 预测>剖面>点陈述（D24）。',
    gates='技术门：roundtrip 512/512 逐位；每臂首包 repeat 前向逐位相等；4 帧内 z2e vs e2z logits 最大差>0（R-MTH-41 内容键配对）；布局同一性断言。锚硬门：min(acc(z2e),acc(e2z))≥0.60 否则 NULL-BASELINE-ABSENT。任一技术门不过记 TECH-FAIL。',
    main='acc/copy_rate 逐臂；frame_acc 逐（方向,帧）；rho=配对 conf margin（z2e vs e2z，对象#帧键）Pearson。主判：anchor≥0.60 且 rho≥0.30 → TRANSLATION-CALIBRATED；anchor≥0.60 且 rho<0.30 → TRANSLATION-WEAK-ALIAS；anchor<0.60 → NULL-BASELINE-ABSENT。帧剖面：acc 随谓词帧的分布（副报）；copy_rate 剖面（直抄倾向，副报）。',
    verdict='1 技术门未过→TECH-FAIL。2 锚硬门败→NULL-BASELINE-ABSENT（禁解读 rho）。3 TRANSLATION-WEAK-ALIAS（E 记 NULL，D16 剖面档：行为成立、别名一致性弱；C18b 不得假设别名机制，先定位跨方向分歧来源）。4 TRANSLATION-CALIBRATED→校准轮不占 E 名额（预注册声明），产出=双方向 acc+ρ+帧剖面；因果轮（C18b：block 源对象 span KV 全深度 vs 惰性 span 对照，主判 acc 下降与 copy_rate 上升）凭本轮冻结。判决后不调阈值；修订仅预注册追加。止损：C18 校准+因果预算 3 轮用尽即挂起通道（预注册 §5 明示）。',
    power='64 对象 × 4 帧（n=256/臂）。acc 门 0.60 处 MDE≈0.06（α=.05 双侧 power=.80，D19/D23 报告）；ρ 门 0.30 以 n=256 配对样本功效 >0.99。512 行 @B12 折算 <120s；CAP=1200s（launch 门=smoke 秒数<600s）。smoke=rehearsal=全部 2 臂（门全 exercised）。',
    scope='只检验 64 名词对 × 4 帧谓词、Qwen3-4B 单模型、槽位单格式；校准轮无因果主张、不占 E 名额（预注册声明）；结论不推广到自由生成翻译、长句、跨模型族（D10/D22）。止损条款为预注册明示（§5），非事后追加。E 集记账见 verdict。')

def lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(s) for s in stream if s.strip()]


def J(x):
    if isinstance(x,dict):
        return {str(k):J(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [J(v) for v in x]
    if isinstance(x,np.ndarray):
        return J(x.tolist())
    if isinstance(x,(bool,np.bool_)):
        return bool(x)
    if isinstance(x,(int,np.integer)):
        return int(x)
    if isinstance(x,(float,np.floating)):
        x=float(x)
        return round(x,4) if np.isfinite(x) else None  # D19：缺测/未定义折算为 null，不折算为零
    return x


def enc(tok,s):
    return tok.encode(s).ids


def build_material(dest):
    # Deterministic translation-calibration material; 2 arms x 64 pairs x 4 frames.
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    rows=[]
    for g in GROUPS:
        z2e = g=='z2e'
        for ni,(en,zh) in enumerate(PAIRS):
            for frame in FRAMES:
                if z2e:
                    prompt=f'把下面的句子翻译成英文：\n{zh}{ZH_PRED[frame]}\nEnglish: The ___'
                    win=f'en:{en}';wrong=f'zh:{zh}'
                else:
                    prompt=f'Translate the sentence into Chinese:\nThe {en}{EN_PRED[frame]}\n中文：___'
                    win=f'zh:{zh}';wrong=f'en:{en}'
                ids=enc(tok,prompt)
                src_ids=enc(tok,zh) if z2e else enc(tok,f' {en}')
                def find(sub):
                    for st in range(len(ids)-len(sub)+1):
                        if ids[st:st+len(sub)]==sub:
                            return st
                    return None
                src=find(src_ids)
                assert src is not None,(g,ni,frame)
                assert len(ids)<=WIDTH-2,(g,ni,frame,len(ids))
                cid=hashlib.sha256(f'{MATERIAL_TAG}|{g}|{ni}|{frame}'.encode()).hexdigest()[:12]
                rows.append(dict(source=MATERIAL_TAG,group=g,k=0,id=len(rows),family=f'n{ni}',noun=en if z2e else zh,
                    frame=frame,wrong=wrong,base_winner=win,base_m=2.5,conflict='',
                    prompt=prompt,input_ids=list(ids),
                    noun_span=list(range(src,src+len(src_ids))),teach_span=list(range(src,src+len(src_ids))),
                    pp_span=[],block_span=[],
                    case_id=cid,n_tok=len(ids)))
    assert len(rows)==len(GROUPS)*N_OBJ*len(FRAMES)
    assert len({r['case_id'] for r in rows})==len(rows)
    # 布局同一性断言（R-MTH-41 扩展）：同 direction×frame×object 臂 input_ids 逐位同源（本轮臂=方向，帧为臂内因子，断言同源行唯一）
    byk={}
    for r in rows:
        key=(r['family'],r['frame'],r['group'])
        byk.setdefault(key,[]).append(r['input_ids'])
    for k,v in byk.items():
        assert len({tuple(x) for x in v})==1,('layout mismatch',k)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='\n') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows
def group_rows(qs):
    return {g:[q for q in qs if q['group']==g] for g in GROUPS}


def packets(rows):
    rows=sorted(rows,key=lambda r:r['case_id'])
    return [dict(rows=rows[i:i+BATCH],real=len(rows[i:i+BATCH])) for i in range(0,len(rows),BATCH)]


def dependencies():
    names=['tests/glm5/kv_bf_qwen4.py',
           'tests/gpt5/c022_bounded_bf16_reader.py','tests/gpt5/unaided_colour_batch_layout.py',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
           'tests/gpt5/result/unaided_colour_c17b_q4_agrcalib_v1/conclusion.json',
           'research/gpt5/docs/COLOUR_C18A_Q4_TRANSLATE_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}
def power():
    return dict(unit='64 object-pairs x 4 frames per arm',per_arm=256,
        gate='acc anchor 0.60: MDE~0.06 (alpha=.05 two-sided, power=.80); rho 0.30 gate power>0.99 at n=256 paired',
        mde_note='MDE reported before entry (D19/D23); anchor gate min(acc)>=0.60 (R-MET-55 family)')
def provisional_spec():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    choices=[]
    for name in COLORS:
        sub=name[3:]  # strip 'en:'/'zh:'
        ids=enc(tok,(' '+sub) if name.startswith('en:') else sub)
        assert len(ids)==1,f'pool token not single: {name} -> {ids}'
        choices.append(list(ids))
    return dict(choices=choices,colors=COLORS,objects=[],groups=list(GROUPS),
        block_layers=dict(windows={},rule='no blocking arms in C18a (pure baseline calibration)'),
        seed=SEED,bootstrap=BOOT,thresholds=THRESHOLDS,power=power(),
        layers=LAYERS,batch=BATCH,width=WIDTH,
        rand_tag_sha256=hashlib.sha256(RAND_TAG.encode()).hexdigest())
def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','翻译'),('q','跨语言'),('q','重键'),('q','别名')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={}
    for tag,rec in (('C13-4B',FIXED),('C17b',RESULT/'unaided_colour_c17b_q4_agrcalib_v1'),
                    ('C16',RESULT/'unaided_colour_c16_q4_rekey_v1')):
        try:
            p=Path(read(rec/'run-location.json')['record'])
            parents[tag+' '+p.name]=parent_receipt(cli,p,('protocol.json','conclusion.json'))
        except Exception as e:  # noqa: BLE001
            parents[tag+' local']=dict(sha256=file_sha(rec/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},
        parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json')
    old=read(FIXED/'protocol.json');acq=old['acquisition']
    rows=build_material(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl')
    assert len(qs)==len(GROUPS)*N_OBJ*len(FRAMES) and max(len(q['input_ids']) for q in qs)<=WIDTH-2
    code=file_sha(SCRIPT)
    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_groups=list(SMOKE_GROUPS))
    plan=old|dict(title='C18a 句子级翻译机制校准轮：z2e/e2z 双方向 × 4 帧（纯基线，C16 别名假设的句子级推广）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='主假设（H_ALIAS-SENT，C16 句子级推广）：双方向 acc≥0.60 且跨方向 margin ρ≥0.30 → TRANSLATION-CALIBRATED（翻译=KV 内容寻址+目标语言词池映射，C18b 阻断源对象 span 因果检验）；备择一（H_REENCODE）：acc≥0.60 但 ρ<0.30 → TRANSLATION-WEAK-ALIAS（翻译走独立重编码管线，跨方向响应分歧）；备择二：NULL-BASELINE-ABSENT；备择三：TECH-FAIL。',
        alternatives='KV 别名翻译 vs 独立重编码管线（主设计）；copy_rate 直抄倾向剖面（副报）；逐帧谓词剖面（副报）；基线漂移（R-MET-55 族硬门）。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c18a-q4-translate',revision='v1',case_count=len(qs),exposure=RULE['material'],
            questions_file_sha256=sha,tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),model_snapshot=snapshot(MDL4)),
        acquisition=acq|dict(model_snapshot=snapshot(MDL4),tokenizer_sha256=file_sha(MDL4/'tokenizer.json'),
            inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer','noun_ask_projection_all_layers','last_projection_all_layers'],boundary=RULE['arms']+' '+RULE['endpoints'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=len(qs),groups=len(GROUPS),power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)
def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL4)==acq['model_snapshot'] and file_sha(MDL4/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    assert (SMOKE/'technical.json').exists(),'technical smoke must precede the formal run'
    st=read(SMOKE/'technical.json')
    assert st['roundtrip_exact']==st['roundtrip_total'] and st['repeat_equal'],'smoke gate failed'
    fam=st['family_max_abs']
    for k in FRAMES:
        assert fam[f'F{k}_dirdiff']>0,f'F{k} direction-manipulation gate failed'
    assert st['seconds']*(len(GROUPS)/max(1,len(st['per_packet'])))<CAP*0.5,'projected run time exceeds half the cap'
    rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['groups']==len(GROUPS) and (REH/'c18a-profile.md').exists(),'record-mode rehearsal must precede the formal run'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='COLOUR_C18A_Q4_TRANSLATE_PREREG_v1 的预注册执行（校准轮，不占 E 名额，内置止损条款）：C16 属性值级重键的句子级推广。2 臂 × 64 对 × 4 帧=512 行。中心无同口径运行（方法键与关键词查重）。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)
def make_masks(rows,width=WIDTH):
    """Right-aligned layout: source-object column, causal mask, and per-row block key mask."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    valid=np.zeros((len(rows),width),dtype=bool)
    noun_first=np.zeros(len(rows),dtype=np.int64)
    block=np.zeros((len(rows),width),dtype=bool)
    for i,q in enumerate(rows):
        n=len(q['input_ids']);valid[i,width-n:]=True
        noun_first[i]=off[i]+q['noun_span'][0]
        for s in q['block_span']:
            block[i,off[i]+s]=True
    return valid,noun_first,block


def run_group(model,group_rows_,spec,choices,dirs_t,rand_t,repeat,start,progress,index,total):
    """Forward one arm-group over its packets; returns per-packet scores + per-layer source-position projections."""
    import torch as t
    from real_object_color_atlas import logits_info
    K=len(COLORS)
    gname=group_rows_[0]['group']
    is_block=gname in WINDOWS  # 本轮无阻断臂；接口保留与 C17c 同构
    blocked_layers=set(WINDOWS.get(gname,()))
    n_pack=len(packets(group_rows_))
    S_all=[];proj_all=[];last_all=[];top_all=[];cids=[];lg_all=[];rep=None
    for pi,packet in enumerate(packets(group_rows_)):
        rows=packet['rows'];n=packet['real']
        padded=rows+[rows[-1]]*(BATCH-len(rows))
        valid,nfirst,blockm=make_masks(padded)
        t_=model.t
        ids=t_.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t_.long,device='cuda')
        vb=t_.as_tensor(valid,device='cuda')
        for i,q in enumerate(padded):
            m=len(q['input_ids']);ids[i,-m:]=t_.tensor(q['input_ids'],device='cuda')
        pos=(vb.cumsum(-1)-1).masked_fill(~vb,0)
        mask=vb[:,None,None,:]&t_.ones(WIDTH,WIDTH,dtype=t_.bool,device='cuda').tril()
        blocked=t_.as_tensor(blockm,device='cuda')[:,None,None,:]  # (B,1,1,W) key mask
        x0=model.decoder.embed_tokens(ids)
        ang=model.rope(x0.cuda(),pos)
        xb=x0.cuda()
        projp=np.zeros((n,LAYERS,K),np.float16)
        projl=np.zeros((n,LAYERS,K),np.float16)
        for b in range(LAYERS):
            if is_block and b in blocked_layers:
                mask_b=mask&(~blocked)
            else:
                mask_b=mask
            with model.block(b) as layer:
                q,k,v=model.qkv(layer,xb,ang)
                z=model.attention(layer,q,k,v,mask_b)  # qwen4: returns (n,seq,q_dim)!=hidden; residual add via o_proj below
                p=xb+layer.self_attn.o_proj(z)
                h=layer.post_attention_layernorm(p)
                hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                xb=p+layer.mlp.down_proj(hh)
            nf_t=t_.as_tensor(nfirst[:n],device='cuda')
            projp[:,b,:]=(xb[t_.arange(n,device='cuda'),nf_t].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
            # 双位置捕获：末位（行为决策位）同行同层投影（源对象位 = projp）
            projl[:,b,:]=(xb[:n,-1].float()@dirs_t[b].T).cpu().numpy().astype(np.float16)
        lg=model.logits(xb[:n,-1])
        lgf=lg.float()
        S=logits_info(lg,choices).cpu().numpy().astype(np.float32)
        lg_all.append(lg)  # 跨 packet 收集：接线门需全行 logits 与 case_ids 对齐（C17c lg_first 修复沿用）
        S_all.append(S);proj_all.append(projp);last_all.append(projl);top_all.append(lgf.argmax(-1).cpu().numpy())
        cids+=[q['case_id'] for q in rows]
        if pi==0 and repeat:
            xb2=x0.cuda()
            for b in range(LAYERS):
                if is_block and b in blocked_layers:  # repeat 必须复刻第一遍的同款掩码
                    mask_b=mask&(~blocked)
                else:
                    mask_b=mask
                with model.block(b) as layer:
                    q,k,v=model.qkv(layer,xb2,ang)
                    z=model.attention(layer,q,k,v,mask_b)  # qwen4: no reshape_as
                    p=xb2+layer.self_attn.o_proj(z)
                    h=layer.post_attention_layernorm(p)
                    hh=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                    xb2=p+layer.mlp.down_proj(hh)
            again=model.logits(xb2[:n,-1])
            rep=dict(repeat_equal=bool(t.equal(again,lg)),repeat_max_abs=float((again.float()-lgf).abs().max()))
        progress(f'group {index+1}/{total} packet {pi+1}/{n_pack}',(index*n_pack+pi+1)*LAYERS,total*n_pack*LAYERS,start,model)
    return dict(group=gname,S=np.concatenate(S_all,0),proj=np.concatenate(proj_all,0),
        proj_last=np.concatenate(last_all,0),
        top=np.concatenate(top_all,0),case_ids=cids,lg_first=t.cat(lg_all,0),rep=rep)


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_qwen4 import Engine
    from long_color_binding import progress
    global model_tok
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(OUT/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    choices=spec['choices'];gr=group_rows(qs)
    groups=[GROUPS[i] for i in (SMOKE_GROUPS if (smoke or rehearsal) else range(len(GROUPS)))]
    K=len(COLORS)
    tech=[];start=monotonic()
    print(f'Loading BF16 Qwen3-4B engine; {len(groups)} groups; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    from tokenizers import Tokenizer
    model_tok=Tokenizer.from_file(str(MDL4/'tokenizer.json'))
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            # pool readout directions from input-embedding rows (self-contained)
            E=model.decoder.embed_tokens.weight.detach()
            dirs=np.zeros((LAYERS,K,E.shape[-1]),np.float32)
            for c in range(K):
                rows_tok=spec['choices'][c]
                v=E[t.tensor(rows_tok,device='cuda')].float().mean(0)
                dirs[:,c,:]=v.cpu().numpy()
            dirs/=np.linalg.norm(dirs,axis=2,keepdims=True)+1e-12
            rrng=np.random.default_rng(int.from_bytes(hashlib.sha256(RAND_TAG.encode()).digest()[:8],'little'))
            rand_dirs=rrng.normal(size=(LAYERS,K,E.shape[-1])).astype(np.float32)
            rand_dirs/=np.linalg.norm(rand_dirs,axis=2,keepdims=True)+1e-12
            dirs_t=t.as_tensor(dirs,device='cuda',dtype=t.float32)
            rand_t=t.as_tensor(rand_dirs,device='cuda',dtype=t.float32)
            got={}
            for gi,g in enumerate(groups):
                outs=run_group(model,gr[g],spec,choices,dirs_t,rand_t,True,start,progress,gi,len(groups))
                got[g]=outs
                tech.append(dict(group=g,n=len(outs['case_ids']),seconds=round(monotonic()-start,1),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),rep=outs['rep']))
                print(json.dumps(tech[-1],ensure_ascii=False),flush=True)
            # 接线门（R-MTH-41）：4 帧内 z2e vs e2z logits 最大差 >0（family#frame 内容键配对，禁索引直配）
            qof={q['case_id']:q for q in qs}
            def keys(g):
                return [qof[c]['family']+'#'+str(qof[c]['frame']) for c in got[g]['case_ids']]
            famdiff={}
            for k in FRAMES:
                ga,gb='z2e','e2z'
                if ga not in got or gb not in got:
                    continue
                ias=[i for i,key in enumerate(keys(ga)) if key.endswith(f'#{k}')]
                ibs=[i for i,key in enumerate(keys(gb)) if key.endswith(f'#{k}')]
                ka=[keys(ga)[i] for i in ias];ia={key:i for i,key in zip(ias,ka)}
                pairs=[(ia[key],i) for i,key in enumerate(keys(gb)) if key in ia]
                aa=[x for x,_ in pairs];bb=[y for _,y in pairs]
                d=(got[ga]['lg_first'][aa].float()-got[gb]['lg_first'][bb].float()).abs()
                famdiff[f'F{k}_dirdiff']=float(d.max())
            for g in got:got[g]['lg_first']=None  # 全行 logits 仅接线门使用，用毕即释（显存预算）
            run_set={c for g in groups for c in got[g]['case_ids']}
            qs_run=[q for q in qs if q['case_id'] in run_set]  # roundtrip 只对实际采集的行计
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,groups=len(groups),
                rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                roundtrip_exact=sum(1 for q in qs_run if q['prompt']==model_tok.decode(q['input_ids'])),
                roundtrip_total=len(qs_run),
                repeat_equal=all(x['rep'] is not None and x['rep']['repeat_equal'] for x in tech),
                repeat_max_abs=max([x['rep']['repeat_max_abs'] for x in tech if x['rep']] or [0.]),
                sham_max_kl=0.0,
                family_max_abs=famdiff,
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),per_packet=tech)
            order=[(g,c) for g in groups for c in got[g]['case_ids']]
            S=np.concatenate([got[g]['S'] for g in groups],0)
            proj=np.concatenate([got[g]['proj'] for g in groups],0)
            proj_last=np.concatenate([got[g]['proj_last'] for g in groups],0)
            top=np.concatenate([got[g]['top'] for g in groups],0)
            np.savez_compressed(dest/'scan-raw.npz',scores=S,proj=proj,proj_last=proj_last,top=top,
                groups=np.array([g for g,c in order]),case_ids=np.array([c for g,c in order]))
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)
def bootstat(X,draws):
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()) if len(X) else 0.,lo=float(X.mean()) if len(X) else 0.,hi=float(X.mean()) if len(X) else 0.,p=1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    th=spec['thresholds']
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    tech=read(work/'technical.json')
    groups=raw['groups'].tolist();cases=raw['case_ids'].tolist()
    row_of={c:i for i,c in enumerate(cases)}
    qs=[q for q in qs if q['case_id'] in row_of]
    order=np.array([row_of[q['case_id']] for q in qs])  # R-MTH-38
    S=raw['scores'].astype(np.float32)[order]
    PR=raw['proj'].astype(np.float32)[order]
    PL=raw['proj_last'].astype(np.float32)[order]
    G=np.array([q['group'] for q in qs])
    win=np.array([COLORS.index(q['base_winner']) for q in qs])
    wrong=np.array([COLORS.index(q['wrong']) for q in qs])
    def acc_ind(g):
        return (S[G==g].argmax(-1)==win[G==g]).astype(np.float64)
    def copy_ind(g):
        return (S[G==g].argmax(-1)==wrong[G==g]).astype(np.float64)
    arms=[a for a in GROUPS if (G==a).any()]
    acc={a:round(float(acc_ind(a).mean()),4) for a in arms}
    copyr={a:round(float(copy_ind(a).mean()),4) for a in arms}
    frame_acc={}
    for g in arms:
        for k in FRAMES:
            m=(G==g)&np.array([q['frame']==k for q in qs])
            frame_acc[f'{g}-F{k}']=round(float((S[m].argmax(-1)==win[m]).mean()),4) if m.any() else None
    # 主判之一：跨方向配对 conf margin Pearson ρ（对象#帧内容键配对）
    def conf_margin(g):
        X=S[G==g]
        w=win[G==g]
        mask=np.ones_like(X,dtype=bool);mask[np.arange(len(X)),w]=False
        return X[np.arange(len(X)),w]-np.where(mask,X,-np.inf).max(-1)
    rho=None;rho_n=0
    if 'z2e' in arms and 'e2z' in arms:
        qof={q['case_id']:q for q in qs}
        kz=[qof[c]['family']+'#'+str(qof[c]['frame']) for c in cases if G[cases.index(c)]=='z2e'] if False else \
           [qof[c]['family']+'#'+str(qof[c]['frame']) for i,c in enumerate(cases) if G[i]=='z2e']
        ke=[qof[c]['family']+'#'+str(qof[c]['frame']) for i,c in enumerate(cases) if G[i]=='e2z']
        iz={k:i for i,k in enumerate(kz)}
        pairs=[(iz[k],i) for i,k in enumerate(ke) if k in iz]
        if pairs:
            a=np.array([conf_margin('z2e')[x] for x,_ in pairs])
            b=np.array([conf_margin('e2z')[y] for _,y in pairs])
            rho_n=len(pairs)
            if a.std()>0 and b.std()>0:
                rho=round(float(np.corrcoef(a,b)[0,1]),4)
    anchor=min(acc.get('z2e',float('nan')),acc.get('e2z',float('nan')))
    def margin(PX,g):
        X=PX[G==g].astype(np.float32)
        w=win[G==g]
        return (np.take_along_axis(X,w[:,None,None],axis=2)).mean(0).squeeze(-1)
    traj={}
    for arm in arms:
        mn=margin(PR,arm);ml=margin(PL,arm)
        traj[arm]=dict(src=dict(final=round(float(mn[-1]),3),
            every4={f'L{l}':round(float(mn[l]),3) for l in range(0,LAYERS,4)}),
            last=dict(final=round(float(ml[-1]),3),
            every4={f'L{l}':round(float(ml[l]),3) for l in range(0,LAYERS,4)}))
    beh={a2:dict(acc=acc[a2],copy_rate=copyr[a2]) for a2 in arms}
    fa=tech['family_max_abs']
    present_frames=sorted({q['frame'] for q in qs})
    tech_ok=bool(tech['roundtrip_exact']==tech['roundtrip_total']==len(qs) and tech['repeat_equal']
        and all(fa.get(f'F{k}_dirdiff',0.)>0 for k in present_frames if (G==f'z2e').any() and (G==f'e2z').any()))
    th=THRESHOLDS;label='TRANSLATE-CALIB@2arm'
    if not tech_ok:
        verdict=dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    elif not (anchor>=th['base_gate']):
        verdict=dict(verdict=f'NULL-BASELINE-ABSENT（双方向锚 min acc={anchor} < {th["base_gate"]}，R-MET-55 族）× {label}',
            next_step='测量口径不成立：禁解读 rho，先修材料/计分')
    elif rho is None or rho<th['t_rho']:
        verdict=dict(verdict=f'TRANSLATION-WEAK-ALIAS（锚过 acc={acc}，ρ={rho}<{th["t_rho"]}，n_pair={rho_n}）× {label}',
            next_step='行为成立但跨方向响应分歧：翻译不（弱）共享同一 KV 内容寻址；C18b 不得假设别名机制，先按帧剖面定位分歧来源（E 记 NULL，D16 剖面档）')
    else:
        verdict=dict(verdict=f'TRANSLATION-CALIBRATED（锚过 acc={acc}，ρ={rho}≥{th["t_rho"]}，n_pair={rho_n}）× {label}',
            next_step='校准轮不占 E 名额：按预注册冻结 C18b 因果轮（block 源对象 span KV 全深度 vs 惰性 span 对照，主判 acc 下降与 copy_rate 上升）；C16 别名机制获句子级推广候选')
    conclusion=dict(schema='unaided-colour-c18a-q4-translate.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=tech_ok,
        acc=J(acc),copy_rate=J(copyr),frame_acc=J(frame_acc),anchor_acc=J(anchor),
        rho=J(rho),rho_n=int(rho_n),trajectories=J(traj),behavior=J(beh),verdict=J(verdict),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MTH-41 wiring assertions (4 frames z2e-vs-e2z logits diff >0, family#frame content-key pairing); R-MET-55-family anchor gate min(acc)>=0.60; stop-loss clause preregistered (C18 budget = 3 rounds then channel suspended); calibration round earns no E-set credit.')
    prof=['# C18a 句子级翻译校准轮（Qwen3-4B，z2e/e2z × 4 帧，64 对 × 4 帧=256/臂）剖面','',
        f"anchor min acc={anchor}（硬门 ≥{th['base_gate']}，z2e={acc.get('z2e')} / e2z={acc.get('e2z')}）",
        f"copy_rate: "+" ".join(f"{k}={v}" for k,v in copyr.items()),
        f"frame_acc: "+" ".join(f"{k}={v}" for k,v in frame_acc.items()),
        f"rho(配对 conf margin)={rho}（门 ≥{th['t_rho']}，n_pair={rho_n}）",
        '',f"判决：{verdict['verdict']}",'']
    (out/'c18a-profile.md').write_text('\n'.join(prof)+'\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i2,q in enumerate(qs):
            row=dict(case_id=str(q['case_id']),group=str(q['group']),family=str(q['family']),frame=int(q['frame']),
                win=str(q['base_winner']),wrong=str(q['wrong']),
                winner=COLORS[int(S[i2].argmax())],correct=bool(S[i2].argmax()==win[i2]),
                copy=bool(S[i2].argmax()==wrong[i2]),
                base_m=float(q['base_m']))
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(out/'conclusion.json',conclusion)
    return conclusion
def selftest():
    spec=dict(provisional_spec())
    n_o=8;n_f=2  # 每臂 16 行（2 帧）
    K=len(COLORS)
    # R-MTH-42：四档判决全覆盖 + 门键名对照（F{0,1}_dirdiff 与 acquire 汇总键一致）。
    # calibrated: acc=1.0 且 ρ≈1；weak: ρ≈−1；nullbase: acc=0；techfail: F0_dirdiff=0。
    def make():
        rows=[]
        for g in GROUPS:
            for ni in range(n_o):
                for frame in range(n_f):
                    en,zh=PAIRS[ni]
                    if g=='z2e':
                        win=f'en:{en}';wrong=f'zh:{zh}'
                    else:
                        win=f'zh:{zh}';wrong=f'en:{en}'
                    rows.append(dict(case_id=f'{g}-n{ni}-{frame}',group=g,k=0,family=f'n{ni}',frame=frame,
                        wrong=wrong,base_winner=win,base_m=2.5,prompt='x',conflict='',
                        input_ids=list(range(12)),noun_span=[2],teach_span=[2],pp_span=[],
                        block_span=[]))
        return rows
    def run(scen):
        folder=SYNTHETIC/scen;folder.mkdir(parents=True,exist_ok=True)
        qs2=make();n=len(qs2)
        S=np.zeros((n,K),np.float32)
        proj=np.full((n,LAYERS,K),0.2,np.float16)
        projl=np.full((n,LAYERS,K),0.2,np.float16)
        top=np.zeros(n,np.int64)
        for i,q in enumerate(qs2):
            wi=COLORS.index(q['base_winner'])
            top[i]=wi
            if scen=='nullbase':
                S[i,:]=3.;S[i,(wi+1)%K]=3.2  # win 非最大 → acc=0
            else:
                # conf margin 按对象索引确定性变化：calibrated 两臂同相；weak 反相（双方 margin 均保持正，win 仍为 argmax）
                idx=int(q['family'][1:])%8
                m=0.5+0.05*idx
                if scen=='weak' and q['group']=='e2z':
                    m=0.9-0.05*idx
                S[i,:]=3.;S[i,wi]=3.+m
        famd={f'F{k}_dirdiff':0. if (scen=='techfail' and k==0) else 1. for k in range(n_f)}
        tech=dict(layout=[12,10],smoke=False,groups=len(GROUPS),rows=n,seconds=1.,
            roundtrip_exact=n,roundtrip_total=n,repeat_equal=True,repeat_max_abs=0.,
            sham_max_kl=0.,family_max_abs=famd,cuda_max_gb=1.,per_packet=[])
        np.savez_compressed(folder/'scan-raw.npz',scores=S,proj=proj,proj_last=projl,top=top,
            groups=np.array([q['group'] for q in qs2]),case_ids=np.array([q['case_id'] for q in qs2]))
        save(folder/'technical.json',tech)
        return analyse(folder,spec,qs2)['verdict']['verdict']
    got={sc:run(sc) for sc in ('calibrated','weak','nullbase','techfail')}
    assert got['calibrated'].startswith('TRANSLATION-CALIBRATED'),got
    assert got['weak'].startswith('TRANSLATION-WEAK-ALIAS'),got
    assert got['nullbase'].startswith('NULL-BASELINE-ABSENT'),got
    assert got['techfail'].startswith('TECH-FAIL'),got
    print(json.dumps(dict(selftest='ok',verdicts=got),ensure_ascii=False),flush=True)
    return 0
def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items())
    declared={}
    def keep(name,role,retention=None):
        declared[name]=dict(path=name,role=role,retention=retention or ('important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=list(declared.values())))
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        keep('scan-raw.npz','native_field');keep('technical.json','reproducibility')
        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c18a-profile.md','derived')
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('scan-raw.npz','native_field'),('technical.json','reproducibility')):
            if (work/name).is_file():
                keep(name,role)
        prior=read(work/'conclusion.json') if (work/'conclusion.json').exists() else {}
        save(work/'conclusion.json',prior|dict(technical_failure=fail))
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','c18a-profile.md','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def rehearsal():
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','c18a-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=9000,check=True)
    spec=provisional_spec();qs=lines(OUT/'questions.jsonl')
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),cases=len(qs),
        groups=len(GROUPS),verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(cases=len(qs),verdict=conclusion['verdict']['verdict']),ensure_ascii=False),flush=True)
    return 0


def smoke():
    assert not (OUT/'run-location.json').exists()
    checked_dir(SMOKE,256*2**20,operation='C18a 句子级翻译校准技术试跑')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--smoke'],timeout=9000,check=True)
    report_=read(SMOKE/'technical.json')
    print(json.dumps({k:v for k,v in report_.items() if k!='per_packet'},ensure_ascii=False,indent=1),flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv,'--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'smoke':smoke,'readback':read_back,
                  'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
