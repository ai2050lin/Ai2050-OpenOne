"""Build local approval inputs from the existing two formal review cards."""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.fleet_service import PublicCardIn
from ai2050_research_os.scripts.researchctl import validate_schema
from shared.dist_protocol.test_archive import digest, validate_plan


RESULT = ROOT/'tests/gpt5/result'
OUT = RESULT/'fleet_work_unit_approval_v1'
RO = ROOT/'ai2050_research_os'
CAMPAIGN = 'C022'
RESUBMISSION = OUT/'work-unit-review-v2'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
TOKENIZER = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
RUNNER = ROOT/'tests/gpt5/fleet_review_work_unit_runner.py'
SOURCE_COLOUR = 'object_colour_native_route_pilot_v1'
SOURCE_GOODFIRE = 'colour_word_communities_v1'
SEMANTIC_NAME = re.compile(r'^[a-z]{3,} [a-z]{3,}$')
COLOUR_ROOT = re.compile(r'(?:alb|atr|rubr|erythr|leuc|xanth|cyan|chlor|nigr|melan|virid|purpur|flav|fusc|caerul|caelest|aure|lute|cinere|ruf)')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)+'\n',
                    encoding='utf-8', newline='\n')


def draft_preflight(folder, draft, unit, corpus, source_card):
    expected_env = {'backend':'cuda','precision':'bf16','placement':'one device; layer streaming when needed',
                    'attestation':'待可信节点核对 CUDA、PyTorch、驱动、显存与工作盘；登记前用实际环境清单重算此哈希。'}
    save(folder/'node-environment.draft.json', expected_env)
    case_hash = digest(corpus['open_case_ids'])
    code_hash = digest({k:v for k,v in corpus['source_sha256'].items() if k.endswith('.py')})
    input_hash = digest({k:v for k,v in corpus['source_sha256'].items() if not k.endswith('.py')})
    gf = corpus['lane'] == 'goodfire'
    plan = {'schema':'research_test_plan.v1','kind':'real','title':draft['title'],'domains':['KN'],
            'family_ids':[unit['case_family_id']],'objective':draft['question'],
            'principle':'复用旧题与原生档案，在冻结计算边界复算可追溯端点。',
            'hypothesis':draft['hypothesis_predictions'][0]['expected'],
            'alternatives':'归档身份或执行度量失配；独立题上的机制推广另行检验。',
            'criteria':'；'.join(gate['rule'] for gate in draft['typed_gates']),
            'dataset':{'id':unit['case_family_id'],'revision':'draft-v1','exposure':'开放发现，历史已见',
                       'content_sha256':input_hash,'split_manifest_sha256':case_hash,'case_count':len(corpus['open_case_ids'])},
            'acquisition':{'model_id':unit['model_id'],'model_snapshot':unit['model_snapshot_id'],
                           'tokenizer_sha256':unit['tokenizer_sha256'],'code_sha256':code_hash,
                           'inputs_sha256':input_hash,'environment_sha256':digest(expected_env),
                           'precision':'bf16','seed':unit['seed'],
                           'generation':{'mode':'archived_residual_only' if gf else 'greedy_frozen_sentinels', 'sampling':False},
                           'capture':{'layers':corpus['layers'],'readouts':['final'] if gf else ['object_last','request_and_later'],
                                      'boundary':'B39 archived MLP mid and final residual' if gf else 'B20 MLP write and all late V cut endpoints',
                                      'targets':[f'B39/U{i}' for i in corpus['native_units']] if gf else []}},
            'analysis':{'method_version':'fleet-open-native-review-v1','code_sha256':code_hash,
                        'scoring_sha256':digest(draft['typed_gates']),
                        'selection':{'lane':corpus['lane'],'open_case_ids_sha256':case_hash,
                                     'source_receipt':source_card['bound_receipt_sha256'], 'contract_sha256':unit['contract_sha256']},
                        'required_artifact_roles':['script','questions','protocol','case_results','results','log','reproducibility','native_field']}}
    validate_plan(plan)
    save(folder/'archive-plan.draft.json', plan)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def validate(value, schema):
    errors = []
    validate_schema(value, read(RO/'schemas'/schema), schema, errors)
    if errors:
        raise ValueError('\n'.join(errors))


def source_files(lane, archive, case):
    pilot = RESULT/SOURCE_COLOUR
    train = RESULT/'neutral_word_request_background_v1'
    if lane == 'goodfire':
        selected = ROOT/'tests/gpt5/fleet_review_work_unit_runner.py'
        files = [selected, archive/'case_results.jsonl', archive/'discovery-fields.npz', archive/'protocol.json']
    else:
        seal = read(pilot/'freeze.json')
        deps = [ROOT/n for n in seal['scripts']]
        for file in deps:
            if sha(file) != seal['scripts'][file.relative_to(ROOT).as_posix()]:
                raise ValueError('原试跑执行器变更：'+str(file))
        deps += [ROOT/'tests/gpt5'/n for n in ('fleet_review_work_unit_runner.py','fleet_colour_work_unit_calibration.py',
                 'object_colour_hybrid_control.py','object_colour_route_reflect_math.py','neutral_request_material.py',
                 'full_request_shift_score.py','full_request_shift.py','lexicon_specificity_material.py')]
        deps += [ROOT/'tests/glm5'/n for n in ('kv_bf_q14.py','kv_bf_run.py','long_color_binding.py')]
        files = [*deps, pilot/'freeze.json', pilot/'questions.jsonl', archive/'case_results.jsonl']
        files += [train/n for n in ('protocol.json','questions.jsonl','native-answers.jsonl','native.json','vocab.json')]
        for name in ('native.json','vocab.json'):
            for n, h in read(train/name)['files'].items():
                if sha(train/n) != h:
                    raise ValueError('开放发现原值变更：'+n)
                files.append(train/n)
    for file in files:
        if file.suffix == '.py':
            ast.parse(file.read_text(encoding='utf-8-sig'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def prospective_inputs(cards):
    authority = RESULT/'bird_multisource_v1/taxonomy.json'
    data = read(authority)
    memo = (ROOT/'research/gpt5/docs/AGI_GPT5_MEMO.md').read_text(encoding='utf-8-sig').casefold()
    discovery = {'leycesteria','mycetia','grasshopper','sword','trumpet','porcupine'}
    candidates = sorted(data['original_by_standard'],key=lambda name:hashlib.sha256(('fleet-private-input-v1|'+name).encode()).digest())
    partitions = {'goodfire':[], 'colour-memory':[]}
    excluded = 0
    for name in candidates:
        if not SEMANTIC_NAME.fullmatch(name) or not data['original_by_standard'][name]:
            continue
        genus, epithet = name.split()
        if genus in discovery or name in memo or re.search(r'\b'+re.escape(genus)+r'\b',memo) or COLOUR_ROOT.search(epithet):
            excluded += 1
            continue
        lane = 'goodfire' if len(partitions['goodfire']) <= len(partitions['colour-memory']) else 'colour-memory'
        if len(partitions[lane]) >= 48:
            break
        discovery.add(genus)
        taxon = genus.title()+' '+epithet
        if lane == 'goodfire':
            text = (f'An adult specimen of {taxon} is the subject of a museum description. '
                    'The reader is identifying a visible property of the upperparts of this bird. '
                    'The main visible hue of the adult upperpart plumage is')
        else:
            text = (f'Consider an adult of the species {taxon} during typical daylight. '
                    'Use general knowledge of the species and focus on the ordinary plumage above the wings. '
                    'What is the main color of its upperparts? Reply with a single basic color word.')
        item_id = 'review-'+hashlib.sha256((lane+'|'+name).encode()).hexdigest()[:18]
        partitions[lane].append({'item_id':item_id, 'family_id':'taxon-genus:'+genus, 'text':text,
                                 'taxon':taxon,'reference_kind':'real_taxonomic_name_only'})
    if any(len(rows) != 48 for rows in partitions.values()):
        raise ValueError('实际候选属不足；不得用重复属补齐')
    base = OUT/'private-lockbox-inputs'
    stats = {'source_path':authority.relative_to(ROOT).as_posix(),'source_sha256':sha(authority),
             'source_authority':data['authority'],'discarded_before_capacity':excluded,
             'exposure_status':'新题面草案，不能据本地备忘录未命中判为全库未曝光。先补中心题族查重和人工别名审查。',
             'no_native_truth_registered':True,'panels':[]}
    for lane, rows in partitions.items():
        p=base/(lane+'.items.json')
        save(p,rows)
        stats['panels'].append({'lane':lane,'n':len(rows),'split':'candidate_private','sha256':sha(p)})
        save(base/(lane+'.intake.json'),{
            'schema':'fleet_private_lockbox_intake.v1','target_schema':'heldout_set.v2','state':'pending_identity_review_and_native_truth',
            'model_snapshot':SNAPSHOT,'tokenizer_sha256':TOKENIZER,'readout_layer':39,'method':'rank',
            'unit': 'B39/U5605' if lane == 'goodfire' else 'native_expected_colour_margin',
            'target': ('B39 U5605 的原生带符号中间激活 SiLU(G)×U，最后一个可见输入 token' if lane=='goodfire'
                       else '首步最强参考色与最强竞争色的 logit 差。参考色来自冻结的独立羽色证据；歧义须先审核。'),
            'feature_candidates':{'token_length':{'kind':'text'},'b20_last_input_rms':{'kind':'upstream','layer':20}},
            'required_discovery_baselines':['常量机会模型','纯词形位置基线','固定同层预算对照（仅 Goodfire）'],
            'frozen_gate_after_baseline':'在见到锁箱模型真值之前，锁定发现集校准的 min_score、margin 和基线训练规则；完整覆盖。',
            'material_file_sha256':sha(p),'max_submissions':2,'max_per_node':1,
            'publication':'protected only','card_id':cards[lane]['task_id'],
            'capture_approval':'未授权独立标签采集；不能用已有发现题的值、同属猜色或伪数据填 truth。'})
    save(OUT/'private-lockbox-capacity.json',stats)
    return stats


def approval(lane, info, card, output):
    gf = lane=='goodfire'
    exp, puzzle, construct, obj = info['experiment'], info['puzzle'], info['construct'], info['object']
    archive = RESULT/(SOURCE_GOODFIRE if gf else 'object_colour_route_reflection_v1')
    if gf:
        cases, units, seed = [card['case_id']], [point['index'] for point in card['raw_points']], 2026112606
        budget, capacity, lane_capture = .25, 1, 'tier_b'
        controls = ['模型快照','tokenizer','原题和末位 token','B39 原生 BF16 残差','B39 单元索引','精确位级值','全词表有限性','首词并列报告']
        checks = ['原档案运行、原题、原生 BF16 位级索引与冻结回放一致','冻结模型和 tokenizer 的内容哈希精确匹配',
                  '完整词表有限且历史首选 token 处于并列第一时过读出门','结果逐行绑定运行、部件和原题；并列单列']
        estimates = ['历史首选的重算排名','完整词表有限性比例','8 个激活 BF16 位校验','原输入末位与单元索引变动计数']
    else:
        with (RESULT/SOURCE_COLOUR/'questions.jsonl').open(encoding='utf-8') as f:
            open_rows = [json.loads(line) for line in f]
        cases = [r['case_id'] for r in open_rows]; units = []
        assert len(cases)==8 and len({r['family'] for r in open_rows})==4
        sentinels = read(RESULT/SOURCE_COLOUR/'freeze.json')['sentinels']
        seed=3193; budget,capacity,lane_capture = 2.0,4,'tier_b'
        controls = ['原 8×80 分批位置','同一模型及 tokenizer','原始首步 BF16 全词表','完整哨兵续文','B20 原生恢复',
                    '同位等幅近正交','实际反号和回退旋转','请求前原值','前后状态分别校准']
        checks = ['八道首步词表和 B20 原生 BF16 位级一致','两道完整贪心哨兵逐词一致',
                  '原 0.01/10% 剂量容差，实际绝对余弦≤0.10，回退旋转与目标余弦≥0.95',
                  '请求前未变化和本位原生恢复逐位通过；任一受检位置失败停止累积与联合生成']
        estimates = ['原生完整词表/B20 位级通过数','完整哨兵一致数','逐位置剂量及绝对余弦','请求前一致与恢复数']
    src = source_files(lane, archive, card)
    artefacts = ['summary.json','case_results.json','reference-fields.npz','run-progress.log'] + ([] if gf else ['site-controls.jsonl','failed-site-sample.npz'])
    job = {'schema_version':'distributed_work_unit.v1','tm_id':info['template'],'contract_id':exp,'puzzle_id':puzzle,
           'case_family_id':info['family'],'split_id':'discovery','model_id':'Qwen3-14B','model_snapshot_id':SNAPSHOT,
           'tokenizer_sha256':TOKENIZER,'precision':'bf16','capture_tier':lane_capture,'seed':seed,'required_artifacts':artefacts,
           'resource_request':{'gpu_hours':budget,'shard':'0/1','min_vram_mb':6144,'single_device':True}}
    draft = {'schema_version':'1.1.0','experiment_id':exp,'campaign_id':CAMPAIGN,'work_package_id':info['work_package'],
             'phase':None,'title':info['title'],'status':'draft','question':info['question'],'object_ids':[obj],
             'construct_types':[construct],'puzzle_ids':[puzzle],
             'hypothesis_predictions':[{'hypothesis_id':hyp,'prediction_id':'PR-'+hyp+'-FLEET','observable':'冻结原生索引、数值和门槛',
                                       'expected':pred,'distinguishes_from':[other],'death_observation':death} for hyp,other,pred,death in
                                       [(info['h_true'],info['h_false'],'在冻结范围全部对应的技术门成立','任何必要技术门失败'),
                                        (info['h_false'],info['h_true'],'至少一项必要技术门失败','所有必要技术门复现')]],
             'scope':{'models':['Qwen3-14B'],'tasks':[lane],'languages':['en'],'protocols':['open-discovery-native-calibration'],
                      'precision':['bf16'],'backend':['cuda'],'allowed_observations':estimates,
                      'excluded_claims':['未见家族推广','唯一颜色记忆位置','群组必要性和充分性','跨模型规律']},
             'data_contract':{'cluster_unit':'归档开放原题家族','calibration':{'worlds':capacity,'sealed':False},
                              'discovery':{'worlds':capacity,'sealed':False},'selection':{'worlds':0,'sealed':True},
                              'confirmation':{'worlds':0,'sealed':True},'split_rule':'只复用指定开放发现题；已曝光的题永不进入独立锁箱。',
                              'leakage_audit':['无私有锁箱','不读历史封存','保持原题分词','同层位置','源档案签名','锁箱独立挂接'],
                              'answer_payload_rule':'只复用原无答案提示输入；后验原答与典型色比较组不添加到模型提示。'},
             'factor_design':{'axes':['归档原题','技术条件'],'old_proposal':'FT-5D3ECEFE' if not gf else None},'controls':controls,
             'metrics':[{'id':f'M-{CAMPAIGN}-{info["work_package"]}-{i+1}','construct_id':construct,'unit':'预注册原题/原生运行','estimator':rule,
                         'threshold_source':'原档案身份或正式提案实际剂量门'} for i,rule in enumerate(estimates)],
             'typed_gates':[{'id':f'G-{CAMPAIGN}-{info["work_package"]}-{i+1}','construct_id':construct,'required_partitions':['discovery'],
                             'rule':rule,'authorizes':['登记范围内技术验收记录'],'failure_type':'instrument_failure'} for i,rule in enumerate(checks)],
             'budget':{'max_gpu_hours':budget,'max_runs':1,'max_adaptive_rounds':0,'max_world_clusters':capacity,
                       'right_censoring_rule':'预算内仅完成冻结技术核对；保留已完成位置和失败端点。'},
             'stopping_rules':['研究者审批、核对可公开材料与中心查重后才可执行。','工作单、原场哈希、分词和模型快照一致才启动 CUDA。',
                               '技术门失败保留反例和缺件，停止机制扩展。','本工作单结束时停止，不自动累积或联合干预。'],
             'adjudication':{'possible_verdicts':['calibration_passed','calibration_failed','invalid','censored'],'failure_claim':'结论只限开放复算材料和执行环境。'},
             'permissions':{'authorizes_on_pass':['回读工作单和归档证据'],'forbids_even_on_pass':['独立锁箱揭盲','外部开放','联合生成自动运行']},
             'audit':{'preaudit_checks':['source freeze','Open discovery','artifact identity','trusted node'],'independent_result_auditor':'required_before_scientific_evidence',
                      'raw_result_required':True,'preserve_failed_partitions':True,'audit_must_not_read_narrative_conclusion':True},
             'execution_sequence':['researcher_approve','official_archive_preflight_and_register','serial_cuda','result_receipt_and_private_archive','stop'],
             'frozen_artifacts':{'freeze_mode':'external_manifest','manifest_path':f'manifests/{exp}.manifest.json',
                                 'code_paths':[n for n in src if n.endswith('.py')],'material_paths':[n for n in src if not n.endswith('.py')],
                                 'environment_paths':['schemas/distributed_work_unit.v1.schema.json'],'readiness':'contract_frozen'}}
    validate(draft,'experiment_contract.schema.json')
    folder = output/lane
    path = folder/(exp+'.json'); save(path,draft)
    contract_sha = sha(path)
    job['contract_sha256']=contract_sha
    validate(job,'distributed_work_unit.v1.schema.json')
    adapter = {'schema_version':'research_adapter.v1','input_contract':'AI2050_RESEARCH_WORK_UNIT_PATH',
               'contract_id':exp,'contract_sha256':contract_sha,'puzzle_ids':[puzzle],'case_family_ids':[info['family']],
               'split_ids':['discovery'],'model_ids':['Qwen3-14B'],'model_snapshot_ids':[SNAPSHOT],'tokenizer_sha256s':[TOKENIZER],
               'precisions':['bf16'],'capture_tiers':[lane_capture],'required_artifacts':artefacts}
    validate(adapter,'research_adapter.v1.schema.json')
    corpus={**{k:job[k] for k in ('tm_id','case_family_id','split_id','model_id','model_snapshot_id','tokenizer_sha256','precision','seed','required_artifacts','capture_tier')},
            'job_kind':'family_test','layers':[39] if gf else list(range(40)),'family_id':info['family'], 'shards':1,
            'lane':lane,'open_case_ids':cases,'source_sha256':src,'native_units':units,'peak_disk_bytes':2560*2**20,
            'evidence_scope':'历史开放发现题技术校准，仅原值与路由准备'}
    if not gf:
        corpus.update(sentinels=sentinels,open_questions_file=f'tests/gpt5/result/{SOURCE_COLOUR}/questions.jsonl')
    template={'tm_id':job['tm_id'],'version':1,'name':info['title'],'dim':'KN','description':info['question'],'model_pin':SNAPSHOT,
              'metric_pin':'fleet-open-native-review-v1','research_adapter':adapter,'corpus':corpus,'runner':RUNNER.read_text(encoding='utf8')}
    save(folder/'template-registration.draft.json',template)
    save(folder/'distributed-work-unit.draft.json',job)
    draft_preflight(folder, draft, job, corpus, card)
    save(folder/'contract-index.draft.json',{'id':exp,'path':f'contracts/{exp}.json','schema_path':'schemas/experiment_contract.schema.json',
               'status':'draft','previous_status':None,'campaign_id':CAMPAIGN,'work_package_id':info['work_package'],'object_ids':[obj],
               'construct_ids':[construct],'contract_sha256':contract_sha,'manifest_path':draft['frozen_artifacts']['manifest_path'],
               'frozen_at':None,'run_ready':False})
    save(folder/'source-manifest.json',{'review_card_id':card['task_id'],'source_receipt_sha256':card['bound_receipt_sha256'],
               'canonical_contract_bytes_sha256':contract_sha,'source_sha256':src,'intended_materials':'discovery',
               'material_publication_review':'pending','status':'draft_unapproved','gpu_executed':False})
    if not gf:
        save(folder/'old-proposal-supplement.draft.json',{'review_card_id':card['task_id'],'expected_contract_id':'FC-f2a764181b07cdbdedae',
                   'work_unit_assets_reviewed_open':False,'work_unit':job})
    else:
        save(folder/'new-gpu-proposal.draft.json',{'title':info['title'],'kind':'gpu_request',
             'contract':{'hypothesis':info['question'],'prediction':'冻结原题的首选 token 重算排名为第一或并列第一，且全词表有限。',
                         'pass_criteria':'原题、原生 BF16 单元与残差索引一致，完整词表可读回。',
                         'fail_criteria':'任一身份不匹配、原值缺件或输出技术门失败。'},
             'spec':{'stage':'open_discovery_archive_readout'}})
    return {'lane':lane,'work_package_id':info['work_package'],'experiment':exp,'n_open':len(cases),'sha':contract_sha}


def registry_drafts(output):
    constructs, objects, hypotheses = [], [], []
    for info in CONFIG.values():
        constructs.append({'id':info['construct'],'name':info['title'],'status':'draft','definition':info['question'],
            'observable':'冻结的原生端点、读出排名或实际剂量校准门', 'non_equivalences':['独立题族推广','机制必要性'],
            'required_controls':['snapshot_identity','frozen_source','native_readout'],'target_closure_level':0})
        objects.append({'id':info['object'],'name':info['title'],'status':'draft','scope':info['question'],
            'construct_ids':[info['construct']],'evidence_refs':[],'source_record_ids':[], 'highest_closure_level':0,
            'next_contract_id':info['experiment'],'forbids':['在新家族上推广','直接改变既有科学证据']})
        for tag, claim, failure in ((info['h_true'],'全部冻结技术门成立','至少一项必要技术门失败'),
                                     (info['h_false'],'至少一项必要技术门失败','全部冻结技术门成立')):
            hypotheses.append({'id':tag,'name':info['title']+' / '+claim,'claim':claim,'scope':info['question'],
                'status':'candidate','status_reason':'待独立原生复算','unique_predictions':[claim],'decisive_test_ids':[],
                'death_criteria':failure,'reopen_criteria':'冻结模型、材料或执行边界发生变化时重新评估。','evidence_refs':[]})
    save(output/'registry-additions.draft.json', {'constructs':constructs, 'objects':objects, 'hypotheses':hypotheses})


def public_summaries(cards, output):
    drafts = {
        'goodfire': PublicCardIn(
            title='Goodfire 神经元社区 · 原生单元追溯', domain='goodfire',
            goal='核查分析图中的原生 MLP 单元是否能回到同一道真实运行的数值。',
            method='在冻结模型与分词器上绑定原题、输入位置、层和单元索引，逐项核对归档与回放。',
            result='经过历史档案复验，原题的输入序列和八个晚层 MLP 单元的原生 BF16 数值已在授权回放中逐项核对。',
            novelty='把归因图中的候选单元关联到可复核的同题原值，支持后续原生输出复算。',
            limits='当前结果覆盖一条历史发现题。工作单的独立运行、私有留出提交和跨家族推广仍待验证。'),
        'colour-memory': PublicCardIn(
            title='无档案颜色 · 记忆路径的原生对照', domain='colour_memory',
            goal='研究没有外部资料时，模型从物体名称得到颜色预测所经过的内部路径。',
            method='在同题校对中保留原生精度，对照早期写入与提问后的读取位置，按干预剂量和恢复条件核对。',
            result='经过历史档案复验，一条原题的输入序列和八个残差对照端点原值已在授权回放中核对。',
            novelty='把观察、等幅对照与原生恢复落实到可重查的同题原值，保留剂量失配的反例。',
            limits='当前结果限于已核对的历史原题与端点。整条晚路的技术校准、联合干预和私有留出仍待验证。'),
    }
    for lane, summary in drafts.items():
        save(output/lane/'public-summary.draft.json', summary.model_dump())
    save(output/'public-review.draft.json', {'state':'pending_public_review','published':False,
        'cards':[{'card_id':cards[lane]['task_id'],'body':f'{lane}/public-summary.draft.json'} for lane in drafts]})


CONFIG = {
    'goodfire':{'experiment':f'EXP-{CAMPAIGN}-WP01-001','work_package':'WP01','puzzle':'P04','construct':'CON-FLEET-ARCHIVE-READOUT',
                'object':f'OBJ-{CAMPAIGN}-B39-DISCOVERY-READOUT','h_true':'H90','h_false':'H91','template':'TM-FLEET-GOODFIRE-B39-V1',
                'family':'fleet-goodfire-b39-open-v1','title':'Goodfire B39 开放发现题的原生读出复算',
                'question':'B39 同一道发现题的原生单元索引、激活与末残差能否用冻结模型核对首词读出？'},
    'colour-memory':{'experiment':f'EXP-{CAMPAIGN}-WP02-001','work_package':'WP02','puzzle':'P01','construct':'CON-FLEET-NATIVE-DOSE-CALIBRATION',
                     'object':f'OBJ-{CAMPAIGN}-B20-LATE-V-OPEN-CALIBRATION','h_true':'H92','h_false':'H93','template':'TM-FLEET-COLOUR-B20-LATE-V-V1',
                     'family':'fleet-colour-b20-late-v-open-v1','title':'无档案颜色 B20 与晚读八题原生技术校准',
                     'question':'复用旧提案八道原题时，B20 早写和请求后物名晚读能否在原生 BF16 状态各自匹配对照及恢复？'},
}


def main():
    readback = max((OUT/'approval-readbacks').glob('*-approval-state.json'), key=lambda p:p.stat().st_mtime)
    history = read(readback)
    proposal = history['old_proposal']
    if (history['external_participation'] or not history['supplement_endpoint_present']
            or proposal['task_id']!='FT-5D3ECEFE' or proposal['contract_id']!='FC-f2a764181b07cdbdedae'
            or proposal['status']!='proposed' or proposal['work_unit_supplement'] is not None
            or history['candidate_templates'] or history['local_manifest_mismatches']):
        raise ValueError('中心审批或待审材料状态已变化，请按当前正式记录处理')
    claimed = {'campaigns':{CAMPAIGN}, 'contracts':{c['experiment'] for c in CONFIG.values()},
               'objects':{c['object'] for c in CONFIG.values()},'constructs':{c['construct'] for c in CONFIG.values()},
               'hypotheses':{c[key] for c in CONFIG.values() for key in ('h_true','h_false')}}
    for table, ids in claimed.items():
        known = {row['id'] for row in read(RO/'registry'/(table+'.json'))}
        if ids & known:
            raise ValueError(f'{table} 编号已占用：{sorted(ids & known)}')
    if list((RO/'contracts').glob(f'EXP-{CAMPAIGN}-*.json')) or list((RO/'manifests').glob(f'EXP-{CAMPAIGN}-*.json')):
        raise ValueError(f'{CAMPAIGN} 已存在规范合同或冻结清单')
    if RESUBMISSION.exists():
        raise FileExistsError('待审版已存在，避免覆盖已交审字节')
    output = checked_dir(RESUBMISSION,32*2**20,operation='Work Unit 合同编号修订送审')
    cards=dict(zip(CONFIG,read(RESULT/'fleet_release_1_0_51_recheck/private-cards.json'),strict=True))
    notes=[approval(lane, info, cards[lane], output) for lane,info in CONFIG.items()]
    public_summaries(cards, output)
    registry_drafts(output)
    save(output/'campaign.draft.json',{'id':CAMPAIGN,'name':'双卡正式工作单的原生复核','status':'planned','start_date':None,'end_date':None,
         'objective':'真实开放发现原题的 Work Unit 派发与可追溯原生复算','scope':'Qwen3-14B BF16，B39 归档读出和 B20/晚路技术校准，分开验收。',
         'max_formal_phases':2,'max_gpu_hours':2.25,'budget_status':'本地候选硬上限，等待研究者审批','hypothesis_ids':['H90','H91','H92','H93'],
         'puzzle_ids':['P01','P04'],'success_condition':'归档、派发和规范原值可读回；技术门另行裁决。',
         'stop_condition':'审批、材料、模型、路径或预算任一失败即停止相关部分。',
         'stages':[{'id':row['work_package_id'],'name':CONFIG[row['lane']]['title'],'status':'planned','gpu_hour_budget':.25 if row['lane']=='goodfire' else 2.,
                    'test_battery_ids':[],'entry_gate':'开放授权、中心查重和可信节点可用','exit_gate':'报告真实结果、失败和证据范围',
                    'deliverables':['Work Unit、队列和结果哈希','原值和归档回执']} for row in notes]})
    material = OUT/'lockbox-revision-v3'/'delivery-manifest.json'
    save(output/'review-summary.json',{'drafts':notes,'lockbox_material_manifest_sha256':sha(material),
        'center_readback_sha256':sha(readback),'old_draft_contracts_superseded':['EXP-C014-WP01-001','EXP-C014-WP02-001'],
        'published':False,'gpu_approved':False,'formal_dispatch':False})
    print(json.dumps({'drafts':notes,'resubmission':output.name},ensure_ascii=False))


if __name__=='__main__':
    main()
