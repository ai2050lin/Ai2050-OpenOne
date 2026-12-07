import sys,json,hashlib,shutil
from pathlib import Path
ROOT=Path('.').resolve(); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'tests/gpt5'))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
D=ROOT/'tests/gpt5/result/color_source_audit_v1'; TOKEN=Path(r'D:\AI2050\ai2050-center-auth\admin_token')
checked_dir(D,40*1024**2,operation='VisA 颜色属性家族材料审计归档')
raw=json.loads((D/'visa-material-audit.json').read_text(encoding='utf-8'))
search=json.loads((D/'centre-dedup.json').read_text(encoding='utf-8'))
method='visa-concept-color-attribute-new-family.v1'
assert search.get('state')=='query_succeeded' and search[method]['total']==0
client=Client(token_file=TOKEN)
base=json.loads((ROOT/'tests/gpt5/result/within_class_color_v1/protocol.json').read_text(encoding='utf-8'))
plan=dict(base)
plan.update(title='VisA 颜色属性物义与无档案新家族容量审计',objective='审计作者发布的 VisA 物体视觉属性 XML，测量与既有 Qwen 开放题族不重叠的颜色关联候选及颜色/形状控制材料容量；材料盘点不过行为门，不运行模型。',principle='从 UK 与 US 两版概念 XML 中提取 colour_patterns/color_patterns 的基础色属性；以精确规范化概念名连接两版，只保留两版共同的颜色属性；WordNet 3.0 中概念名必须唯一解析为一个物义，且不得与此前 1,106 个开放 Qwen VG 物义重叠。no_evidence 字段保留，不把它与负标注混为一谈。',hypothesis='VisA 可提供至少 64 个开放 Qwen 题族未见、并有跨版本共同颜色属性的具体概念，同时提供足够同父类异色控制。',alternatives='新家族数量或同父类异色配对不足；色属性是概念级存在标签而非频率/典型色；命名、WordNet 映射和历史模型暴露不完整会缩小合格范围。',criteria='本轮仅材料审计；进入后续模型测试仍须满足项目冻结的至少 64 个独立家族、24 个同类异色形状控制对、原两句式行为门、预测门及原预算。VisA 属性不能代替典型色投票。',family_ids=[x['name'] for x in raw['eligible_family_candidates']],domains=['KN'])
plan['dataset']=dict(id='visa-color-attribute-material-audit',revision='author-page visa_dataset.zip; sha256='+raw['zip_sha256'],case_count=max(1,raw['version_concept_name_count']),content_sha256=file_sha(D/'visa-material-audit.json'),split_manifest_sha256=digest(dict(locale='UK/US shared normalized name',sense='unique WordNet 3.0 synset',old_families_excluded=raw['old_open_vg_senses'])),exposure='公开作者页 ZIP。因未在包内发现许可文件，未向中心上传原始第三方 ZIP；只上传材料审计摘要、脚本、协议与来源说明。',questions_file_sha256=file_sha(ROOT/'tests/gpt5/result/real_object_color_atlas_v1/questions.jsonl'))
plan['entrypoint_sha256']=file_sha(ROOT/'tests/gpt5/visa_color_material_audit.py')
plan['acquisition']=dict(plan['acquisition'])
plan['acquisition'].update(model_id='Qwen3-14B-BF16 historical source identity only; no forward',precision='BF16 reference only; not used',inputs_sha256=file_sha(ROOT/'tests/gpt5/result/real_object_color_atlas_v1/questions.jsonl'),code_sha256=file_sha(ROOT/'tests/gpt5/visa_color_material_audit.py'),environment_sha256=digest(dict(operation='CPU XML material inventory',package_sha256=raw['zip_sha256'])),seed=0,generation=dict(used=False,reason='No model inference or activation capture in this material audit.'))
plan['acquisition']['capture']=dict(layers=['none'],readouts=['none'],boundary='No model forward; parse publicly released concept attributes only.',targets=[])
plan['analysis']=dict(method_version=method,selection=dict(zip_sha256=raw['zip_sha256'],source_url='https://drive.google.com/file/d/1xtExj3dHWpLQnUfazzkmsd70hIh5N6Qw/view',unique_new_shared_color_families=raw['combined_new_with_shared_basic_color'],new_families_with_one_to_three_colors=raw['families_with_one_to_three_shared_colors'],new_families_with_shared_shape=raw['combined_new_with_shared_color_and_shape_attribute'],same_parent_new_new_label_set_pairs=10,same_parent_new_new_disjoint_color_pairs=2,model_forward=False,behavior_or_prediction_gate=False),code_sha256=file_sha(ROOT/'tests/gpt5/visa_color_material_audit.py'),scoring_sha256=digest(raw['pairing_rule']),required_artifact_roles=['script','protocol','results','evidence'])
validate_plan(plan); save(D/'visa-protocol.json',plan); pf=client.preflight(plan);save(D/'visa-preflight.json',pf)
assert not any('same_analysis_key' in x.get('reasons',[]) for x in pf.get('matches',[]))
run='visa-material-'+digest(plan)[:16]
reg=client.start(pf,run,'analysis_only','CPU 盘点作者公开 VisA 包并估计新家族与控制容量；不运行模型，不打开锁箱。','routine-run-8gjenu06-1795707297832178900');save(D/'visa-registration.json',reg)
shutil.copyfile(ROOT/'tests/gpt5/visa_color_material_audit.py',D/'visa-script.py')
manifest={'schema':'research_test_files.v1','files':[{'path':'visa-script.py','role':'script','retention':'core'},{'path':'visa-protocol.json','role':'protocol','retention':'core'},{'path':'visa-material-audit.json','role':'results','retention':'core'},{'path':'centre-dedup.json','role':'evidence','retention':'important'},{'path':'source-audit.json','role':'evidence','retention':'important'}]}
save(D/'visa-manifest.json',manifest)
receipt=client.submit(run,D/'visa-manifest.json','completed',f"VisA 物义审计完成：{raw['combined_new_with_shared_basic_color']} 个未见家族候选，但同父类异色控制容量不足；无模型前向。")
print(json.dumps(dict(run=run,register=reg.get('state'),archive=receipt.get('archive_state'),readback=receipt.get('readback_verified'),missing=receipt.get('missing_core_roles'),receipt=receipt.get('receipt_sha256')),ensure_ascii=False))
