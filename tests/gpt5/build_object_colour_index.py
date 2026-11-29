"""Build and query a read-only crosswalk from genuine references to measured Qwen cases."""
import gzip
import json
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
RESULT=ROOT/'tests/gpt5/result';OUT=RESULT/'flower_species_colour_v1';DB=OUT/'object-colour.sqlite3'

def read(p):return json.loads(p.read_bytes())
def lines(p):
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)

def build(pair_work):
    checked_dir(OUT,450*2**20,operation='物种名称到真实运行的可检索索引')
    pair_work=pair_work.resolve(strict=True)
    temporary=DB.with_suffix('.building')
    if temporary.exists():raise ValueError('Inspect incomplete index before retry')
    con=sqlite3.connect(temporary)
    con.executescript("""
    CREATE TABLE entities(id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL COLLATE NOCASE,
                          family TEXT, reference_status TEXT);
    CREATE TABLE reference_values(entity TEXT NOT NULL, source TEXT NOT NULL, value TEXT NOT NULL,
                                  UNIQUE(entity,source,value));
    CREATE TABLE runs(id TEXT PRIMARY KEY, note TEXT NOT NULL, question_file TEXT, replay TEXT);
    CREATE TABLE questions(run TEXT NOT NULL, case_id TEXT NOT NULL, entity TEXT NOT NULL, prompt TEXT,
                           expected TEXT, answer TEXT, eos INTEGER, missing TEXT, PRIMARY KEY(run,case_id));
    CREATE TABLE group_edits(run TEXT NOT NULL, case_id TEXT NOT NULL, arm TEXT NOT NULL, restored INTEGER,
                             score_json TEXT NOT NULL, PRIMARY KEY(run,case_id,arm));
    CREATE TABLE source_info(name TEXT PRIMARY KEY, credit TEXT NOT NULL, url TEXT NOT NULL);
    """)
    info=[('flowers','Takuro Katori; Michio Oguro. Species-level modal colours from GBIF, TRY, BIEN and eFloras; CC BY 4.0','https://doi.org/10.5281/zenodo.19130722'),
          ('ABO','Amazon.com; Collins et al. Amazon Berkeley Objects; CC BY 4.0; en_US listing colours, derived subset','https://amazon-berkeley-objects.s3.amazonaws.com/index.html'),
          ('Visual Genome','Krishna et al., Visual Genome. Object colours and exact synsets derived from the annotation release.','https://visualgenome.org/'),
          ('CoDa','Paik et al., Color Dataset. Human typical-colour judgements.','https://huggingface.co/datasets/corypaik/coda'),
          ('minerals','Handbook of Mineralogy; RRUFF IMA database. Species IDs and macroscopic colour.','https://www.handbookofmineralogy.org/'),
          ('plant organ questions','NC State Extension Plant Toolbox, species organ references in the archived prompts.','https://plants.ces.ncsu.edu/')]
    con.executemany('INSERT INTO source_info VALUES(?,?,?)',info)
    def entity(key,kind,name,family,status):
        con.execute('INSERT OR IGNORE INTO entities VALUES(?,?,?,?,?)',(key,kind,name,family,status));return key
    def ref(key,source,val):con.execute('INSERT OR IGNORE INTO reference_values VALUES(?,?,?)',(key,source,val))
    for n,g,split,values,status,colour in lines(OUT/'analysis/flower-references.jsonl.gz'):
        key=entity('flower:'+n,'species flower',n,g,status)
        for k,v in values.items():ref(key,k,v)
    for sku,types,cs,image,split,why in lines(RESULT/'abo_type_colour_v1/analysis/catalog-evidence.jsonl.gz'):
        key=entity('sku:'+sku,'product listing',sku,' / '.join(types),why)
        for v in cs:ref(key,'ABO en_US',v)
    for r in lines(RESULT/'real_object_color_atlas_v1/photo-classes.jsonl'):
        key=entity('VG:'+r['id'],'photo sense',r['noun'],r['id'],'photographed instances')
        for col,mass in zip('black blue brown gray green orange pink purple red white yellow'.split(),r['label'],strict=True):
            if mass:ref(key,'Visual Genome class colour distribution',json.dumps([col,mass],separators=(',',':')))
    reg=RESULT/'routine-work';minwork=Path(read(RESULT/'mineral_full_answer_v1/closeout.json')['work'])
    specs=[(reg/'run-8gjenu06','photo survey',None),(reg/'run-oncw5p51','native partial groups','overlap-3d.html'),
        (reg/'run-bt3tadh4','native common dose','overlap-3d.html'),(reg/'run-30n_y8il','species and organs','object-source-3d.html'),
        (minwork,'complete mineral answers','mineral-3d.html'),(pair_work,'same genus, green and white','object-source-3d.html')]
    for work,note,replay in specs:
        assert (work/'case_results.jsonl').is_file() and (not replay or (work/replay).is_file())
        rid=read(work/'server-receipt.json')['run_id'];qp=work/'questions.jsonl'
        con.execute('INSERT INTO runs VALUES(?,?,?,?)',(rid,note,str(qp.relative_to(ROOT)),str((work/replay).relative_to(ROOT)) if replay else None))
        qs={q['case_id']:q for q in lines(qp)}
        for r in lines(work/'case_results.jsonl'):
            q=qs[r['case_id']];n=r['noun'];fam=q.get('family') or q.get('family_id');expected=q.get('expected')
            if note in ('species and organs','same genus, green and white'):
                if q.get('part')!='flower':continue
                key=entity('flower:'+n,'species flower',n,fam,'original plant reference')
                for label in q.get('answers',[expected]):ref(key,'original plant question',label)
            elif note=='photo survey':
                src=q['source'];key=entity(src+':'+fam,'photo sense' if src=='VG' else 'human judgement',n,fam,src)
            elif note=='complete mineral answers' and q['cohort'] in ('familiar','blank'):
                key=entity(('VG:' if q['cohort']=='familiar' else 'control:')+fam,'photo sense' if q['cohort']=='familiar' else 'control',n,fam,'calibration')
            elif q.get('stage')=='mineral' or note=='complete mineral answers':
                key=entity('mineral:'+n,'mineral',n,fam,'hand-specimen reference');ref(key,q.get('source_url') or q.get('source') or 'Handbook of Mineralogy',expected)
            else:key=entity('VG:'+fam,'photo sense',n,fam,'photo sample')
            missing=r.get('missing') if r.get('output') is None else None
            con.execute('INSERT INTO questions VALUES(?,?,?,?,?,?,?,?)',(rid,q['case_id'],key,q.get('prompt') or r.get('input'),expected,r.get('output'),r.get('eos'),missing))
            arms=r.get('arms') if r.get('restored') else (r.get('intervention') or {}).get('arms')
            for k,v in (arms or {}).items():
                con.execute('INSERT INTO group_edits VALUES(?,?,?,?,?)',(rid,q['case_id'],k,r.get('restored',(r.get('intervention') or {}).get('restored')),json.dumps(v,separators=(',',':'))))
    con.executescript('CREATE INDEX name_lookup ON entities(name);CREATE INDEX kind_family ON entities(kind,family);CREATE INDEX by_entity ON questions(entity);')
    assert con.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    assert con.execute("SELECT COUNT(*) FROM entities WHERE kind='product listing'").fetchone()[0]==145615
    assert con.execute("SELECT COUNT(*) FROM entities WHERE kind='species flower' AND reference_status IN ('corroborated','one source','different source colours')").fetchone()[0]==119522
    for t in ('questions','reference_values'):
        assert con.execute(f'SELECT count(*) FROM {t} t LEFT JOIN entities e ON t.entity=e.id WHERE e.id IS NULL').fetchone()[0]==0
    assert con.execute("SELECT count(*) FROM questions q JOIN group_edits m USING(run,case_id) WHERE q.entity='VG:hill.n.01'").fetchone()[0]>0
    con.commit();con.close();temporary.replace(DB)
    print('Verified external references and native pointers:',DB,DB.stat().st_size,flush=True)

def lookup(name):
    match=name.strip().casefold()
    flower=RESULT/'fresh_flower_names_v1'
    fresh=[(RESULT/'fresh_bird_identity_v1','物品原值-3D.html','照片部位参照'),(flower,'物品原值-3D.html','真实植物花色参照')]
    dual=RESULT/'dual_name_identity_colour_v1'
    fresh.extend([(dual,'物品原值-3D.html','双真名与近类异色参照'),(RESULT/'mineral_streak_source_v1','物品原值-3D.html','矿物外观与条痕参照')])
    fresh.append((RESULT/'handbook_streak_registry_v1','物品原值-3D.html','手册矿物表色与粉末参照'))
    fresh.append((RESULT/'vaw_colour_polarity_v1','物品原值-3D.html','照片明确肯定和否定的颜色与 Qwen 原题分数'))
    for dataset,label in [('vaw_state_colour_v1','同物名状态与照片颜色'),('vegetable_process_colour_v1','蔬菜处理与实测色度'),('carrot_tissue_colour_v1','胡萝卜组织与鲜冻状态的实测颜色'),
                          ('henna_reference_match_v1','两份原表的提取液实测色'),('fruit_observation_time_v1','果色原始编码与同试验的物候记录'),
                          ('fresh_suffix_pairs_v1','新属实测花色、后继注意力值与末层八单元'),
                          ('name_choice_crossfit_v1','跨属名对和问法预测实际答词及同错反例'),
                          ('flower_native_endpoint_v1','全词表真正改选的首词与末层全单元写入'),
                          ('flower_choice_depth_v1','答案位置逐层残差与真实颜色选词'),
                          ('flower_update_factors_v1','同题换属名和换问法的逐层颜色更新'),
                          ('sibling_colour_completion_capacity_v1','非植物近类与固定旗角的完整回答容量'),
                          ('sibling_colour_crossframe_margin_v1','同类物名十一色分差的跨问法预测'),
                          ('flickr_artifact_alias_capacity_v1','同一照片实物框的双名称与实录色词'),
                          ('brick_colour_catalogue_pilot_v1','积木设计、元素号与目录配色'),
                          ('unaided_name_colour_memory_v1','无档案提问前物名末 token 与 B20 原值'),
                          ('unaided_colour_shape_request_v1','无档案物名与颜色或形状请求'),
                          ('unaided_request_discovery_pilot_v1','无档案物名回答预算及属性词原值'),
                          ('unaided_colour_answer_audit_v1','无档案原答颜色含义与格式复核'),
                          ('memory_colours_fresh_capacity_v1','人类典型色与已测物名的重合'),
                          ('unaided_colour_position_transfer_v1','无档案提问前后四位置典型色预测'),
                          ('human_feature_colour_material_v1','人类典型色与无档案原题复核'),
                          ('unaided_bilingual_colour_pilot_v1','无档案英汉回答语言与颜色内容'),
                          ('unaided_yellow_factorial_v1','无档案问答语言正交与黄色偏选'),
                          ('unaided_yellow_calibration_v1','无档案黄色误报与逐人评分复核'),
                          ('unaided_native_language_transfer_v1','无档案物名跨作答语言预测与原场'),
                          ('unaided_dual_target_v1','无档案跨运行典型色与实际选色对称复核'),
                          ('unaided_consistency_norms_v1','无档案跨实例人类评分与模型复答'),
                          ('unaided_cultivar_parts_v1','无档案水果品种和部位的实测颜色回答'),
                          ('unaided_native_layout_v1','无档案同输入的填充与批次行校准'),
                          ('unaided_crop_flesh_v1','无档案薯类品种和等长名称对照'),
                          ('unaided_crop_identity_v1','无作物提示的品种名辨识'),
                          ('unaided_pear_alias_v1','无档案梨品种异名与果皮色'),
                          ('unaided_pear_margin_v1','无档案梨品种首步棕色分数'),
                          ('unaided_grape_names_v1','葡萄双真名、作物与鲜果外皮'),
                          ('unaided_grape_seed_v1','葡萄真名与同种子状态鲜食对照'),
                          ('unaided_flame_roles_v1','葡萄品种名与运输批次字段的无档案选色'),
                          ('crystal_identity_salts_v1/discovery','晶体名称与化学式的无档案发现'),
                          ('crystal_identity_salts_v1/transfer','预留碘化物的无档案迁移'),
                          ('crystal_component_cross_v1','完整晶体身份与单成分线索的无档案选色'),
                          ('solid_form_colour_v1','同一物质的单晶与粉末：两类实物的无档案选色'),
                          ('hydration_powder_v1','同一种盐的粉末能否随结晶水数准确换色或保色'),
                          ('hydrate_label_identity_v1','分栏盐名与水数能否双向确定水合物身份'),
                          ('powder_full_name_v1','同一粉末的完整化学名和分栏标识能否改变选色'),
                          ('pool_set_colour_v1','台球编号不变时，产品版本能否改变无提示的选色'),
                          ('jersey_colour_v1','同一排名在环法与环意的领骑衫主色能否由赛事和类别共同确定'),
                          ('jersey_country_v1','同在意大利的两项赛事能否按赛事身份区分实物领骑衫'),
                          ('colour_identity_request_join_v1','真实双名和同类异色能否对齐已有颜色／形状同前缀原题'),
                          ('normed_object_names_v1','人类对同一实物的两种命名能否补齐典型色物对'),
                          ('named_photo_colour_v1','人类双名物品的实拍颜色与近类先验，排除共用照片后的复核'),
                          ('typical_photo_conflict_v1','人类典型色与跨图稳定色相反时，旧无提示原答的鉴别能力'),
                          ('eggshell_source_audit_v1','同科鸟种的蛋壳底色能否从独立实物资料中区分'),
                          ('egg_clutch_identity_v1','同科澳大利亚鸣禽的蛋壳底色能否从一窝预测另一窝'),
                          ('colour_word_communities_v1','无档案物名回答的 B39 单元是否在扣除入选频率后共同推动色词'),
                          ('colour_activation_readout_v1','同一色词的末层归因由物名激活还是读出敏感度决定'),
                          ('flower_before_write_v1','末层写入前的竞争词能否预报花名回答与逐单元归因'),
                          ('epithet_early_pair_v1','同属换种时，种名末位的早期状态能否预报答前 MLP 的变化'),
                          ('epithet_wording_repeat_v1','同一物种对的末层激活差能否在新问法中重现'),
                          ('colour_word_residual_v1','扣除同一答词的典型活动后，物种对的末层变化还能重现多少'),
                          ('colour_unit_gain_v1','跨问法重复的物种差异集中在哪些末层单元'),
                          ('colour_write_gain_v1','同一物种对的跨问法预测优势经过末层写入后还剩多少'),
                          ('colour_net_token_v1','借用同一物种对的实测末层写入能否预测下一词分布'),
                          ('species_write_transfer_v1','撤去同题近邻后能否从同一物种的旧问法预报选词'),
                          ('flower_missing_corner_v1','不给目标物种的旧写入，另三种能否补齐第四种的选词'),
                          ('flower_prewrite_donor_v1','按答前词表竞争状态选择另一物种能否胜过按属名选择'),
                          ('club_home_shirt_identity_v1','五个联赛的具名主场球衣能组成多少可核实的同类异色对'),
                          ('club_shirt_independent_v1','独立实物和邻季官方记录能新增多少对可辨认的俱乐部主场上衣'),
                          ('club_shirt_catalogue_v1','统一具名球衣馆藏能为98家俱乐部补多少同联赛异色对'),
                          ('bean_seedcoat_material_v1','具名普通菜豆的干籽种皮能否区分品种身份与大类常见色'),
                          ('apple_flesh_overlap_v1','美英两个收藏的苹果果肉实测能否提供同用途异色品种对'),
                          ('apple_cut_time_v1','独立果园鲜切零时点的苹果果肉实测能补齐哪些同品种颜色证据'),
                          ('b39_colour_continuation_v1','只在首步改变 B39 后，物名续文会改报颜色还是只推迟报色'),
                          ('b29_colour_cache_v1','首词相同时 B29/H14 从物名的读取能否经键值缓存改变第二词预测'),
                          ('b29_within_layout_v1','同一延长前缀中，提示末位的十层键值能否复现物名阻断对第二词的作用'),
                          ('neutral_colon_second_v1','同一自然冒号之后，物名能否预报模型第二步的颜色'),
                          ('colon_reread_v1','冒号位置直接回读物名是否推动同物预测的颜色'),
                          ('colon_source_dose_v1','自然冒号处等幅改变物名和相邻句式来源的写入'),
                          ('colon_attainability_v1','四道冒号试跑在原生残差上能否同时达到给定幅度和方向'),
                          ('colon_continuation_v1','冒号处限制物名读取后模型何时才报出颜色'),
                          ('colon_cache_cross_v1','同一可见词下冒号缓存怎样改变第三步选词'),
                          ('colon_reference_conflict_v1','物名回读会加强与人类典型色相反的原答吗'),
                          ('two_frame_typical_v1','先按人类典型色选物名，两种英文自由回答是否持续报同一个不同色'),
                          ('fine_colour_transfer_v1','同一典型色的物品，细色词的相对分数能否跨问法预测'),
                          ('fine_colour_request_v1','同一物名的细色词排序在颜色和形状请求间保留多少'),
                          ('fine_colour_spelling_v1','同一物名的细色词偏好能否从小写迁移到首字母大写'),
                          ('fine_colour_complete_forms_v1','完整十四词的物名偏好是否跨大小写延续'),
                          ('early_fine_colour_v1','提问前的物名状态能否超过词形和静态嵌入预报十四个细色词'),
                          ('request_fine_delta_v1','同物改问属性后，B20 的配对变化能否预报十四个细色词的变化'),
                          ('request_lexicon_specificity_v1','同一物名的请求变化对细色词是否强于匹配的非色词'),
                          ('neutral_word_request_background_v1','只把请求的 color 换成 word，原来的词汇概率匹配缺口还在吗'),
                          ('neutral_matched_lexicon_transfer_v1','按关联词请求匹配后，细色词的同物优势是否超过非色词'),
                          ('full_vocab_request_shift_v1','同一个请求偏移能否从任意关联词预测物品的问色首词及完整词表'),
                          ('full_request_prior_mixture_v1','训练家族选定的一个概率混合比例能否同时胜过物名预测与共同问色分布'),
                          ('frozen_request_new_family_v1','冻结问色预测器在既有典型色调查中的独立新物对容量'),
                          ('published_name_colour_capacity_v1','公开逐物英文字词典型色能为冻结预测器增加多少物对'),
                          ('german_english_colour_reference_v1','德语限项选色与英语自由答色能否在同一物义上共用参照'),
                          ('choice_palette_triangulation_v1','把英语选色限定到德语首批同选五色能解释多少分歧'),
                          ('human_free_association_colour_v1','人类第一联想能否额外预测模型的无档案物名答色'),
                          ('eat_association_reference_v1','爱丁堡第一联想在固定模型答色预测中的独立复核'),
                          ('object_colour_route_readiness_v1','无档案物名末位的 B20 写入能否用同题异请求和等幅供体对照'),
                          ('object_colour_native_route_pilot_v1','无档案物名的早期 B20 写入和提问后直接读取原生试跑'),
                          ('object_colour_route_dose_attainability_v1','无档案晚读两个中间位置的原 BF16 等幅方向能否达到剂量'),
                          ('object_colour_route_reflection_v1','晚读原位的 BF16 位移能否逐坐标反号并保持等幅')]:
        receipt=RESULT/dataset/'closeout.json'
        if receipt.is_file():
            fresh.append((ROOT/read(receipt)['work'],'物品原值-3D.html',label))
    for folder,label in [(flower,'Qwen 自由作答与原场'),(dual,'双真名 Qwen 作答与原场')]:
        if (folder/'model/closeout.json').is_file():
            fresh.append((ROOT/read(folder/'model/closeout.json')['work'],'物种选词-3D.html',label))
    pigment=RESULT/'pigment_ph_naming_v1/closeout.json'
    if pigment.is_file():
        fresh.append((ROOT/read(pigment)['work'],'提取液条件选词-3D.html','实录 pH 与植物提取液的 Qwen 选词'))
    if (pigment.parent/'write/closeout.json').is_file():
        fresh.append((pigment.parent/'write','物品原值-3D.html','提取液在 B39 前后的色词分差与全部单元写入'))
    if (pigment.parent/'specificity/closeout.json').is_file():
        fresh.append((pigment.parent/'specificity','物品原值-3D.html','提取液的同数字错配物名与等长对照'))
    suffix = RESULT/'colour_name_suffix_value_v1'
    if (suffix/'closeout.json').is_file():
        fresh.append((suffix,'物品原值-3D.html','属名替换与相同后继词元的原值'))
    for directory,page,kind in fresh:
        if not (directory/'lookup.json').is_file() or not (directory/page).is_file():continue
        for r in read(directory/'lookup.json'):
            keys=[r['id'],r['name'],r.get('taxon',''),*r.get('aliases',[])]
            if match and any(match==key.casefold() for key in keys):
                hit=dict(name=r['name'],case=r['id'],kind=kind,replay=str(directory/page)+'#'+quote(r['id'],safe=''))
                if 'measured' in r:hit['model_measured']=r['measured']
                print(json.dumps(hit,ensure_ascii=False))
    ordered=RESULT/'ordered_object_cues_v1'
    photo=RESULT/'photo_colour_native_coverage_v1'
    if (photo/'closeout.json').is_file():
        for r in lines(photo/'case_results.jsonl'):
            if name.casefold() in (r['name'].casefold(),r['sense'].casefold(),r['case_id'].casefold()):
                print(json.dumps(dict(name=r['name'],case=r['case_id'],wordnet=r['category'],margin=r['margin'],
                    forecast=r['forecasts']['B39'],replay=str(photo/'绿灰物名跨类原值-3D.html')+'#'+r['case_id']),ensure_ascii=False))
    random=RESULT/'photo_colour_random_readout_v1'
    if (random/'closeout.json').is_file():
        for r in lines(random/'case_results.jsonl'):
            if name.casefold() in (r['name'].casefold(),r['sense'].casefold(),r['case_id'].casefold()):
                print(json.dumps(dict(name=r['name'],case=r['case_id'],effect=r['effect'],eligible=r['dose_matched'],
                    forecast=r['target_forecasts'].get('effect'),replay=str(random/'原生选词与等幅干预-3D.html')+'#'+r['case_id']),ensure_ascii=False))
    if (ordered/'closeout.json').is_file():
        with (ordered/'case_results.jsonl').open(encoding='utf8') as handle:
            for line in handle:
                r=json.loads(line)
                if name.casefold() not in [str(r.get(k,'')).casefold() for k in ('code','name','taxon','case_id')]:continue
                replay=ordered/'同色异序配对-3D.html'
                if 'code' in r:
                    print(json.dumps(dict(name=r['name'],order=r['seq'],donors=r['donors'],missing=r['missing'],replay=str(replay)+'#'+r['code']),ensure_ascii=False))
                else:
                    print(json.dumps(dict(name=r['name'],taxon=r['taxon'],parts={k:v['seq'] for k,v in r['pairs'].items() if not v['missing']},replay=str(replay)+'#bird='+str(r['id'])),ensure_ascii=False))
    for receipt in (ordered/'model/closeout.json',RESULT/'entry_context_v1/model/closeout.json'):
        if not receipt.is_file():continue
        cue_work=ROOT/read(receipt)['work']
        for r in read(cue_work/'band-lookup.json'):
            if r['ids'] and name.casefold() in (r['code'],r['name'].casefold()):
                print(json.dumps(dict(name=r['name'],order=r['order'],questions=r['ids'],replay=str(cue_work/'物品条带-3D.html')+'#'+r['code']),ensure_ascii=False))
    if (RESULT/'flag_band_order_v1/band-lookup.json').is_file():
        from flag_band_review import lookup as lookup_bands
        lookup_bands(name)
    if (RESULT/'flag_corner_identity_v1/diagonal-parts/diagonal-index.json').is_file():
        from flag_diagonal_review import lookup as lookup_diagonal
        lookup_diagonal(name)
    if (RESULT/'chip_spectrum_naming_v1/d50-complement/replay-index.json').is_file():
        from chip_d50_review import lookup as lookup_d50_chip
        lookup_d50_chip(name)
    if (RESULT/'chip_spectrum_naming_v1/replay-index.json').is_file():
        from chip_naming_view import lookup as lookup_chip
        lookup_chip(name)
    if (RESULT/'bird_multisource_v1/replay-index.json').is_file():
        from bird_multisource_view import lookup as lookup_bird_sources
        lookup_bird_sources(name)
    if (RESULT/'bird_spectra_v1/gomez/voucher-lookup.sqlite3').is_file():
        from bird_spectrum_review import lookup as lookup_spectrum
        lookup_spectrum(name)
    if (RESULT/'bird_part_material_v1/lookup.sqlite3').is_file():
        from bird_part_replay import lookup as lookup_bird
        lookup_bird(name)
    if (RESULT/'flower_genus_frame_cross_v1/cross-lookup.sqlite3').is_file():
        from flower_cross_review import lookup as lookup_cross
        lookup_cross(name)
    if (RESULT/'flower_name_rectangles_v1/reserve-transfer/reserve-lookup.sqlite3').is_file():
        from flower_name_native_review import lookup as lookup_reserve
        lookup_reserve(name)
    if (RESULT/'flower_name_rectangles_v1/rectangle-lookup.sqlite3').is_file():
        from flower_rectangle_review import lookup as lookup_rectangle
        lookup_rectangle(name)
    if (RESULT/'flower_name_coverage_v1/population-lookup.sqlite3').is_file():
        from flower_population_review import lookup as lookup_population
        lookup_population(name)
    if (RESULT/'flag_corner_identity_v1/flags.sqlite3').is_file():
        from flag_corner_review import lookup as lookup_flag
        lookup_flag(name)
    if (RESULT/'within_class_color_v1/sibling-colour.sqlite3').is_file():
        from within_class_colour_review import lookup as lookup_siblings
        lookup_siblings(name)
    if (RESULT/'fruit_query_components_v1/query-components.sqlite3').is_file():
        from fruit_competition_review import lookup as lookup_components
        lookup_components(name)
    if (RESULT/'fruit_history_retrieval_v1/history-lookup.sqlite3').is_file():
        from fruit_history_review import lookup as lookup_history
        lookup_history(name)
    if (RESULT/'produce_state_colour_v1/produce-state.sqlite3').is_file():
        from produce_state_index import lookup as lookup_produce
        lookup_produce(name)
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.row_factory=sqlite3.Row
        extension=OUT/'congeneric-alias-card/congeneric-colour-extension.sqlite3'
        name_key=name
        if extension.is_file():
            con.execute('ATTACH DATABASE ? AS paired',(extension.as_uri()+'?mode=ro',))
            alias=con.execute('SELECT entity FROM paired.aliases WHERE common=? OR usda=? COLLATE NOCASE',(name,name)).fetchone()
            if alias:name_key=alias['entity']
        for e in con.execute('SELECT * FROM entities WHERE name=? OR id=? LIMIT 30',(name,name_key)):
            key=e['id']
            values=[dict(v) for v in con.execute('SELECT source,value FROM reference_values WHERE entity=?',(key,))]
            qs=[dict(v) for v in con.execute('SELECT q.run,q.case_id,q.expected,q.answer,q.eos,q.missing,r.replay, (SELECT COUNT(*) FROM group_edits x WHERE x.run=q.run AND x.case_id=q.case_id) AS recorded_arms FROM questions q JOIN runs r ON q.run=r.id WHERE q.entity=?',(key,))]
            extra={}
            if extension.is_file():
                species=con.execute('SELECT scientific,common,usda FROM paired.aliases WHERE entity=?',(key,)).fetchone()
                if species:
                    extra['names']=dict(species)
                    for row in con.execute('SELECT * FROM paired.questions WHERE entity=? ORDER BY stage,task,route,layout,card',(key,)):
                        detail=dict(row)
                        intervention=json.loads(detail.pop('intervention') or '{}')
                        detail['recorded_arms']=len(intervention.get('arms',{}))
                        qs.append(detail)
            print(json.dumps(dict(entity=dict(e),references=values,questions=qs,**extra),ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='build':build(Path(sys.argv[2]))
    elif sys.argv[1]=='lookup':lookup(sys.argv[2])
    else:raise SystemExit('build <pair work directory> or lookup <species, noun or SKU>')
