"""One item and its version/number controls in the existing native replay."""
from hydration_review import PAGE, render as render_native
from pool_set_colour import TITLE,EDITIONS,POSITIONS,SOURCES,read,lines

def aliases(q):
    label=EDITIONS[q['edition']]
    number=q['number']
    name='台球 '+str(number)+' 号' if number else '未给球号'
    return [label+' / '+name,label,name]+([f'pool ball {number}'] if number else [])

def render(w):
    def label(q):
        return f"球号 {q['count']} · 问法 {q['frame']+1}",POSITIONS
    render_native(w,title=TITLE,question_count=116,label=label,reference='指定部位的厂家标称色',
                  extra_aliases=aliases,context=lambda q:EDITIONS[q['edition']])

def report(w,interpretation):
    s=read(w/'conclusion.json'); rows=lines(w/'case_results.jsonl')
    def cell(text):return text.replace('|','\\|').replace('\n','↵')
    doc=['# '+TITLE,'',
        '用本地 Qwen3-14B BF16，对同一商品系列的常规版与电视版做完整自由生成。题目只给产品标识与球号，问实色主体或条纹色，排除号码标识。官方参照、图片和候选色均未给模型。另做只给球号、保留品牌但省略版本、只给版本的对照。登记前冻结两个英文句式、七组配色、色调口径、单因素上限与协议。第二问法用于检验事先冻结的预测。两问法共用一个商品系统，实色球与对应条纹球共用同一配色规则。','',
        f"116 个独立输入，完整生成自然结束 {s['ended']}/116。正式中心按方法及中英文主题检索，开放目录与预算内题面元数据未命中本产品；预检列出相关颜色测试，已核对上一轮回执。样本不能按 116 个独立产品计。",'',
        '|问法|具名版本命中|两种球号均正确换色的配色组|两种球号均正确保色的配色组|只给球号（命中／无法评分）|品牌和球号（同口径）|只给版本（同口径）|行为门|','|---|---:|---:|---:|---|---|---|---|']
    for r in s['frames']:
        def control(k):
            v=r['controls'][k];return f"{v['hits']}／{v['missing']}"
        doc.append('| '+' | '.join([str(r['frame']),str(r['full'])+'/28',str(r['change_groups'])+'/2',str(r['retain_groups'])+'/5',control('generic'),control('brand'),control('edition'),'通过' if r['passed'] else '未过'])+' |')
    doc+=['','每个问法 28 个具名端点；每组的两个印号等权。只按球号每问法最多答对 24 个端点，只按版本最多答对 4 个。只给版本得到的同一原答对各印号重复评分，无法确定的输出保留原文。严格命中按完整色名及冻结词表，单独列出相近色或泛称棕色，多解及其他未映射原答可查看。','','|问法|球号|应答常规／电视|实际常规／电视|两端均符合预测|','|---|---:|---|---|---|']
    for r in s['pairs']:
        doc.append(f"| {r['frame']} | {r['number']} | "+' ／ '.join(r['expected'])+' | '+' ／ '.join(map(cell,r['raw']))+' | '+('是' if r['hit'] else '否')+' |')
    doc+=['','## 意义、反例与接续','',interpretation,'','四处 BF16 原场逐题保存输入嵌入、B20 MLP 写入前／写入量／写入后、B39 块后残差。逐题核对分词、自然答案、全词表首选、B20 加法、回放点选值。各产品名称 token 长度和读出位置见逐题输入；本轮采集未包含各头、末层门控和后续生成步的全场。两版本属于同一产品系统，既有 24 对独立物对机制门继续生效。目录说明支持核对标称色，未见每个球的实物测色。','','[逐题 3D 与原值](物品原值-3D.html) · [完整原答和错误类型](case_results.jsonl)','','厂家与协会出处。[WPA 第 16 节]('+SOURCES['wpa']+') · [厂家换色说明]('+SOURCES['editions']+') · [厂家版本沿革]('+SOURCES['history']+') · [产品目录]('+SOURCES['catalogue']+')']
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
