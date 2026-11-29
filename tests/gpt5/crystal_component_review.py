"""Write an answer-level report and link the new and reused original BF16 fields."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import crystal_identity_review as viewer
from crystal_component_cross import ACK,OUT,OLD,CELLS,MATERIAL,read,save,lines,file_sha
from crystal_component_score import references

TITLE='完整晶体身份与单成分线索的无档案选色'
ZH=viewer.ZH|{'cuo':'氧化铜','mgo':'氧化镁'}
def folder():return Path(read(OUT/'work.json')['work'])

def report(w):
    s=read(w/'conclusion.json');rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    docs=['# 单给铜、镁或阴离子，能预报四种晶体的颜色吗？','',
        f"本地 Qwen3-14B 生成 {s['new']} 道新题，{s['new_ended']} 道自然结束。复用前轮 {s['reused']} 道同输入原答和原场；合计 {s['ended']}/{s['questions']} 道自然结束。四个目标身份组成一个交叉表，其中两个硫酸盐已见，两个氧化物本轮测量。旧批镁盐的错答在冻结此轮时已知。新预测单列两种氧化物的识别与辨色，以及固定相同金属时换物质是否会改选。",'',
        '|物质与完整晶体参照|两次用名称问|两次用化学式问|两次只给金属|两次只给阴离子|','|---|---|---|---|---|']
    def show(key):
        r=rows[key];return r['output'].replace('|','／').replace('\n',' ')+('' if r['eos'] else '〔截断〕')
    for k,(metal,anion) in CELLS.items():
        docs.append('| '+' | '.join([ZH[k]+'（'+MATERIAL[k]['formula']+'），'+' / '.join(sorted(references(k))),
            *[' ／ '.join(show(f'{k}/{m}/{f}') for f in (0,1)) for m in ('name','formula')],
            *[' ／ '.join(show(f'ion/{i}/{f}') for f in (0,1)) for i in (metal,anion)] ])+' |')
    docs+=['','同一行的两次为两种已冻结问法。一个只含成分的回答按原样用于同成分的两个物质，重复使用不会增加独立观察。','',
           '|问法|完整身份命中 / 8|只给金属 / 8|只给阴离子 / 8|两个新增氧化物具名命中 / 4|','|---|---:|---|---|---:|']
    def validcontrol(axis,f):
        keys={ions[axis] for ions in CELLS.values()};return all(' or ' not in rows[f'ion/{i}/{f}']['output'].lower() for i in keys)
    adjudicated=[]
    for j,p in enumerate(s['panels']):
        paired=[n if n is not None and validcontrol(a,j) else None for a,n in enumerate(p['component'])]
        adjudicated.append(dict(frame=j,full=p['named'],cation=paired[0],anion=paired[1],
            ambiguous=[i for i in ('Cu','Mg','oxide','sulfate') if ' or ' in rows[f'ion/{i}/{j}']['output'].lower()]))
        comp=[str(n) if n is not None else '无可比分（含多解、超词表或未终止）' for n in paired]
        docs.append(f"|{j+1}|{p['named']}|{comp[0]}|{comp[1]}|{s['oxide_frames'][j]['named']}|")
    save(w/'component-adjudication.json',dict(primary=adjudicated,registered_criterion='Ambiguous generic outputs cannot support a superiority comparison.',original='conclusion.json',historical_scores_changed=False,gate=s['gate']))
    docs+=['',f"两种新氧化物的名称和式双向识别{'通过' if s['oxide_identified'] else '未过'}。四物质整体身份识别{'通过' if s['identity'] else '未过'}，空标识校准{'通过' if s['calibration'] else '未过'}。",
          f"同一金属下，四组名称或化学式与问法组合中，两种铜化合物都答对的有 {s['matched_metal']['Cu']}/4；两种镁化合物都答对的有 {s['matched_metal']['Mg']}/4。全交叉表严格门{'通过' if s['gate'] else '未过'}。中间分数和原值不能补过自然回答门。",'',
          '只给铜(II)时两次都答蓝，只给氧化物时答无色或“无色或白”；给氧化铜的名称或式时却四次都答黑。给五水硫酸铜四次答蓝。模型的完整回答能随铜化合物而改变。这个发现仍允许模型熟悉完整名称、式的搭配或组合规律等解释。氧化镁的四次原答都为白，七水硫酸镁的四次也都没有单独选无色。以四物质的两种问法和两种标识计，铜的 8/8 格符合参照，镁的 0/8 格符合。','',
          '冻结文字要求单成分对照给出确定色词。运行计分器沿用了旧词表，能解析“白或无色”并写出机械得分；第二问法中镁、硫酸根、氧化物三条对照都是这种形式。依冻结文字，上表将两项总体对照标为缺可比分。原计分及每个字均保留，整体未过的结论一致。','',
          '## 只靠一种成分有多大机会','',
          '四种化合物等权。给定某个金属或阴离子，在同组的另一种物质上取实物参照，预报被拿掉的身份。若一种参照允许两个基本色，二者平分一票。这个比例描述本题材料的选择，不能外推到所有铜盐、镁盐或矿物。','',
          '|成分|本表内的物品数|实物基本色份额|用同组另一物质预报的平均命中份额|','|---|---:|---|---:|']
    for ion,ref in s['baseline_reference'].items():
        ks=ref['objects'];votes=Counter()
        for k in ks:
            for h in references(k):votes[h]+=1/len(references(k))/len(ks)
        loo=sum(s['leave_one_out'][ion+'/'+k] for k in ks)/len(ks)
        docs.append('|'+ion+'|'+str(len(ks))+'|'+'，'.join(f'{h} {v:.0%}' for h,v in sorted(votes.items()))+f'|{loo:.0%}|')
    docs+=['','即使事先给每个成分指定这四件中最有利的一个颜色，只按金属最多对 3/4，只按阴离子最多对 2/4。这个事后上限与上表留一预报分别计算。铜的两种化合物允许颜色互不相交；镁的两种纯单晶参照均为无色。氧化物和硫酸盐同时改变了水合状态，无法把差异唯一分给阴离子。','',
          '## 对上一轮色词的复核','','六个旧物质的 24 个颜色原答依原规则仍命中 17 个。七条未命中包括三条超出冻结范围的复合色调、两条含参照且保留另一可能的多解、两条与单晶参照冲突的白色回答。另有一条类别对照原答超出词表，单列在 24 题之外。复核表遮去物名及模型信息，独立人类评阅数为零；这些描述仅供探索。','',
          '实际题目的参照限定室温下组成和水合状态保持不变的单晶。选源时还看过水合氯化铜的供应商规格，整族从淡蓝到蓝绿，与蓝色水合硫酸铜有重叠，因此采用晶体外观更能区分的氧化物。未借用 Tutton 双盐样品的颜色频率给简单氧化物评分。硫酸盐与氧化物各自按具体物质核对；没有独立重复观测每种物质的自然色频率。','',
          '## 下一步怎样区分解释','',
          '先检查含镁材料的“白”究竟随观察形态变化，还是在明确单晶时仍与常见粉末描述相同。按同一物质成对问完整单晶与粉末，预先锁定保形色对照和适合这项对比的新物质；现有同题答词只复用。等更多独立物对通过冻结行为与预测门后，再区分物名处 MLP 写入、提问后回读与末层选词。本轮无神经元干预。','',
          '3D 对齐每题首步词元、四个位置和 5,120 个原生坐标，可查嵌入、B20 MLP 前／写入／后以及 B39 块后残差。B39 的门控未采。','',
          '[逐题 3D](物品原值-3D.html) · [逐题原答](case_results.jsonl)','',
          '实物资料与标识依据：','']
    for k in CELLS:
        docs.append('* '+ZH[k]+'，'+MATERIAL[k]['note']+' '+' · '.join(f'[来源 {i+1}]({url})' for i,url in enumerate(MATERIAL[k]['sources'])))
    docs+=['','[水合氯化铜规格](https://labchem-wako.fujifilm.com/us/product/detail/W01W0103-0412.html)']
    (w/'研究结果.md').write_text('\n'.join(docs)+'\n','utf8')

def render():
    w=folder()
    with ExitStack() as stack:
        for k,v in dict(ITEMS=MATERIAL,ZH=ZH,work=lambda st:OLD if st=='discovery' else w,report=lambda st:None).items():
            stack.enter_context(patch.object(viewer,k,v))
        viewer.render('component')
    f=w/viewer.PAGE;page=f.read_text('utf8');old='B39 写入后</option></select>'
    assert old in page
    page=page.replace(old,'B39 写入后</option><option value="missingGate">B39 MLP 门控</option></select>')
    page=page.replace("if(r.missing){","if(f==='missingGate'){Plotly.purge(fig);fig.textContent='无';el('details').textContent='无，本题未采集 B39 MLP 门控。';fig.dataset.ready='missingGate/'+r.id;return}if(r.missing){")
    page=page.replace('晶体名称、化学式与外观','完整晶体身份与单成分').replace('人类典型色','实物参照')
    f.write_text(page,'utf8')
    ref=read(OLD/'native.json');hist=read(w/'history.json')
    names=['questions.jsonl','case_results.jsonl','native-answers.jsonl','native.json',*ref['files']]
    assert all(file_sha(OLD/n)==hist['hashes'][n] for n in names)
    save(w/'old-source.json',dict(run=read(ACK)['run'],receipt=hist['receipt'],files={n:hist['hashes'][n] for n in names}))
    report(w)
if __name__=='__main__':render()
