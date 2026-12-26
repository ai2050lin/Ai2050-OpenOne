from p4660_metrics import *
def load_columns(mask):
    result=[]
    for tag in tags:
        for j,row in enumerate(read(B/(tag+'_metrics.json'))):
            record=row[mask]
            if mask=='main':
                record.update(read(B/(tag+'_sensitivity.json'))[j])
                controls=read(B/(tag+'_controls.json'))[j]
                record.update(controls['main'])
                record.update({'noOverlap_'+k:v for k,v in controls['disjoint'].items()})
            result.append(record)
    return result

def tables():
    check_write(B,64<<20)
    scope=read(B/'qwen_scope.json')
    assert scope==read(B/'glm_scope.json')
    lines=['# P4660 · 全量区间表',
    '英、中指受体物名，问句均为英文。main 为英中均具三种等长参照的共同合格对象。new 为新增名称，repeat 为旧名称新问法，distinct 为目标与原配对在双模型两语言均无共用词片。少于 8 类仅作描述。按目标细类等权，5,000 次配对重抽，逐项 95% 区间。共享参照会引入类间依赖。',
    'pair、same、other 依次为原配对、另一同色、异色。y 为天然分数，x 为天然减擦除，j 为中心差分。K、V、int 为三部分相对联合变化的能量比，三者有重叠。share 按对称方式平分交互后向联合变化投影，可为负。power 为绝对均方变化。colorRatio 为异色相对另一同色的比值。',
    'shift 为六个固定方向上异色联合干预前后导数差，base 为原始导数。shared 和 input 分别使用旧训练输出和输入方向，random 取 256 组等秩随机输出方向均值，oracle 为每例事后拟合。coherence 对每条响应单位化，scrambled 逐方向打乱对象归属。irreducibleScalar 为实际原响应乘任意标量后最小残差占比。',
    'R 为相对零变化的误差下降。vs 为秩二相对给定模型的增量。cos 为变化余弦，within 各目标扣除三参照均值。diff 为异色相对另一同色的响应变化预报。h8 为全维输出。rank2 为旧训练子空间的截断预报。open 为天然条件，其他均预报相对天然条件的变化。',
    'winner 和 runner 为联合换读后的首选与第二名命中。change 为最大绝对变化的竞争色命中，risk 为方向符号命中，signed 要求两者均中。marginR 统一使用真实原首色作评价坐标。noOverlap 额外排除受体与两个轮换供体的同侧共享词片。']
    for mask,counts in scope.items():
        rows=load_columns(mask)
        lines+=['',f"## {mask} · {counts['targets']} 个对象，{counts['groups']} 类",'',
          '|指标|Qwen 英|Qwen 中|GLM 英|GLM 中|','|---|---:|---:|---:|---:|']
        for key in rows[0]:
            lines.append('|'+key+'|'+'|'.join('%.5g [%.5g, %.5g]'%tuple(row[key])for row in rows)+'|')
    (B/'tables.md').write_text('\n\n'.join(lines[:6])+'\n'+'\n'.join(lines[6:])+'\n',encoding='utf8')
if __name__=='__main__':tables()
