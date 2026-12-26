from p4659_metrics import *
def table():
    check_write(B,64<<20)
    lines=['# P4659 · 类别等权结果',
      '英、中指受体物名，问尾均为英文。按类别重抽 5,000 次的逐项 95% 区间，同一类内保留两方向和各模型条件。比率按组等权汇总后相除。strict 为共同答对，distinct 另要求同侧物名无共同词片，all 包括未答对。旧组仅开发。',
      'D 为自身方向，V 为另一名称方向（非注意力值向量），G 为二方向 Gram。reuse 相对零预测，cos 单位方向余弦，interaction 按开放响应归一。stepV 为 ⅛ 和 1/16 导数估计差的相对平方误差。angleShare 为转向项占总平方误差比例。',
      'err 为擦除损伤加权绝对误差。gain 为对照误差减去 hs8 误差，vs 为 hs8 实测救援率减去对照。direct 只预测剂量。R 为相对擦除的十一色均方误差降低，flip 为相对原始首色变化。grid 为事后在 0、¼、½、1 中逐例挑最佳的参考。cal 为局部近似与实际误差的绝对差除以擦除损伤。']
    for kind,sub in [('new','strict'),('new','distinct'),('new','all'),('old','strict'),('old','all')]:
        lines.extend(['',f'## {kind} / {sub}','','|指标|Qwen 英|Qwen 中|GLM 英|GLM 中|','|---|---:|---:|---:|---:|'])
        columns=[]
        for tag in tags:
            for j,t in enumerate(read(B/(tag+'_'+kind+'.json'))):
                row=t[sub]
                if kind=='new':
                    extra=read(B/(tag+'_transfer.json'))[j]
                    row.update(extra['decomposition'][sub])
                    if sub=='strict':row.update(extra['within'])
                columns.append(row)
        for k in columns[0]:
            if k.endswith('_direct')and any(x in k for x in ['_A','_B']):continue
            if 'vsRoll' in k:continue
            lines.append('|'+k+'|'+'|'.join('%.4f [%.4f, %.4f]'%tuple(col[k]) for col in columns)+'|')
    (B/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':table()
