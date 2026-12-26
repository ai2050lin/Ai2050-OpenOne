from p4657_stats import *
def tables():
    out=['# P4657 · 逐项核对','',
        '格内为点估计 [95% 簇自助区间]，方括号省略逗号外的空格。每行 n 为物体数，同一配对双向重复，独立单位按类、属或旧块。全组按资料配对，严筛为本模型八问全对，交集为双模型均全对。少于 8 组只作描述。旧组的来源表仅限相应方向等长。表内端点均未校正多重比较。','']
    def tab(head):out.extend(['|'+'|'.join(head)+'|','|'+'---|'*len(head)])
    labs={'daily':['日常英','日常中'],'plant':['植物学','植物俗'],'legacy':['旧英','旧中']}
    code={'all':'全组','strict':'严筛','both':'交集'}
    stats=[read(B/(tg+'_stats.json'))for tg in tags]
    def rows():
        for p in panels:
            for f in code:
                for j in range(2):
                    for tg,st in zip(['Q','G'],stats):
                        a=st.get(f'{p}_{j}_{f}')
                        if a:yield tg+labs[p][j]+code[f],a
    tab(['受体侧','物体','组','原生答对/题','可换位置物体','可换位置组'])
    for name,h in rows():out.append(f"|{name}|{h['n']}|{h['groups']}|{h['natural']}/{2*h['n']}|{h['positions']}|{h['posgroups']}|")
    for title,keys in [
        ('扣除校准均值空间后的能量份额、对内残差份额、跨名余弦和对内跨名余弦','residual Dshare aliasCos Dcos'),
        ('十一色中心化分数恢复 R','alias wrong matched random'),
        ('真名优势 ΔR','vs_wrong vs_matched vs_peers vs_calibration'),
        ('对内差的方向性与联合预报救援','pairAlias pairWrong Dgain pairJoint'),
        ('跨组均值、预测残差及混合来源的救援','peers joint nameSwap tailSwap'),
        ('hs8 两处交叉对 B13 残差的影响，前三格为平方份额，末格为单换相加恢复','r_name r_tail r_inter r_add'),
        ('hs8 两处交叉对十一色换词分差的影响','y_name y_tail y_inter y_add'),
        ('只交换一侧的恢复','r_onlyName r_onlyTail y_onlyName y_onlyTail'),
        ('残差预报，词形、嵌入、hs8 物名、问尾与联合','fit_form fit_E fit_name fit_tail fit_joint'),
        ('联合预报净增','fit_vs_form fit_vs_E fit_vs_name fit_vs_tail'),
        ('对内差预报','diff_form diff_E diff_name diff_tail diff_joint'),
        ('对内差预报净增','diff_vs_form diff_vs_E diff_vs_name diff_vs_tail'),
        ('独立剂量尺度，十一色中心化与蓝色分差均方损伤','eraseMSE DeraseMSE blue_eraseMSE blue_DeraseMSE'),
        ('首选翻转率','flip_erase flip_alias flip_wrong flip_pairErase'),
        ('辅助蓝色分差恢复','blue_alias blue_wrong blue_matched blue_pairAlias')]:
        out.extend(['','## '+title,'']);keys=keys.split();tab(['受体侧']+keys)
        for name,h in rows():
            def cell(k):
                if k not in h['metrics']:return '无'
                x,l,r=h['metrics'][k]
                return f'{x:.3g} [{l:.3g},{r:.3g}]'
            out.append('|'+'|'.join([name]+[cell(k)for k in keys])+'|')
    (B/'tables.md').write_text('\n'.join(out)+'\n',encoding='utf8')
    out=['# P4657 · 追加对照与剂量','按类等权。区间为逐项 95% 簇自助法，少于八组仅描述。']
    for stem,caption,keys in [('bridge','固定受体上单独搬动 B13 残差','name_gain name_norm name_proj tail_gain tail_norm tail_proj'),
        ('dose','探索性剂量 · 正向与反向','R-0.5 R-0.25 R0.25 R0.5 vsNeg own'),
        ('dose','探索性剂量 · 实测 R 减两端插值','delta-0.5 delta-0.25 delta0.25 delta0.5')]:
        out.extend(['','## '+caption,'']);keys=keys.split();tab(['受体侧']+keys)
        for tg in tags:
            for key,h in read(B/(tg+'_'+stem+'.json')).items():
                p,j,f=key.split('_')
                out.append('|'+'|'.join([tg+labs[p][int(j)]+code[f]]+['%.3g [%.3g,%.3g]'%tuple(h[k])for k in keys])+'|')
    (B/'extra_tables.md').write_text('\n'.join(out)+'\n',encoding='utf8')
if __name__=='__main__':tables()
