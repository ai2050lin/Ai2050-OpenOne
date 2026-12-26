from p4658_stats import *
def make():
    content=['# P4658 · 按类别重采样的 95% 区间','',
      '每个数字依次为点估计及区间。Q、G 分别为 Qwen3-14B 和 GLM-4-9B。英中表示受体物名。共答为 37 对，新类为其中 20 对，全部为 95 对，余项为未达到共答条件的 58 对。各行组间独立性只作为计算假设。','']
    def panel(title,source,keys):
        names=keys.split()
        content.extend(['## '+title,'','|受体与样本|'+'|'.join(names)+'|','|'+ '---|'*(len(names)+1)])
        records=[read(B/(tag+'_'+source+'.json'))for tag in tags]
        for sub,caption in [('strict','共答'),('new','新类'),('all','全部'),('rest','余项'),('distinct','去词片重合')]:
            for name,sides in zip('QG',records):
                for side,info in zip('英中',sides):
                    if source=='robust':info=info['data']
                    if sub not in info:continue
                    content.append('|'+name+side+caption+'|'+'|'.join('%.3g [%.3g,%.3g]'%tuple(info[sub][k])for k in names)+'|')
        content.append('')
    panel('跨名剂量实测恢复 R','rescue','R_negative R_quarter R_half R_plus R_own25')
    panel('小剂量对照与首选变化率','rescue','quarter_vs_neg erase_MSE flip_erase flip_quarter')
    panel('提前选剂量的实际 R','rescue','R_mean R_form R_E R_h4 R_h8 R_direct')
    for k,label in [('A','对齐'),('B','成本'),('star','限幅剂量')]:
        panel(label+'的加权绝对误差','rescue',' '.join(k+'err_'+v for v in methods))
    panel('hs8 预报的 R 减相应基线','rescue','gain_quarter gain_mean gain_form gain_direct')
    panel('剂量饱和与实测网格可达到的恢复','rescue','dose_h8 sat_h8 grid regret_h8 secantGap_h8')
    panel('继承、其余位置和重读的 Shapley 投影','paths','share_end share_other share_read add')
    panel('单路与无后段重读的恢复','paths','only_end only_other only_read noRead')
    panel('从完整交换移除单路的相对平方变化','paths','loss_end loss_other loss_read readCoupling')
    panel('反向钳制使响应回到原生的比例','paths','reverse_clamp reverse_random reverse_full reverse_double vsRandom')
    panel('钳制导致的相对平方变化','paths','step_clamp step_random step_full step_double')
    panel('探索性 · 去掉配对内同语种共享物名词片','robust','R_quarter vs_neg R_h8 win_quarter win_h8_quarter')
    panel('探索性 · 按损伤加权的 A、B 均值','robust','pred_A actual_A pred_B actual_B')
    (B/'tables.md').write_text('\n'.join(content),encoding='utf8')
if __name__=='__main__':make()
