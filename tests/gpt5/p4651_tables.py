from p4651_panel import *
import numpy as np
rows=[]
def put(line=''):rows.append(line)
def tab(header,values):
    put('| '+' | '.join(header)+' |')
    put('| '+' | '.join(['---']*len(header))+' |')
    for v in values:put('| '+' | '.join(str(x)for x in v)+' |')
    put()
def fmt(v):return f'{v:.3f}'
def band(v):return '未定义' if v is None else f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]'
def main():
    put('# P4651 · 原始分数、交叉装配与误差核对')
    put('下表以方向为计数单位。连续量的区间按科或物体等权，5,000 次成簇重抽，均为逐项 95% 区间，未校正多重比较。角色平均增量列按逐条记录等权。教学分差为目标色相对其他十色 logsumexp。负值允许。')
    put()
    put('E 为训练物名 token 行，W 为 B0 的 Q、K、V 权重。1 是第一步，s 是各自训练两步，j 是一起训练两步后只重装该组件。ind 为分别学再组合，joint 为共同学再组合。eq 先取三个方案中最小的两步净位移范数，再对各自净位移作整体缩放。half 为联合路径的半剂量。noQ 等项只切断首步回到输入行的对应分支再配平范数。res 只保留残差。')
    put()
    for tag,model in [('q1','Qwen3-14B'),('g1','GLM-4-9B-Chat-HF')]:
        put('## '+model)
        put()
        for stem,label in [('plant','同色植物'),('part','合格部位')]:
            v=read(L/f'{tag}_{stem}.json');a=v['actions']
            b=read(L/f'{tag}_{stem}_function.json')
            put('### '+label)
            put()
            put('方向数 %d，独立簇 %d。四路梯度重合最大相对误差 %.3g。显式矩阵和因子乘法相对误差 %.3g。小步中心差相对误差中位 %.3g，最大 %.3g。撤销后最大分数误差 %.3g。'%(v['cases'],v['groups'],max(v['gradErrors'][0],v['gradErrors'][3]),v['gradErrors'][1],v['fdMedian'],v['fdMax'],v['restore']))
            put()
            tab(['路径','范数比','沿总梯度投影'],[[k,band(v['normratio'][i]),band(v['proj'][i])]for i,k in enumerate(['残差','Q','K','V'])])
            roles=['教学','改写','真俗名','叶色','错物学名','错物俗名']if stem=='plant' else ['教学','改写','换序','其他部位','错物','改写换序']
            tab(['与原问梯度余弦','输入行 E','E 零向量数','共享权重 W'],[[roles[i],band(v['alignment']['E'][i-1]),v['alignment']['zeroE'][i],band(v['alignment']['W'][i-1])] for i in [1,2,3]])
            put('后六列为首选结果。前三列为命中新色数，后三列为相对原首选的改变数。')
            put()
            tab(['方案','净位移']+[r+' 命中'for r in roles[:3]]+[r+' 改变'for r in roles[3:]],[[k,fmt(r['budget'][2]),*r['win'][:3],*r['change'][3:]]for k,r in a.items()])
            tab(['分差增量']+roles,[[k,*map(fmt,r['delta'])]for k,r in a.items()])
            tab(['对照','原问分差之差','改写分差之差'],[[k,band(v['contrast'][k][0]),band(v['contrast'][k][1])] for k in ['dropQ','dropK','dropV','dropQK','dropAll','I1','I','Ihalf','Iind','match','eqMatch']])
            put('drop 为完整学习减去去除该支路的效果。I 为两项合装增量减分装增量和。match 为共同学习减分别学习后重组。')
            put()
            if stem=='plant':
                tab(['方案','教学减错物学名','真俗名减错物俗名'],[[k,band(b['f'][k]['teachLessOther']),band(b['f'][k]['aliasLessOther'])]for k in ['Es','Ws','joint','ind','eqJ','eqInd','adapt','eqAdapt']])
                geo=read(L/(tag+'_geometry.json'))
                tab(['名段平均投影','样本参与率维数','同属学名余弦','真减错俗名余弦'],[[k,fmt(geo[k]['effective_rank']),band(geo[k]['centeredSameGenus']),band(geo[k]['centeredTrueMinusWrong'])]for k in ['emb','norm','q','k','v','attention']])
                m=read(L/(tag+'_transfer.json'))
                tab(['首步错物预测','实测均值','预测均值','较零降错','较留科均值降错','均方误差优势'],[[k,fmt(r['mean']),fmt(r['pred']),fmt(r['zero']),fmt(r['other']),band(r['gainCI'])]for k,r in m.items()])
                z=read(L/(tag+'_sources.json'))
                tab(['教师位置 / 受体']+['前缀','属名','种加词','题尾'],[[k,*map(fmt,v)]for k,v in zip(['前缀','属名','种加词','题尾'],z['table'])])
                c=read(L/(tag[0]+'2_summary.json'))
                tab(['仅保留训练来源','教学','错物','教学减错物','原问命中','错物改变'],[[k,band(r['teach']),band(r['other']),band(r['difference']),r['hits'][0],r['changed'][4]]for k,r in c.items() if type(r)==dict])
            else:
                ex=read(L/(tag+'_prefix.json'))
                put('西瓜示例的瓜瓤和瓜皮读取前缀相同。目标均为蓝时输入行梯度余弦 %.4f，共享权重梯度余弦 %.4f。'%(ex['e'][0],ex['w'][0]))
                put()
                tab(['西瓜','瓜瓤增量','瓜皮增量','瓜瓤首选编号','瓜皮首选编号'],[[k,fmt(r['shift'][0]),fmt(r['shift'][3]),r['winners'][0],r['winners'][3]]for k,r in ex['watermelon'].items() if k in ['base','E1','W1','Es','Ws','joint','ind','eqJ']])
    put('颜色编号按 P4609 为 0 黑、1 蓝、2 棕、3 灰、4 绿、5 橙、6 粉、7 紫、8 红、9 白、10 黄。')
    (L/'tables.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
if __name__=='__main__':main()
