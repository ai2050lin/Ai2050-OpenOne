from p4655_score import *
import csv
def fmt(x):return f'{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]'if isinstance(x,list) else str(x)
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header.split())+' |','|'+'---|'*len(header.split())]+['| '+' | '.join(map(fmt,row))+' |'for row in rows])
def report(tg):
    h=read(B/(tg+'_analysis.json'));a=h['jac'];d=h['pred']
    f0=read(B/(tg+'_factor.json'));p=read(B/(tg+'_positions.json'))
    r=read(B/(tg+'_reverse.json'));t=read(B/(tg+'_transfer.json'))
    row=[f'{i}-{j-1}'for i,j in bands]
    parts=['## '+tg,'### 提前预报','D 为首块物名梯度方向。转向为同前缀两问的单位梯度差。去均指逐问跨测试物体中心化的事后检验。差值行以交互核减基线，误差改为基线减交互核，正数均为改善。无变化方向计零。']
    for names in ['D turn centerD centerTurn','MAE gapMAE opponent','D_new MAE_new opponent_new D_seen MAE_seen','resD resTurn turnNorm']:
        parts.append(table('方法 '+names,[[k]+[d[k][j]for j in names.split()]for k in methods+['gain_frame','gain_form','gain_embed']]))
    parts+=['### 末位自然反传的有符号贡献','反向由深至浅。直通项已减上一层传入的单位方向距离。各项只对指定分解成立。',
        table('层 传入 净增 直通与单位化 注意力 Gate Up RMS标量 RMS注意力径向 RMS前馈径向',[[k,a[k]['incoming'],a[k]['net'],*a[k]['turn']]for k in row]),
        '### 固定同一来向后的局部差异','先用各分支原始差向量的平方和归一，再跨层取平均。合计含所有交叉项，1 以下表示净抵消。Gate、Up 两项的交叉项单列。',
        table('层 注意力 Gate Up RMS标量 RMS注意力径向 RMS前馈径向 Gate与Up交叉 合计',[[k,*a[k]['energy'][1:],a[k]['crossGU'],a[k]['netEnergy']]for k in row])]
    for loc,name in [('end','末位去直通'),('name','传到物名')]:
        parts+=['### '+name,table('层 同物异尾 同色异物同尾 异色异物同尾 同色异物同尾减同物异尾 同长度子集差',[[k,*[a[k][loc][j]for j in ('tail','same','diff','sameMinusTail')],t[k][loc]['match1']['sameTailAdv']]for k in row])]
    parts+=['### 追加来向对照（末位）',table('起始层 反向 随机 反向减随机 反向等长 随机等长',[[k,*[g[v]for v in ['reverse','random','reverseMinusRandom','reverseLength','randomLength']]]for k,g in r.items()])]
    for key,title in [('natural','原始边界'),('learned','教学后边界'),('gain','教学增益'),('smooth','平滑原始目标'),('smoothGain','平滑增益')]:
        parts+=['### 换尾恢复率 · '+title,table('起始层 KV 残差 KV与残差 MLP KV与MLP 残差与MLP 三路联合 单项相加 真值RMS 三阶交互RMS',[[k,*[g['R'][m]for m in list('1234567')+['sum']],round(g['truthRMS'],4),round(g['factorRMS']['7'],4)]for k,g in f0[key].items()])]
        if key in p:parts.append(table('起始层 改动两词 color与is 四词 单项相加 仅改动两词的均方误差优势',[[k,*[g[m]for m in ['words','colorIs','both','sum','advWords']]]for k,g in p[key].items()]))
    return '\n\n'.join(parts)
def export(tg):
    folder=B/(tg[0]+'2');y=np.load(folder/'scores.npy');D=np.load(folder/'local.npz')['D']
    panel=read(B/(tg+'.json'));fore=np.load(B/(tg+'_pred.npz'))
    swap=B/(tg[0]+'3');edited=np.load(swap/'out.npz')['scores'][1,:,:2]
    with (B/(tg+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['item','block','english','same_color','frame','prompt','old_reference','actual','cost','new_margin',*['Dcos_'+k for k in methods],*['cost_'+k for k in methods]])
        for i,o in enumerate(ds):
            for j,a in enumerate(test):
                row=panel[8*o['a']+a]
                w.writerow([o['a'],o['block'],q['items'][o['a']]['names'][0],q['items'][o['b']]['names'][0],f'F{a:03b}',row['text'].replace('\n',' / '),colors[gold[i]],colors[y[i,j].argmax()],-blue(y[i,j]),blue(edited[i,j])if j<2 else '',*[cos(D[i,j],fore[k][i,j,:-11])for k in methods],*[fore[k][i,j,-1]for k in methods]])
if __name__=='__main__':
    for tg in tags:export(tg)
    (B/'tables.md').write_text('# P4655 双模型明细\n\n括号为 13 个物体块等权、5000 次块重采样的逐项 95% 区间，无多重比较修正。同色等长子集仅 7 块。异色循环配对有跨块依赖，只作描述。其余定义见 README。\n\n'+'\n\n'.join(map(report,tags))+'\n','utf8')
