"""Report tables generated from scored data; see README.md for definitions."""
from p4708_panel import *
def fmt(x,n=3):return f'{x:.{n}f}' if x is not None else '缺'
def ci(v):return fmt(v[0])+' ['+', '.join(map(fmt,v[1:]))+']'if v else '缺'
def pct(x):return fmt(100*x,2)
def table(head,rows):
    h=head.split()
    def line(row):
        assert len(h)==len(row)
        return '| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(h),line(['---']*len(h)),*map(line,rows)])
def mark(x):return '过'if x else '未过'
def generate():
    one=[];two=[];three=[];four=[];five=[];six=[];seven=[];eight=[];nine=[]
    for tag,label in zip(MODELS,['Qwen','GLM','Llama']):
        def get(s):return read(R/(tag+'_'+s+'.json'))
        a=get('causal');p=get('predicted');b=get('paircheck');x=get('extra')
        for mode,name in [('binary','双物'),('near','近义')]:
            t=a[mode];q=b[mode]
            for k in ['8','14']:
                z=t[k]['all'];o=z['o']
                one.append([label,name,k,pct(t[k]['energy'][0]),*[fmt(o[r][0])for r in ['P','R','I','F']],ci(o['RP']),ci(o['RZ']),mark(z['dominant'])])
            z=t['14']['all'];v=z['delta']['F'];o=z['o']
            two.append([label,name,ci(v['b-o']),ci(v['b-c']),fmt(v['k-o'][0]),fmt(v['v-o'][0]),ci(v['m-o']),mark(z['compensation'])])
            three.append([label,name,q['eligible'][0],*[q[k]['switched']for k in 'obckvm'],ci(q['VminusK'])])
            four.append([label,name,'/'.join(map(str,t['valid'])),ci(t['netHit']),ci(o['PN']),ci(o['I']),ci(x[mode]['14']['Pshapley']),ci(x[mode]['14']['PscaledOverR'])])
            same=t['14']['sameStable']
            nine.append([label,name,t['same'][0],*[str(same[r][0])+'/'+str(same[r][1])for r in 'PRF'],*[fmt(q[r]['transferError'][0])for r in 'obm']])
        z=a['near']
        s=z['14'].get('screen',{}).get('o',{})
        five.append([label,z['separate'][0]//3,*[z[k+'Check']['complete']for k in ['exact','near','null']],z['nearCheck']['passedBoth'],z['screened'][1],ci(s.get('RP')),ci(b['near']['nearVsNull'])])
        for key,v in [('common','C'),('receiver','D'),('gainDelta','Δg'),('gainDelta_ind','个体Δg')]:
            t=p[key]
            six.append([label,v,*[pct(t['R'][r][0])for r in ['template','ctx0','ctx8','ctx14','mix14']],ci(t['gap']['ctx14']['ctx0']),mark(t['pass']['ctx14'])])
        for key,desc in [('main','槽模板'),('free','去槽')]:
            t=p['tri'][key];w=t['all']['ctx14'];low=t['low']['ctx14']
            seven.append([label,desc,*[pct(t[r]['R']['ctx14'][0])for r in ['base','full','P','R','shift','boundary']],pct(t['P']['signed']['R']['ctx14'][0]),pct(t['R']['signed']['R']['ctx14'][0])])
            eight.append([label,desc,pct(w['winner']),'/'.join(map(str,w['positive'])),w['tp'],w['fp'],w['fn'],w['idCorrect'],low['n'],str(low['tp'])+'/'+str(low['positive'][0]),mark(t['passes'])])
    return '\n\n'.join(['**真实位移分解。** 能量为归一坐标中 P 的平方长度占比。末栏为余项优势判据，hs8 为分层参照。区间按物体组重抽。',table('模型 材料 层 能量% EP ER I EF ER−EP ER−EZ 判定',one),
        '**hs14 功能与规模。** 有效数为题/组。输出贡献将交互各分一半后沿整换的十一色向量投影。单位长度比为 P 与余项两条割线的输出/输入长度比，不能当作等剂量梯度。',table('模型 材料 有效 净命中 EP−EN I P输出贡献 单位长度比',four),
        '**重读补偿。** 每格为该条件的整换效应减对照条件的整换效应。',table('模型 材料 遮提示−正常 遮提示−遮相邻 平均K−正常 平均V−正常 平均KV−正常 联合',two),
        '**行为复核（事后）。** 限原来本指与下指都选中各自不同单问色的题。计同一条件未整换仍选本指、整换后选下指的题数。近义组按相邻两指，和原词三问资格不同。最后一列为 EF 的配对差。',table('模型 材料 题数 正常 遮提示 遮相邻 平均K 平均V 平均KV V−K',three),
        '**额外诊断。** 同色行只报原来命中首选者干预后保持数。相对误差为整换输出与同条件反指自然输出之间的中心化十一色距离，除以同条件两指自然距离，按组汇总平方后开根。误差小可能是指向差被消除后两输入已近似同构。',table('模型 材料 同色行 P保持 R保持 F保持 正常误差 遮提示误差 平均KV误差',nine),
        '**三物迁移。** 三色互异按物体组×关系族计，三问全对均限此分母。末列为全有效行净命中减无匹配的事后配对差。',table('模型 三色互异 原词全对 近义全对 无匹配全对 原词近义均对 原词合格物体组 原词合格ER−EP 近义减无匹配',five),
        '**双物增益减误（%）。** 配对差一栏以比例表示。',table('模型 目标 模板 ctx0 ctx8 ctx14 mix14 ctx14−ctx0 主判',six),
        '**三物输出及边界减误（%）。** 前四个输出取十一色中心化向量，最后两列只取本指减下指的标量变化。',table('模型 方案 自然 整换 P变化 R变化 整换变化 第三色边界 P有符号 R有符号',seven),
        '**三物第三色预报。** 每行288题，低领先为原始领先不超过1分的次要分组。',table('模型 方案 整换赢家% 阳性题/组 检出 误报 漏报 检出且颜色对 低领先题 低领先检出/阳性 主判',eight)])
if __name__=='__main__':print(generate())
