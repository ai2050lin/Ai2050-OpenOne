"""Tabulate exposed data descriptively, without changing the frozen primary endpoints."""
from p4723_score import *
def tabulate():
    check_write(R,1<<27)
    rows=[]
    def section(title,cols):
        rows.extend(['','### '+title,'','| '+' | '.join(cols.split())+' |','|'+'---|'*len(cols.split())])
    def row(*xs):rows.append('| '+' | '.join(map(str,xs))+' |')
    def it(v,scale=1):return ('%.4f [%.4f, %.4f]'%tuple(np.array(v)*scale))
    res={k:read(R/k/'results.json')for k in MODELS}
    section('末位门控乘积，三个差值均以倒数第四块为基准，区间按18项校正','模型 结尾 最低块 前一块 后一块 末块 通过')
    for t,r in res.items():
        z=r['depth']['z']
        for j,f in enumerate(F):row(t,f,z['minimum'][j],*[it(x)for x in z['contrast'][j]],z['exact'][j])
    section('两问间物种差余弦，事后拆开六种属性组合，括号外为倒数第四块，括号内为末块','模型 结尾 花叶 花序 花季 叶序 叶季 序季')
    rows.insert(-2,'花、叶、序、季分别代表花色、叶色、叶序和花季。此处每列是两个问题组成的组合。')
    for t in MODELS:
        z=np.load(R/t/'natural.npz')['z'].astype(float)
        for j,f in enumerate(F):
            a=z[:, :,j].mean(1)
            row(t,f,*['%.3f (%.3f)'%(a[-4,i,k],a[-1,i,k])for i,k in zip(*oo)])
    section('各自最低块，按冒号和 is 排列，仅乘积预注册','模型 乘积 注意力 块后状态 已激活Gate Up MLP')
    for t,r in res.items():row(t,*[v['minimum']for v in r['depth'].values()])
    section('各分支相对平方变化与有符号投影，按四任务两格式等权，乘100','模型 块 分支 相对平方变化 带符号投影')
    for t,r in res.items():
        for b,block in r.items():
            if b.startswith('B'):
                for k,v in block.items():row(t,b,k,'%.4f'%(v['energy']*100),'%.4f'%(v['projection']*100))
    section('事后按属重抽95%区间，平方变化差乘100，未作多重比较调整','模型 块 乘积减直接注意力 Gate减Up 乘积减重算注意力')
    for t in MODELS:
        for b,vs in read(R/t/'readback.json')['branch'].items():row(t,b,*[it(x,100)for x in vs.values()])
    section('实测恢复率，跨属性12个有向组合乘两种格式等权，单位百分比','模型 全幅 半幅 固定 h0 h8 h14 反向')
    for t,r in res.items():row(t,*['%.4f'%(x*100)for x in r['gain']['mean'][1:]])
    section('提前预测验收，绝对值为百分比，差为百分点，九项校正','模型 h14 h14减固定 h14减半幅 通过')
    for t,r in res.items():row(t,*[it(x,100)for x in r['gain']['test']],r['gain']['passed'])
    section('事后检查增益的个体差异，相关针对线性插值最优剂量，置换收益为保持端点的线性估计，不当真实干预','模型 预测层 组内标准差 去组均值相关 比随机调换个体高多少百分点')
    for t in MODELS:
        for k,v in read(R/t/'readback.json')['diagnostics'].items():
            row(t,k,*['%.5f'%x for x in [v['lambda_sd'],v['corr'],v['object_advantage_linear']*100]])
    section('事实资格，单物种正确数为冒号和 is，成对要求两物两问尾全对，双名要求八问全对，空缺不计','模型 组 属性 可评物种 学名 仅属 Unknown 异值对合格 双名异值合格')
    for t,r in res.items():
        for role in ('test','supp'):
            for b,v in enumerate(r['behavior'][role]):
                def combined(n):
                    if n+'_colon' not in v or not v['known']:return '—'
                    return str(v[n+'_colon'])+' / '+str(v[n+'_is'])
                def count(a,b):return str(v.get(a,0))+'/'+str(v[b])if v.get(b,0)else '—'
                row(t,role,T[b],v['known'],combined('name'),combined('genus'),combined('none'),count('diff_stable','diff'),count('diff_both','diff_dual'))
    section('补充核对异值对单题，分母含两物两个问尾，未当作独立样本','模型 块 属性 操作 题数 自然对 干预对 赢家变 对变错 错变对')
    for t in MODELS:
        D=describe(t)['blocks']
        for k in (D-4,D-1):
            v=np.load(R/t/f'ab{k}.npy')
            for b in (0,3):
                l,h=ranges[b]
                a=v[...,b,l:h].argmax(-1)+l
                valid=[];correct=[]
                for i,p in enumerate(pairs[:m]):
                    g=[x['gold'][b] for x in p['pair']]
                    if not all(g) or set(g[0])&set(g[1]):continue
                    valid.append(i)
                    correct.append(np.stack([np.isin(a[:,i,j],[vocab.index(w) for w in g[j]]) for j in [0,1]],1))
                ok=np.stack(correct,1)
                for i,op in [(3,'A'),(8,'A重算'),(5,'Gate'),(6,'Up'),(9,'乘积'),(10,'联合')]:
                    row(t,k,T[b],op,ok[7].size,ok[7].sum(),ok[i].sum(),(a[i,valid]!=a[7,valid]).sum(),(ok[7]&~ok[i]).sum(),(~ok[7]&ok[i]).sum())
    (R/'tables.md').write_text('\n'.join(rows)+'\n','utf8')
if __name__=='__main__':tabulate()
