"""Human-readable unrounded-source denominators and uncertainty."""
from p4724_score import *
def fmt(v):
    return '—'if v is None else f'{v*100:.2f}'
def span(v,scale=100):return '%.3f [%.3f, %.3f]'%tuple(scale*np.array(v))
def tables():
    lines=[]
    def row(*args):lines.append('| '+' | '.join(str(x)for x in args)+' |')
    def section(title,cols):
        lines.extend(['','### '+title,''])
        row(*cols.split())
        lines.append('|'+'---|'*len(cols.split()))
    results={t:read(R/t/'results.json')for t in MODELS}
    section('消差为零，原样为100，数值为恢复率百分比，缺名不填补','模型 子集 对数 '+' '.join(arms[2:]))
    for t,x in results.items():
        for name,v in x['recovery'].items():row(t,name,v['n'],*[fmt(z)for z in v['R'][2:]])
    section('学名组主比较，百分点与按配对重抽校正区间','模型 G减随机 U减随机 G减U')
    for t,x in results.items():
        row(t,*[span(z)for z in x['recovery']['latin']['interval']])
    section('学名组分任务恢复率，按问尾、属性区分，单位百分比','模型 结尾 任务 G U 垂直 随机 换属性 去G 去U')
    for t,x in results.items():
        a=x['recovery']['latin']['cells']
        for f,b in itertools.product(range(2),repeat=2):
            row(t,['冒号','is'][f],['花色','花季'][b],*[fmt(a[k][f][b])for k in (2,4,8,10,12,15,16)])
    section('提前预测。自然与干预的首选只在各自候选内判定，百分比以外列为原单位','模型 子集 来源 有符号RMSE 正负命中% 相关 G相关 U相关 自然首选吻合% 翻转数/总数 TP FP 召回% 精度% F1% 去向也对')
    for t,x in results.items():
        for name,v in x['predictions'].items():
            for method in ['fixed','lex','h0','h8','h14','shuffled']:
                d=v[method];z=d['flips']
                row(t,name,method,round(d['rmse'],5),fmt(d['sign']),round(d['cor'],4),*[round(x['cor'],4)for x in d['paths']],fmt(d['init']),str(z['changed'])+'/'+str(z['total']),z['tp'],z['fp'],fmt(z['recall']),fmt(z['precision']),fmt(z['f1']),d['correct_destination'])
    section('基线均方误差减去 hs14 均方误差，乘1000，主比较为学名','模型 子集 固定 词形 错位')
    for t,x in results.items():
        for name,v in x['predictions'].items():
            row(t,name,*[span(z,1000)for z in v['interval']])
    section('事实资格，单题与原始对象对分开统计。0为花色，1为花季','模型 组 对数 学名正确 仅属正确 无名正确 学名两物双问全对 仅属四问全对 双名八问全对')
    for t,x in results.items():
        for typ,z in x['behavior']['groups'].items():
            row(t,typ,z['pairs'],*[str(z[k+'_correct'])+'/'+str(z[k+'_total'])for k in ['n','genus','blank']],z['n_four'],z['genus_four'],str(z['eight'])+'/'+str(z['dual']))
    section('事后几何检查及等长子集。命中单位为物种对乘问尾乘属性，不能当成336个独立样本','模型 角度预报G胜 G实胜 一致数 等长对数 等长G% 等长U% 等长垂直% 等长随机%')
    for t in MODELS:
        r=read(R/t/'diagnostics.json')
        a=r['angle'];v=r['extra']['length']
        row(t,a['G_long'],a['G_wins'],str(a['agree'])+'/'+str(a['n']),v[0],*[fmt(z) for z in v[1:]])
    section('追加局部插值，使用同一题实际测得的两方向响应，不能当提前预报','模型 路径 单方向保真% 双方向保真% 双方向符号吻合%')
    for t in MODELS:
        for k,x in read(R/t/'plane.json').items():
            row(t,k,fmt(x['along_only']['fit']),fmt(x['both']['fit']),fmt(x['both']['sign']))
    section('事后拆开竞争边界，三元组依次为翻转命中、误报、去向也命中。非盲测列只供定位误差','模型 任务 真实翻转/总数 hs14 给真实起点 给真实增量 领先小于0.5时的翻转/总数')
    for t in MODELS:
        for q,x in read(R/t/'boundary.json').items():
            row(t,['花色','季节'][int(q)],str(x['events'])+'/'+str(x['n']),x['full'],x['known_start'],x['known_effect'],str(x['small_flipped'])+'/'+str(x['small']))
    section('跨层功能图谱，两属性方向的平均余弦，学名组两种问尾等权','模型 块 Gate差 Up差 总写入差 两路径之间')
    for t,x in results.items():
        trace=np.array(x['trace']).mean((1,2))
        for i,v in enumerate(trace):row(t,i,*['%.4f'%v[j]for j in (6,7,8,3)])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':tables()
