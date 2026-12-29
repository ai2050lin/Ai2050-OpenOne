"""Local evidence index. Re-check all sealed inputs, predictions and output receipts."""
from p4720_score import *
import re
def compact(z,pct=False):
    return ('%.2f [%.2f, %.2f]%%'%tuple(np.array(z)*100) if pct else '%.4f [%.4f, %.4f]'%tuple(z))
def finish():
    ex=R/'extension';follow=R/'transfer'
    for seal in (R/'seal.json',R/'plan2.json',ex/'seal.json',follow/'seal.json'):old.verify(seal)
    more=read(ex/'summary.json')
    supply=read(R/'supply.json')
    hold=read(follow/'result.json')
    lines=['# P4720 数值与审计入口','','区间为 98.33%，额外切片仅供诊断。合并面板不跨组增配。']
    receipt=dict(device='local offline',manualSeed=4720,metadataWarning='Main plan.json seed 4719 is stale. Actual torch.manual_seed 4720. No sampled tokens.',runs=[])
    for t0 in MODELS:
        tag=t0[0]
        for path in [verified(t0,'basis'),verified(t0,'validate'),ex/'test'/tag]+([follow/'test/l']if tag=='l'else []):
            for f,h in read(path/'done.json').items():assert sha(path/f)==h
            errors=read(path/'audit.json');assert max(errors.values())<.005
            log=(path/'progress.log').read_text('utf8').splitlines()
            assert 'complete 100/100'in log[-1]and not(path/'error.log').exists()
            receipt['runs'].append(dict(model=t0,folder=str(path.relative_to(R)),start=log[0],end=log[-1],hash=sha(path/'done.json'),errors=errors))
        b=read(R/(t0+'_score.json'));c=read(R/(t0+'_compression.json'));e=more['model'][t0]
        lines+=['','## '+t0,'',f'[预测与干预评分]({t0}_score.json) · [独立口径复算]({t0}_audit.json) · [少层采样]({t0}_compression.json) · [主组逐边]({t0}_edges.csv) · [封存预测]({t0}_pred.json) · [接收验证](validate/{tag}/done.json) · [扩样](extension/test/{tag}/done.json)','',
        '|组合|分层误差|抹平误差|反转误差|方向余弦|','|---|---:|---:|---:|---:|']
        for ix,title in zip(['all','0','1','2','3'],['合计','前重','后重','交替','正弦']):
            z=b['stages'][ix]
            lines.append('|'+title+'|'+'|'.join([compact(z[k],True)for k in ['local','flat','back']]+[compact(z['localCos'])])+'|')
        lines+=['','|单层读数数量|四供体共享权重|按供体拟合|用另三供体拟合|','|---|---:|---:|---:|']
        for n in ['1','2','4','6','12']:lines+=['|'+n+'|'+'|'.join(compact(c[m][n]['error'],True)for m in ['shared','donor','other3'])+'|']
        lines+=['','|预测指标|减误率|','|---|---:|']
        for k,v0 in {**b['stages']['all'],**b['forecast']}.items():
            if k in ['local','localCos','flat','back','flatCos','backCos','beatflat','beatback','passCal']:continue
            lines+=['|'+k+'|'+compact(v0,True)+'|']
        lines+=['','|配对|数量|属数|贪心独立对|真减假余弦|双名个体差方向余弦|','|---|---:|---:|---:|---:|---:|']
        rows={**b['alignment'],'USDA 俗名':read(R/(t0+'_audit.json'))['commonOnly'],**{k:s for k,s in e.items()if 'Strict'in k or k.startswith('extra')}}
        rows.update({'去花色 '+k:v for k,v in supply['diagnostics'][t0]['dropGold'].items()})
        for k,z in rows.items():
            if not z.get('adv'):continue
            lines+=['|'+k+'|'+'|'.join(str(i)for i in [z.get('pairs',z.get('count')),z['genus'],z['independent'],compact(z['adv']),compact(z['contrast'])])+'|']
    lines+=['','## 新接收者与新属的 Llama 追加检验','','|指标|减误率|','|---|---:|']
    for k,w in hold['scores'].items():lines+=['|'+k+'|'+compact(w,True)+'|']
    lines+=['','## 变量与文件','','early0/8/14 分别为嵌入和两处浅中层接收核。Int 为四个固定供体的交互。plant0/8/14 和 pred0/8/14 是跨属预测，Gap 对同属两个物种再作差，Equal、Clean 为等长及无三字符重叠子集。directV 是进入接收计算前的原始 V。common 根据名称格式筛选，USDA 俗名逐条核对。strict 和 extraStrict 是八答全中，allStrict 为探索性合并。双名个体差按两物学名响应之差和两物别名响应之差求余弦。','',
    'basis 与 validate 中 test.npz 的 profile 轴为接收对、物序、曲线、供体、负正步、颜色。trace 为后续块、干预层或曲线、供体、物序，接收对上取平均。plant 轴为接收对、物序、命名形式、物种、负正步、颜色。每个模型键的 JSON 有逐题文本、ID、分词与颜色词组。主实验前后两组植物的接收者分别是 0–11 及 80–91，扩样用 80–91，追加用 92–103，编号从零起。',
    '','[主组材料](roster.json) · [扩样材料](extension/roster.json) · [合并逐边数据](extension/all_pairs.csv) · [合格清单与重叠](extension/summary.json) · [最大配对](supply.json) · [新属检验](transfer/result.json) · [运行收据](receipts.json)']
    (R/'appendix.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(R/'receipts.json',receipt)
    files=[p for p in R.rglob('*')if p.is_file() and p!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4720*.py'))
    write(R/'final.json',{str(p.relative_to(ROOT)):sha(p)for p in sorted(files)})
    old.verify(R/'final.json')
    for f in (R/'README.md',R/'appendix.md'):
        for x in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):assert (f.parent/x).exists(),x
    print('OK',len(receipt['runs']),len(files),sum(p.stat().st_size for p in files))
if __name__=='__main__':finish()
