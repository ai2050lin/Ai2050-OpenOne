"""Summaries and readback."""
from p4741_score import *
import time
def finish():
    check_write(R,1<<28)
    stats={tag:read(R/f'{tag}_metrics.json')for tag in MODELS}
    lines=[]
    def table(name,h,fn):
        lines.extend(['','### '+name,'','|模型|'+h+'|','|'+('---|'*(2+h.count('|')))])
        for k,m in stats.items():
            for row in fn(m):
                lines.append('|'+k+'|'+'|'.join(('%.6g'%v if isinstance(v,float)else str(v)) for v in row)+'|')
    table('主判误差之差及99.5833%区间，正为改善','指标|减误|下界|上界|通过|改善对数/320',lambda m:[[k,*v.values()] for k,v in m['main'].items()])
    table('共同操作及互补位移，百分比相对不动，按问法中心化','注入|全量 %|个体 %|模板一 %|模板二 %',lambda m:[[k,*[100*z for z in (a['total'],a['within'],*a['by_family'])]]for k,a in m['effects'].items()])
    table('四格对称分解，去掉方格均值的能量百分比','对象|末位|前缀|交互',lambda m:[[k,*[100*z for z in v['share']]]for k,v in m['quad'].items()])
    table('后五层干预。末列为同时固定最终读出尺度后的投影','固定分支|对真实个体响应减误 %|相对完整操作投影 %|再固定读出尺度 %',lambda m:[[k,100*a['toTarget']['within'],100*a['toFull']['same'],100*a['fixed']['same']]for k,a in m['branch'].items()])
    table('提前预测的个体减误率和起终点命中数','层|个体响应 %|模板一 %|模板二 %|起点 %|斜率 %|剂量 %|起点/1280|终点/1280',lambda m:[[k,100*a['format']['within'],*[100*v for v in a['format']['by_family']],*[100*a[v]['within']for v in ['D','S','dz']],a['Dwin'],a['Jwin']]for k,a in m['early'].items()])
    table('真实越界按两个方向计，每模型2560次，档位1至5，含未过','预测|实际|严格命中|误报|原第三越界|第三命中|档位 MSE|从不越界 MSE',lambda m:[[k,*[a['all'][v]for v in ['events','strict','false','third','thirdHit','mse','never']]]for k,a in m['dose'].items()])
    table('D 至 J 的赢家恢复与人工参照','方案|翻转|名称|救回|新增偏离|原第三夺冠|典型色命中',lambda m:[[k,*a.values()]for k,a in m['winner'].items()])
    table('分组，按整体同框均值中心化，百分比','分组|行数|原配|换缓存|换末位|提前预报',lambda m:[[k,a['n'],*[100*a[j]for j in ['full','kv','x','early']]]for k,a in m['support'].items()])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    if 'tables' in sys.argv:return
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==3840
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//1280]and a['index']==i%1280 and len(a['actual'])==2
    for tag in stats:
        assert max(read(R/(tag+'_verify.json'))['checks'].values())<.01
    run='p4741-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4741*.*'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Local-only raw paired panels, sealed features, interventions, full first token winners, logs, scripts and summary.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files))
if __name__=='__main__':finish()
