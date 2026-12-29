"""Generate comparison tables, evidence index, per-file hashes and readback."""
from p4740_score import *
from tools.power_analysis import check_phase
import time
def table(title,cols):
    return ['### '+title,'','|'+cols+'|','|'+'---|'*(cols.count('|')+1)]
def join(t,*fields):
    t.append('|'+'|'.join(str(x) if not isinstance(x,float) else ('%.6g'%x)for x in fields)+'|')
def finish():
    check_write(R,1<<28)
    info=dict(phase=4740,run='p4740-'+sha(R/'seal.json')[:16],when=time.strftime('%F %T'),numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 + local hashes',
        channel='offline, no central archive or 3D update',power=check_phase(.2,384,1,.05/12),
        commands=['p4740_panel.py seal','p4740_run.py serial (missing units, stopped before observations)','p4740_retry.py serial','p4740_score.py','p4740_verify.py','p4740_gain.py','p4740_interaction.py','p4740_plot.py','p4740_finish.py'],models={})
    T=table('主判。零校准误差减同框16物校准误差，末项为不动减共同位移。括号为校正区间','模型|起点 D|斜率 S|终点 J|格式位移对 S')
    A=table('预测条件。D、J 为55分差均方误差，S 为向量平方误差。n 后为校准物数','模型|层与校准|D|S|剂量均方误差|J|起点命中|终点命中')
    B=table('首步十一色。翻转报两端都对，第三指原第三夺冠，外指原前二外夺冠。各事件列按实发、报警、严格命中、误报排列','模型|组|方案|行|起点命中|终点命中|起点有序前二|第三名命中|真前二分差MAE|翻转|第三|外')
    C=table('共同与个体。按物序奇偶组分别去均值，百分数用总方差作分母，个体内问法交互与物体效应分开。最后三列为相对真同框均值的框内预测减误率','模型|输出|奇偶组|问法|物体|交互|hs0|hs8|hs14')
    E=table('格式对照。D、S 相对不动减误率与对侧赢家命中，S末两列按起始格式拆分','模型|操作|D %|S %|对侧赢家/3072|双转单 %|单转双 %')
    F=table('实际回填。恢复以真 J 为目标，得失以 D 的人工典型色命中为参照，完整词表仅查首词元','模型|操作|分差减误 %|救回|新损伤|典型色|得|失|全词表|KL 对自然')
    G=table('固定剂量压力测试。每档3072行，事件有重复物体。事件列同前','模型|剂量|条件|终点命中|翻转|第三|外')
    H=table('末位格式差。hs 为自然进入块时的状态，post 为自然离块，D 为目标块末的双钳。末五块近似读出只用于追踪','模型|状态|校准均差向量能量|真实差能量|格式差恢复 %|斜率能量|格式斜率差能量|与最终斜率平方距离')
    def events(m):return ['/'.join(str(m[k])for k in keys)for keys in [('flips','called','correct','false'),('third','thirdCalled','thirdCorrect','thirdFalse'),('outside','outsideCalled','outsideCorrect','outsideFalse')]]
    for tag in MODELS:
        x=read(R/(tag+'_metrics.json'));v=read(R/(tag+'_verify.json'))
        info['models'][tag]=dict(main=x['main'],unit=x['unit'],measure=x['behavior'],decomposition=x['split'],primary_examples=x['events']['all']['few'],audit=x['audit'],diagnostics=v)
        info['models'][tag]['interaction']=read(R/(tag+'_interaction.json'))
        join(T,tag,*[('✓'if a['passed']else '×')+' %.5g [%.5g, %.5g]'%(a['drop'],a['lo'],a['hi']) for a in x['main'].values()])
        for k,r in x['grid'].items():join(A,tag,k,*r)
        for name,y in x['events'].items():
            for k,r in y.items():join(B,tag,name,k,*[r[w]for w in ['n','Dwin','Jwin','Dtop2','Dthird','Dmae']],*events(r))
        for k in ['D','S','dz','J']:
            r=x['split'][k]
            join(C,tag,k,*[100*r[q]for q in ['parity','frame','object','interaction']],*[100*x['fit'][a][k]['skill']for a in ['p0','p8','p14']])
        for k,r in x['format'].items():join(E,tag,k,100*r['R_D'],100*r['R_S'],r['changed']['Jwin'],*[100*a for a in r['by_side']])
        for k,r in x['real'].items():
            z=v['real'][k]
            join(F,tag,k,100*r['recovery'],*[z[q]for q in ['restored','damage','gold','gain','loss','full']],r['kl_nat'])
        for k,y in x['stress']['all'].items():
            for a,r in y.items():join(G,tag,k,a,r['Jwin'],*events(r))
        at=read(R/(tag+'.json'))['model']['blocks']-6
        for k,b in x['trace'].items():
            j=0 if k=='D'else int(k[2:])-at
            join(H,tag,'post'+k[2:] if j>0 else k,b['mean_norm2'],b['true_norm2'],100*b['recovery'],*([x['lens'][j][q]for q in ['Smean','Sdiff','Serr']]if j>0 or k=='D'else ['—']*3))
    note='zero 旧训练，few 同问法16物，trueD 真实起点，knownS 或 knownZ 另给真实斜率或剂量，linear 三项真值的一阶式。global16 使用16物跨问平均，wrong 换对侧引号，mean16 直接使用同框16物均值。带真实值的组仅作诊断。'
    (R/'tables.md').write_text(note+'\n\n'+'\n\n'.join('\n'.join(t)for t in [T,A,C,E,F,B,G,H])+'\n','utf8')
    if 'tables'in sys.argv:return
    lines=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(lines)==9216
    for i,line in enumerate(lines):
        m=json.loads(line)
        assert m['i']==i%3072 and m['model']==list(MODELS)[i//3072] and len(m['arms'])==22
    info['summary']=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]
    write(R/'conclusion.json',info)
    files=[x for x in R.rglob('*') if x.is_file() and x.name!='final.json']+list(src.glob('p4740*.*'))
    write(R/'final.json',dict(sha256={str(x.relative_to(ROOT)):sha(x)for x in files},retain='Keep frozen panels, raw measurements, sealed early predictions, calibration, logs and source. Reproduce diagnostics from scores and track. Local only.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(info['run'],len(files),len(lines))
if __name__=='__main__':finish()
