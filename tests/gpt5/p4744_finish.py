"""Tabulate and checksum the offline P4744 packet."""
from p4744_score import *
def finish():
    stats={k:read(R/f'{k}_metrics.json')for k in MODELS}
    common=read(R/'common.json')
    lines=['# P4744 分层复核表','顺序为 Qwen、GLM、Llama。能量均指十一色中心化向量的平方长度。负减误率表示偏离自然输出更多。']
    def table(title,head,f):
        lines.extend(['','### '+title,'','|模型|'+head+'|','|---'*(2+head.count('|'))+'|'])
        for k,v in stats.items():
            for row in f(k,v):
                lines.append('|'+k+'|'+'|'.join(f'{x:.7f}'if isinstance(x,float)else str(x)for x in row)+'|')
    table('冻结判据，区间 99.5833%。share 单项，omit/third/ind 交并，gate 单项，gain/turn 交并',
          '对比|均值|下界|上界|严格行均值|正向组/416',lambda k,v:[[name,*z.values()]for name,z in v['tests'].items()])
    table('行为和原始分差。full 为全词表首位，hit 为十一色首位',
          '层|行|hit|full|删除MSE|等输入别名减误率|等能别名减误率|等能第三物减误率|等能固定Gate别名减误率',
          lambda k,v:[[name,z['n'],z['hit'],z['full'],z['base'],*[z['skill'][t]for t in ['free_alias','eq_free_alias','eq_free_third','eq_g_alias']]]for name,z in v['qual'].items()if z])
    table('真别名相对第三物的优势，统一除以删除 MSE。平行与正交的和为等能钳后优势',
          '层|等输入自由|等输入钳制|等能自由|等能钳制|等能平行|等能正交',
          lambda k,v:[[name,*z['adv'],*z['components'][:2]]for name,z in v['qual'].items()if z])
    table('增益和转向预测，误差越小越好。后两列按组与名称形式扣除物体均值',
          '层|特征|增益MSE|转向MSE|组内增益MSE|组内转向MSE',
          lambda k,v:[[name,t,*z['forecast'][t],*z['centered'][t]]for name,z in v['qual'].items() if z and z['centered'] for t in z['forecast']])
    table('赢家变化相对自然赢家，救回和新增损伤相对删除，最后一列为原来答对但现在答错',
          '操作|改变|救回|新增|正确受损',lambda k,v:[[op,*z]for op,z in v['qual']['all']['wins'].items()])
    table('探索性复核。joint 为三模型交集，hard 为同组全对且跨名型无词片重合。去目标色后重算其余45分差',
          '层|行|全色减误|全色真对错|全色钳制影响|去色减误|去色真对错|去色钳制影响|删除变赢家|恢复赢家',
          lambda k,v:[[name,z['n'],*z['all'],*z['minusGold'],z['damaged'],z['restored']]for name,z in common[k].items()if z])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    if 'tables'in sys.argv:return
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in stats:
            d=R/tag;doc=read(R/f'{tag}.json');s=np.load(d/'scores.npz');e=np.load(d/'early.npz')
            L=loadmat(d);Q=s['logits'];T=s['tokens'];a=np.load(d/'matrix.npz')
            y=a['truth'];valid=a['strict'];pred={k:e[k]for k in ['lex','hs0','hs8','hs14']}
            for i,row in enumerate(doc['rows']):
                case=dict(model=tag,index=i,input=row['text'],gold=vocab[row['gold']],group=row['group'],actual=T[1,i].tolist(),
                    natural=Q[1,i].tolist(),predicted={k:v[i,1].tolist()for k,v in pred.items()},target=y[i,1].tolist(),
                    matched=bool(valid[i]),hit=bool(Q[1,i].argmax()==row['gold']),winners={k:vocab[int(v[i].argmax())]for k,v in L.items()})
                file.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==9984
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//3328]and a['index']==i%3328 and len(a['actual'])==2
    for tag in stats:assert max(read(R/f'{tag}_verify.json').values())<.01
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    run='p4744-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,controls='common.json',protocol='protocol.md',summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4744*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Panels and snapshot manifest, sealed forecasts and features, native state and switched-token outcomes, measured doses, terminal splits, directed matrices, exploratory controls, tests and summary.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files))
if __name__=='__main__':finish()
