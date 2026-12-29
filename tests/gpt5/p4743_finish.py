"""Generate the P4743 local tables, row-level evidence and checksummed manifest."""
from p4743_score import *
def finish():
    check_write(R,1<<29)
    stats={tag:read(R/f'{tag}_metrics.json')for tag in MODELS}
    cross=read(R/'cross.json')
    lines=[]
    def table(name,h,fn,source=stats):
        lines.extend(['','### '+name,'','|模型|'+h+'|','|'+('---|'*(2+h.count('|')))])
        for k,m in source.items():
            for row in fn(m):
                assert len(row)==h.count('|')+1,(name,row)
                lines.append('|'+k+'|'+'|'.join(('%.6g'%a if isinstance(a,float)else str(a)) for a in row)+'|')
    table('预注册主判，正值为改善，双侧99.5833%区间；rescue 显示四个对比中下界最低者','指标|均值|下界|上界|通过|改善组/368',lambda m:[[k,*a.values()]for k,a in m['main'].items()])
    table('真异名相对各对照的55分差 MSE 减少量','对照|均值|下界|上界|通过|改善组/368',lambda m:[[k,*a.values()]for k,a in m['controls'].items()])
    table('自然路径资格，每模型5888行、1472个对象，每组四物双名双问','候选命中|全表词元命中|四行均对对象数|16行均对组数|最大自检误差',lambda m:[[m['hit'],m['free'],m['names'],m['details'].get('ownGroup',{}).get('rows',0)//16,max(m['audit'].values())]])
    table('提前预测，误差为逐行MSE，行动按四物平均预测收益正负，损失与收益保留原尺度','材料|方案|余弦|投影|能量|缺口|收益|组数|获益组|预计获益|命中|准确率|AUC|按预测行动平均收益|总补|事后正项',lambda m:[[k,t,*b.values()]for k,a in m['pred'].items()for t,b in a.items()])
    table('早期同色两物差方向跨名称的欧氏余弦，用0.5阈值诊断，hs0使用物名均值，其他为末位','材料|层|AUC|准确率',lambda m:[[k,t,*b.values()]for k,a in m['conditional'].items()for t,b in a.items()])
    table('补回相对不补的减误率，负值为损伤，统一自然目标。ind为独立正反两向的平均','材料|行数|原MSE|真|反|第三|半剂量|钳G真|钳G第三|钳前二|钳后三|钳Up|联合钳|ind|补前赢家一致|真名后|钳G后',lambda m:[[k,*a.values()]for k,a in m['details'].items()])
    table('读取路径，投影和能量除以自然缺口，within用对应钳制自身参考，self为自身方向还原自然结果的减误率','材料|条件|余弦|投影|能量|减误|within|self',lambda m:[[k,t,*b.values()]for k,a in m['branches'].items()for t,b in a.items()])
    table('自然赢家的保护与误伤，计数为行数，第三指原前二之外','材料|条件|行数|命中|救回|误伤|前二有序一致|前二交换|第三',lambda m:[[k,t,*b.values()]for k,a in m['actions'].items()for t,b in a.items()])
    table('三模型共同资格与全池。pair仅要求接收两物合格，group四物都合格。无支持不列。','材料|行数|真|第三|独立|钳G真|钳G第三|钳G自身|前后交互|G和Up交互|真对第三优势损失|投影项|能量项|赢家补前|补后|钳G后',lambda m:[[k,*[a[j]for j in ['n','free_alias','free_third','ind','g_alias','g_third','g_own','interaction','gateUp','selective','align','energy','before','after','gWin']]]for k,a in m.items()],cross)
    table('钳制后五层 Gate 前后的同一跨名补回响应方向','材料|能量比|投影比|平均余弦|钳后正交分量占比',lambda m:[[k,*[a[j]for j in ['gNorm','gProjection','gCos','gOrth']]]for k,a in m.items()],cross)
    dy={k:read(R/f'{k}_dynamics.json')for k in MODELS}
    policy={k:read(R/f'{k}_policy.json')for k in MODELS}
    table('固定 Gate 后的逐层动态，最终归一化与词表头用于中间层，仅作诊断','材料|块|行数|方向余弦|能量比|改变MSE|自由对齐|自由减误|赢家一致',lambda m:[[k,t,*b.values()]for k,a in m['stages'].items()for t,b in a.items()],dy)
    table('同组同名型同问法去四物均值，预测相对个体差异为零的减误率','材料|层|方向|投影|能量|缺口',lambda m:[[k,t,*b['within']]for k,a in m['individual'].items()for t,b in a.items()],dy)
    table('逐组同时击败不补、反向、第三物和独立物对的实测数量','材料|自由|固定Gate|组数|正反余弦|半量线性偏离',lambda m:[[k,*a.values()]for k,a in m['strict'].items()],dy)
    table('事后三档剂量决策。oracle 使用真实结果，仅作上界。救回和损伤均相对不补的原赢家保持情况','材料|方案|不补组|半量组|全量组|实测减误|最佳剂量命中|获益组|损伤组|救回行|损伤行',lambda m:[[k,t,*a['count'],*[a[j]for j in ['skill','match','positive','negative','fix','harm']]]for k,v in m.items()for t,a in v.items()],policy)
    axial={k:read(R/f'{k}_axial.json')for k in MODELS}
    table('事后检查。固定 Gate 引起的真对第三优势下降，相对自然缺口。统一倍数来自其他折自身回放','材料|沿原方向|正交|统一倍数预测|实测|剩余|逐行RMSE原尺度',lambda m:[[k,*m[k]['contrast'].values()]for k in ['all','daily','plant','plantGenus'] ],axial)
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    if 'tables'in sys.argv:return
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in stats:
            d=R/tag
            doc,L,e,s=dataset(tag)
            a=response(L['free_own']-L['free_omit'],L['free_alias']-L['free_omit'])
            Q=s['logits'];T=s['tokens']
            for i,row in enumerate(doc['rows']):
                case=dict(model=tag,index=i,input=row['text'],gold=vocab[row['gold']],group=row['group'],actual=T[1,i].tolist(),
                          natural=Q[1,i].tolist(),predicted=e['hs14'][i].tolist(),target=a[i].tolist(),gain=2*a[i,1]-a[i,2],
                          hit=bool(Q[1,i].argmax()==row['gold']),winners={k:vocab[int(v[i].argmax())]for k,v in L.items()})
                file.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==17664
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//5888]and a['index']==i%5888 and len(a['actual'])==2
    for tag in stats:assert max(read(R/f'{tag}_verify.json').values())<.01
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    run='p4743-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4743*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Panels and snapshot manifest, sealed forecasts and features, native state and switched-token outcomes, trajectory, tests and summary.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files))
if __name__=='__main__':finish()
