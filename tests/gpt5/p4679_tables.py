"""Compact reproducible tables and exemplar selected independently of model results."""
from p4679_metrics import *
def triplet(v):
    if v is None:return '—'
    return ('%.3f [%.3f, %.3f]'%tuple(v))
def short(v):
    return '%.3f'%v[0] if v else '—'
def doc(tag):
    d=B/tag[0]
    z=np.load(d/'scores.npy')
    rows=read(B/f'{tag}_test.json')
    info=read(B/f'{tag}_metrics.json')
    detail=read(B/f'{tag}_extra.json')
    a=np.load(d/'arms.npz')
    p=np.load(d/'forecast20.npz')['joint']
    proj=np.load(B/f'{tag}_trace.npz')['projection']
    text=['# '+tag+' · P4679 逐项复核','按入组方案命名。verb 前置动词，ordinal 后置序号，both 合并。区间为组级重抽95%，未作多重校正。']
    emit=text.append
    for name,m in info.items():
        r=detail[name.replace('both','all')]
        emit(f"\n## {name}\n")
        emit(f"异色正确 {m['correct']}/{m['diff']}，匿名 {m['unknown']}。强资格 {m['qualified']} 名，{m['strong_groups']} 组。")
        if 'reverse' in r:emit('材料两向都正确的对应问句数 '+str(m['reverse_both'])+'/'+str(m['diff']//2)+'。整组全对 '+str(r['reverse']['natural'][-1])+'/12。')
        emit('\n|hs|单题角色|选前项|选后项|配对同向|内减外投影|\n|---|---|---|---|---|---|')
        for k,v in m['role'].items():emit('|'+k+'|'+'|'.join([triplet(v[0]),*[short(w) for w in v[1:]]])+'|')
        emit('\nhs20 相对 hs14 方向准确率增加 '+triplet(m['roleGain'])+'。')
        emit('\n|窗口|自然 D|全钳|补 d|等幅随机|全钳损失|补 d 减随机|\n|---|---|---|---|---|---|---|')
        D=m['D']
        for w in 'EL':emit('|'+w+'|'+'|'.join(triplet(D[k]) for k in ['natural',w+'000',w+'save',w+'random',w+'loss',w+'recover'])+'|')
        emit('\n两窗都钳 '+triplet(D['both'])+'，自然−早钳−晚钳+都钳 '+triplet(D['interaction'])+'。')
        emit('\n|窗口|选择 P|内容 V|MLP|单钳 Gate 损失|单钳 Up 损失|\n|---|---|---|---|---|---|')
        for w in 'EL':emit('|'+w+'|'+'|'.join(triplet(D[w+k]) for k in ['P','V','M','gateloss','uploss'])+'|')
        emit('\n自然轨迹沿 d 的增量（描述），按注意力、MLP、全钳丢失顺序。')
        for w in 'EL':emit('\n'+w+' '+' / '.join(triplet(r[w+k]) for k in ['att','mlp','lost']))
        emit('\n|预测器|个体响应 R|十一色 R|赢家命中|前二差绝对误差|反向符号命中|\n|---|---|---|---|---|---|')
        for k in ('mean','joint0','joint8','joint14','bag20','joint20'):
            emit('|'+k+'|'+'|'.join(triplet(m['pred'][k][j]) for j in ['indiv','R','initial','gap','switchSign'])+'|')
        emit('\n个体 R 相对嵌入和同层均值特征增益 '+' / '.join(triplet(m['pred']['joint20']['gain_'+k]) for k in ['joint0','bag20'])+'。')
        emit('\n补充核算，按真正胜者与次名的有符号分差，MAE '+triplet(r['truePairMAE'])+'，前两名顺序全部预测正确 '+triplet(r['bothTop'])+'。')
        c=m['dose']
        emit(f"\n异色可切换基数 {c['N']}，同色保护基数 {c['S']}，达到反问标签的最小剂量按 0、0.5、1、1.5、2、超出范围计数。实测 {c['first']}，预报 {c['estimate']}，仅可达的剂量档命中 {triplet(c['reachable'])}。")
        for k in ['fixed','adaptive']:
            b=c[k]
            emit(f"\n{k} 切换 {b['success']}，损伤 {b['damage']}。")
        if 'equal' in c:emit("\n等成功率 %.4f，固定损伤 %s，预测损伤 %s，固定减预测 %s。"%(c['equal'],triplet(c['fixed']['matched']),triplet(c['adaptive']['matched']),triplet(c['saving'])))
    emit('\n## 固定首例 fresh longan\n')
    for j in [0,3,4,7]:
        emit('\n'+str(j)+' / '+rows[j]['text'].replace('\n',' ↵ ')+' 位置 '+str(rows[j]['slots'])+' 末 '+str(len(rows[j]['ids'])-1))
        emit('\nhs14、20、24、28 投影 '+str(proj[[14,20,24,28],j].round(5).tolist())+'，预测切换量 %.4f'%p[j,0])
        emit('\n|条件|brown|white|white−brown|赢家|\n|---|---|---|---|---|')
        for key,v in [('预测',p[j,56:67]),('自然',z[j])]+[(k,a[k][j]) for k in ['E000','Esave','Erandom','L000','Lsave','Lrandom','both','d-4','d-2','d2','d4']]:
            emit('|%s|%.5f|%.5f|%.5f|%s|'%(key,v[2],v[9],v[9]-v[2],colors[v.argmax()]))
    (B/f'{tag}_tables.md').write_text('\n'.join(text)+'\n','utf8')
if __name__=='__main__':
    for tag in sys.argv[1:] or models:doc(tag)
