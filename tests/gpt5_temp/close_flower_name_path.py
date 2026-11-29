"""Append local review materials to a registered run and independently read every retained object."""
from research_memo import append_record
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_name_source_screen import D,BASE,read,save,file_sha,Client
from readback_produce_state import verify

def source_report(w):
    r=read(w/'conclusion.json');c=r['candidate'];v=read(w/'screen-validation.json')
    msg=f"""# 哪个注意力头从植物属名向回答位置写入信息？

同一份已通过行为门的 Qwen3-14B 发现原题共 {r['n']} 道。逐题复算首 token、末层门、值、乘积、注意力后的残差和最终残差，{r['exact']}/{r['n']} 全部逐位一致。依据只换属名或只换种加词的天然对照，冻结了 B{c['block']}/H{c['head']} 及 B39 的八单元组 {', '.join(map(str,c['units']))}。

对提问末位置、每个头和来源区域 S，计算 zₛ=Σⱼ∈ₛ pⱼVⱼ。头输出矩阵的对应列把这 128 个通道写回残差。两题之间这部分写入距离为 ‖Wₒ(zₛ₁−zₛ₂)‖₂。来源包括属名、种加词和名字之后第一个 token。对所有 40×40 个头，先按每一组四个实存名称平均。对属名来源，比较换属与换种加词，也比较种加词来源在两种替换下的变化。以两种问法中较弱的优势排序。发现组最靠前的头在两种问法换属时的属名写入距离为 {c['base'][0]:.2f}、{c['base'][1]:.2f}，减去三种对照中的最大值后为 {c['score'][0]:.2f}、{c['score'][1]:.2f}。该排名反映自然运行的距离，尚未测量改变该头会让什么颜色上升。

筛选末层 MLP 时，以本题真实答色和换属后真实答色的首词组 logit 分差 F 为目标。用 Aᵢ·∂F/∂Aᵢ 排序，导数包含最后 RMSNorm。两问法中分别有 {c['contrast_families'][0]}、{c['contrast_families'][1]} 个家族出现了有效异色回答，先对家族内平均。全体有定义的逐题单元归因共 {v['attributions']:,} 个。同答情形保留原题，归因显示无。冻结的八个单元分别在两种问法中都有正的平均归因。模型答错花色的题也保留在这个关于选词的比较中。

复核 {v['channels']:,} 个来源通道值与 {v['mass_values']:,} 个注意力概率。前者是用原生 Q、K 和 V 在 float32 分源重算的值，BF16 原生前向另行逐题核对。竞争资料行的 B28/H21 与这次无资料学名的 B28/H{c['head']} 分属不同任务。H{c['head']} 的排名可能依赖头的写入尺度、名字相对位置或后缀转送。归因也可能反映末层对常见色词的读出。尚不能把单元等同于某个植物属或某种颜色，或把头和单元画成已证因果边。

下一项在第三批冻结的新属和新句式中检验实际选词方向、分源替换、等残差剂量的原位对照和原生恢复，并在同一受扰背景下分别恢复 G、U 及乘积。完整生成和模型偏好的行为门独立于参照色准确率。保留无变化、等幅不合格、恢复不精确和方向相反的所有记录。

运行 {r['run']}。父运行 {r['parent']}。完整颜色关系、样本和反例见上一轮系统总结。
"""
    (w/'source-report.md').write_text(msg+'\n[逐题 3D](genus-source-3d.html)\n',encoding='utf8')
    (D/'属名选词的头与单元.md').write_text(msg+f'\n[逐题 3D](../../routine-work/{w.name}/genus-source-3d.html)\n',encoding='utf8')

def archive(w,folder,extras,tools):
    client=Client(token_file=sys.argv[3]);r=read(w/'conclusion.json');rid=r['run'];a=client.request('/runs/'+rid+'/receipt?verify=true')
    assert a['readback_verified'] and not a['missing_core_roles']
    spec=read(w/'archive-files.json')
    for name in tools:
        shutil.copyfile(ROOT/'tests/gpt5'/name,w/name);extras[name]='reproducibility'
    spec['files']+= [dict(path=n,role=k,retention='important') for n,k in extras.items()]
    expected={f['path']:file_sha(w/f['path']) for f in spec['files'] if f['retention']!='scratch'};save(w/'review-manifest.json',spec)
    if expected!={x['name']:x['sha256'] for x in a['artifacts']}:
        client.submit(rid,w/'review-manifest.json','completed','保留原题、自然与干预证据等级、缺场原因和回放核验。',a['manifest_sha256'])
    a=client.request('/runs/'+rid+'/receipt?verify=true')
    assert a['readback_verified'] and not a['missing_core_roles'] and expected=={x['name']:x['sha256'] for x in a['artifacts']}
    cp=folder/'readback.json';done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(verify,client,w,x):x for x in a['artifacts'] if done.get(x['name'])!=x['sha256']}
        for fut in as_completed(futures):
            x=futures[fut];done[x['name']]=fut.result();save(cp,done);print(len(done),'/',len(expected),x['name'],flush=True)
    assert done==expected
    proto=read(w/'protocol.json');lookup=client.request('/runs?'+urlencode(dict(method=proto['analysis']['method_version'],limit=20)));record=next(it for it in lookup['items'] if it['id']==rid)
    duplicate=next(it for it in client.preflight(proto)['matches'] if it['run_id']==rid)
    ack=dict(run=rid,receipt=a['receipt_sha256'],artifacts=len(done),review=a['evidence_status'],missing=a['missing_core_roles'],reason=record['reason'],duplicate=duplicate,work=w.relative_to(ROOT).as_posix());save(folder/'closeout.json',ack)
    return ack

def memo(phase,title,body,ack):
    date=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M');section=f"\n\n## Phase {phase}: {title} [{date}]\n\n"+body+f"\n\n正式运行 {ack['run']}，{ack['artifacts']} 件逐件读回，缺件 {len(ack['missing'])}，科学状态 {ack['review']}。回执 {ack['receipt']}。\n"
    append_record(section, ack['receipt'])
if __name__=='__main__':
    w=Path(sys.argv[2]).resolve(strict=True)
    if sys.argv[1]=='report':source_report(w)
    elif sys.argv[1]=='archive':
        assert not read(w/'screen-browser.json')['errors']
        archive(w,D,{'genus-source-3d.html':'derived','screen-validation.json':'reproducibility','screen-browser.json':'reproducibility','source-report.md':'derived'},['flower_name_screen_view.py','flower_name_screen_view.html','test_flower_name_screen.cjs'])
    elif sys.argv[1]=='memo':
        assert (BASE/'closeout.json').is_file()
        msg=(w/'source-report.md').read_text(encoding='utf8').split('\n',1)[1].split('[逐题 3D]')[0]
        for n in ('screen-browser-tmp','tmp'):
            f=w/n
            if f.is_dir() and f.resolve().parent==w and not any(f.iterdir()):f.rmdir()
        memo(3151,'真实属名引起的答词变化：全头分源写入和末层梯度发现',msg+f"\n运行 flower_name_source_screen.py freeze / collect，复核 flower_name_screen_view.py、test_flower_name_screen.cjs、close_flower_name_path.py。仅移除本次确为空的临时目录。\n\n[逐题三维](../../../{(w/'genus-source-3d.html').relative_to(ROOT).as_posix()})",read(D/'closeout.json'))
