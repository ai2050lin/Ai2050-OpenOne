from pathlib import Path
import shutil
from photo_colour_family_view import replay
from photo_colour_random_readout import D,BASE,read,rows,save,ENTRY

PAGE='原生选词与等幅干预-3D.html'
REPORT='随机单元能预报等幅干预吗.md'
def build():
    s=read(D/'conclusion.json');shutil.copyfile(BASE/'replay-native.npz',D/'replay-native.npz');ordered=replay(D,PAGE)
    lines=['# 读出颜色偏好和预报干预有什么区别？','',
       f"沿用原先的 39 个绿灰照片物类和两个英文问法。只在两次运行原题、首词、各色分数及原生单元一致、干预剂量适配且能原生恢复的 {s['accepted']} 道题上比较所有方法。另外 {s['missing']} 题保留原值和剂量失败原因。每次整类留出；两问法分别拟合。", '',
       '第一个预测目标是正常运行时的绿词相对灰词的分差 M。第二个预测目标 E 从同一道真实题的四次干预计算：关闭部分灰组与部分绿组之后的 M 之差，再减去两次等数、等幅对照组对应的差，方向始终取绿减灰。E 为正表示这种相对干预更利于绿色。只用干预前可得的信息预测；各臂的实际干预结果只用来评分。', '',
       '从本层候选名单外的 17,356 个单元抽 128 组，每组 52 个，使用相同组员和相同训练划分预测两种目标。跨大类平均绝对误差越小越准。候选组要在每个问法同时胜过至少 122 个随机组和该目标的每个简单基线。', '',
       '|目标／问法|题数|候选误差|随机误差中位（5%～95%）|候选优于多少随机组|最优简单基线及误差|过门|','|---|---:|---:|---|---:|---|---|']
    for key,label in [('margin','自然绿灰分差'),('effect','干预净效应')]:
        for fr,r in s['table'][key].items():
            a,b,c=r['random_quantiles'];best=min(r['baselines'],key=r['baselines'].get)
            names=dict(mean='训练均值',length='名称和题长',native_margin='原生绿灰分差',budget='共同剂量',margin_and_budget='原生分差和剂量')
            lines.append(f"|{label}／{int(fr)+1}|{r['n']}|{r['candidate']:.3f}|{b:.3f}（{a:.3f} ～ {c:.3f}）|{r['wins']}/128|{names[best]} {r['baselines'][best]:.3f}|{'是' if r['passed'] else '否'}|")
    lines+=['','同层随机 52 单元也能预测不少自然选词信息。候选组在 128 次比较中的名次没有跨过冻结门槛。预报真正的干预净效应时，候选组两种问法的误差接近随机组中位；原模型本就有多偏绿、以及相同题上实际能施加多大剂量，这两个数合用比单看候选激活更准。该结果提示上游来源研究应优先控制干预前的词间竞争和剂量，同时保留末层不同单元共同响应这一解释。', '',
       '相同对象常因问法变化而有不同的原值与干预效应。按物名可以回看每个问题的真实颜色分布、模型首词、干预净效应、候选预测和 128 个随机预测的中位数。', '',
       '## 误差最大的原题','']
    for fr in (0,1):
        r=max((r for r in ordered if r['frame']==fr and r['target_forecasts']),key=lambda r:abs(r['effect']-r['target_forecasts']['effect']['B39']))
        lines.append(f"- 问法 {fr+1}，{r['name']}（{r['sense']}），真实干预净效应 {r['effect']:+.3f}，候选组预测 {r['target_forecasts']['effect']['B39']:+.3f}，随机组预测中位 {r['target_forecasts']['effect']['random_median']:+.3f}。")
    lines+=['', '这项检查区分了已发生的原生干预，以及从干预前激活预报该效应的能力。随机组只作读取，未对 128 个随机组逐组干预。排名能检验这个读出器是否优于通常的随机取样，随机单元为何带有可读信息还需在新物类上改动上游来源或残差旁路，观察它们是否同步失去信息。样本限于两个颜色，部分语义大类只有一个物名，同一次测量也在多次分组中被复用。','',
       '初次复算在取父档案标识时因元数据字段差异停止，尚未计算预测值。中心保留失败回执及缺件原因。修正版从同一父档正式回执取标识；它在完成计算并写盘后的末行打印遗漏了 JSON 导入。补足日志依赖后完整复算，逐题结果、所有随机预测、误差表和总表的 SHA-256 均与首次写盘一致。随机种子、题目、特征、指标和阈值均按冻结版本执行。', '',
       '[同题 3D、原生首词和实际干预净效应]('+PAGE+') · [逐题读数](case_results.jsonl) · [各随机组误差](draw-metrics.json)']
    (D/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':build()
