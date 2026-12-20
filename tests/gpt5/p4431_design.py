"""P4431: independent domains and template families, fixed role and order controls."""
import sys, json, itertools, collections, shutil, math
from pathlib import Path
from tokenizers import Tokenizer
import p4429_prepare as prep
from p4429_prepare import ROOT, HERE, read, file_sha, digest, save, check_write
D=HERE/'result/p4431'
MODELS=dict(glm='glm4-9b-chat-hf',q4='qwen3-4b',q14='Qwen3-14B')
C='红黄绿黑'
# Entity name and two visible parts. Permanent names, separate from movable tags.
DOMAINS=[
'茶具|茶杯/杯壁/杯把 茶盘/盘面/边沿 咖啡壶/壶嘴/壶柄 茶罐/罐身/罐盖 茶碗/碗沿/碗底 茶匙/匙柄/匙头 茶筒/筒盖/筒身 茶夹/夹柄/夹头 茶滤/滤网/外圈 奶壶/握把/壶口 糖罐/盖子/底座 保温杯/杯盖/杯身',
'服饰|夹克/袖子/衣领 风衣/腰带/纽扣 皮鞋/鞋带/鞋跟 手套/掌心/手腕 鸭舌帽/帽顶/帽檐 连衣裙/裙边/腰带 围巾/流苏/条纹 马甲/前襟/后背 雨衣/袖口/帽子 背心/肩带/下摆 靴子/靴筒/鞋底 卫衣/抽绳/口袋',
'家具|餐桌/桌板/支架 木椅/坐垫/靠背 茶几/台面/桌脚 鞋柜/抽屉/把手 橱柜/柜体/柜门 课桌/桌斗/桌面 摇椅/扶手/底架 衣架/挂钩/横杆 床头柜/顶板/面板 梳妆台/镜框/台面 木凳/凳面/凳腿 躺椅/头枕/脚踏',
'交通|公交车/车门/车顶 地铁车厢/座椅/扶手 货车/驾驶室/货箱 摩托车/油箱/坐垫 帆船/船帆/船壳 客机/机尾/机头 直升机/旋翼/机身 滑板车/车把/踏板 电车/车窗/车轮 三轮车/后斗/车架 游艇/船舱/甲板 房车/天窗/车门',
'乐器|吉他/琴身/琴颈 钢琴/琴盖/琴键 小提琴/琴头/琴弓 古筝/琴码/面板 架子鼓/鼓面/鼓架 竖琴/琴柱/底座 笛子/笛头/笛身 萨克斯/弯管/喇叭口 手风琴/风箱/键盘 琵琶/琴轴/琴身 口琴/盖板/琴格 铜锣/锣面/挂绳',
'运动|网球拍/拍框/握把 乒乓球拍/胶皮/拍柄 羽毛球/羽毛/球头 篮球架/篮板/篮筐 足球门/立柱/球网 棒球帽/帽身/帽檐 滑雪板/板面/固定器 滑板/板底/轮子 跳绳/绳子/手柄 哑铃/握杆/配重 冰鞋/鞋面/冰刀 球衣/号码/袖边',
'工具|锤子/锤头/锤柄 钳子/钳口/手柄 螺丝刀/刀杆/握把 锯子/锯片/把手 铁锹/铲头/木柄 水平尺/外壳/气泡管 卷尺/尺带/外壳 电钻/钻头/机身 刷子/刷毛/刷柄 砂轮机/砂轮/护罩 刨子/刨刀/底板 扳手/开口/握柄',
'花卉|玫瑰/花瓣/花茎 莲花/莲蓬/花瓣 向日葵/花盘/叶片 菊花/花芯/花瓣 郁金香/花朵/叶子 水仙/花冠/花梗 兰花/花苞/根部 百合/花药/花被 桃花/花蕊/枝条 牡丹/花瓣/叶片 梅花/花萼/花蕊 玉兰/花苞/枝干',
'建筑|城堡/塔楼/城墙 木屋/房顶/门廊 亭子/屋檐/立柱 高塔/塔尖/塔基 桥梁/桥面/栏杆 小楼/阳台/外墙 车站/站台/顶棚 剧院/舞台/帷幕 宫殿/大门/台阶 教堂/钟楼/圆顶 温室/窗框/支架 凉廊/廊柱/栏板',
'家电|冰箱/箱门/拉手 洗衣机/滚筒/面板 电视机/边框/底座 电扇/叶片/网罩 烤箱/旋钮/把手 电饭锅/锅盖/内胆 加湿器/水箱/喷嘴 吸尘器/吸头/软管 空调/出风口/外壳 音箱/网布/箱体 微波炉/门板/转盘 电熨斗/底板/握把',
'动物|鹦鹉/翅膀/鸟嘴 小狗/尾巴/耳朵 兔子/眼睛/爪子 蝴蝶/触角/翅膀 斑马/鬃毛/条纹 长颈鹿/脖子/斑点 金鱼/鱼鳍/鱼尾 大象/鼻子/耳朵 老虎/胡须/尾巴 蜗牛/外壳/触角 公鸡/鸡冠/羽毛 乌龟/背甲/四肢',
'日用品|牙刷/刷头/刷柄 雨靴/靴面/鞋底 闹钟/指针/表盘 台灯/灯罩/灯座 水壶/壶盖/壶身 花瓶/瓶口/瓶底 眼镜/镜片/镜腿 钱包/拉链/内衬 手表/表带/表盘 纸箱/封条/箱体 相框/背板/边框 背包/肩带/底部']
PREFIX=[
'图中的{e}，{p}是「{x}」色，{q}是「{y}」色。',
'给{e}配色。{p}涂成「{x}」色，{q}涂成「{y}」色。',
'这幅画中，{e}的{p}为「{x}」色，{q}为「{y}」色。',
'设计图上的{e}有两处配色，{p}用「{x}」色，{q}用「{y}」色。',
'请看{e}的配色单。{p}对应「{x}」色，{q}对应「{y}」色。',
'这张{e}的插图里，先看{p}，颜色是「{x}」。再看{q}，颜色是「{y}」。']
CHANGE=['只把{p}改成「{c}」色，另一处不变。','后来将{p}改涂为「{c}」色，其他地方不变。','现在只给{p}换成「{c}」色。','改稿时只将{p}换成「{c}」色。','配色单更新，仅{p}换成「{c}」色。','只重画{p}，改为「{c}」色。']
ASK=['现在{p}的颜色是「','最终，{p}涂的是「','画中{p}的颜色是「','最后{p}用的是「','按最新配色单，{p}为「','那么{p}是什么颜色？答：「']
PAIRS=['红黄','黄绿','绿黑','黑红']
def entities():
    for g,row in enumerate(DOMAINS):
        name,items=row.split('|')
        assert len(items.split())==12
        for i,item in enumerate(items.split()):
            e,p,q=item.split('/')
            assert p not in q and q not in p
            yield g,i,e,p,q
def split(g):return 'disc' if g<4 else 'confirm' if g<7 else 'lock'
def natural(pilot):
    for g,i,e,p,q in entities():
        if (g<4 and i<3)!=pilot:continue
        for f,k,o in itertools.product([0,1,2,3] if g<7 else [0,1,4,5],range(4),range(2)):
            a,c=PAIRS[k]
            u,v=(q,p) if o else (p,q)
            base=PREFIX[f].format(e=e,p=u,q=v,x=a,y=a)
            key=f'n{g:02}{i:02}{f}{k}{o}'
            for op,part in enumerate(['',p,q]):
                ctx=base+(CHANGE[f].format(p=part,c=c) if part else '')
                for r,asked in enumerate((p,q)):
                    yield dict(case_id=f'{key}-{op}{r}',family_id=key,split=split(g),g=g,i=i,e=e,
                        parts=[p,q],frame=f,k=k,order=o,op=op,role=r,old=a,new=c,base=base,context=ctx,
                        text=ctx+ASK[f].format(p=asked),answer=c if op==r+1 else a)
def tokenize(model,rows):
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    assert all(len(enc(c))==1 for c in C)
    ids=[enc(c)[0] for c in C]
    for r in rows:
        t=tok.encode(r['text'],add_special_tokens=False)
        assert tok.decode(t.ids)==r['text']
        assert all(tok.decode(t.ids+[ci])==r['text']+c for ci,c in zip(ids,C))
        pre=enc(r['base']);ctx=enc(r['context'])
        assert t.ids[:len(pre)]==pre and t.ids[:len(ctx)]==ctx,r['text']
        s=[j for j,token in enumerate(pre) if token in ids]
        assert len(s)>=2
        def at(p):
            a=r['base'].index(p)+len(p)-1
            return max(j for j,(u,v) in enumerate(t.offsets) if u<=a<v)
        r.update(ids=t.ids,pos=[*sorted(at(p) for p in r['parts'][:2]),*s[:2],len(pre)-1,len(ctx)-1,len(t.ids)-1])
    return ids
def test():
    assert len(set(e for _,_,e,_,_ in entities()))==144
    x=list(natural(True))+list(natural(False))
    assert len(x)==27648 and len({r['text'] for r in x})==27648
    assert all([r['answer'] for r in x[j:j+6]]==[x[j]['old']]*2+[x[j]['new']]+[x[j]['old']]*2+[x[j]['new']] for j in range(0,len(x),6))
    print('truth table OK',len(x),collections.Counter(r['split'] for r in x))

def freeze(code,stage,ver):
    model=MODELS[code];tag=code+'_'+stage+ver
    prep.OUT=D
    check_write(D,2**30)
    snap=D/(model+'.json')
    if not snap.exists():shutil.copyfile(HERE/'result/p4429'/(model+'.json'),snap)
    assert file_sha(snap)==file_sha(HERE/'result/p4429'/(model+'.json'))
    par={};extra=[]
    if stage!='pilot':
        source=read(D/(code+'_pilot_parent.json'))
        folder=D.parent/'routine-work'/source['name']
        rc=read(folder/'server-receipt.json')
        assert rc['readback_verified'] and rc['archive_state']=='server_verified'
        assert next(a['sha256'] for a in rc['artifacts'] if a['name']=='conclusion.json')==file_sha(folder/'conclusion.json')
        prior=read(folder/'conclusion.json')
        assert prior['model']==model and prior['anchor_pass'] and prior['stage']=='pilot'
        par=dict(parent=rc['run_id'],frame_pass=[j for j in range(4) if prior['metrics']['frame'+str(j)]['rate']>=.8])
    if stage in ('pilot','grid'):
        cases=list(natural(stage=='pilot'))
        assert len(cases)==(2304 if stage=='pilot' else 25344)
        script='p4431_natural.py'
        title='同色双向更新与无操作六问'
        hyp='原模型根据指令更新指定部位，同时保留未指明部位。'
        criteria='All four answers correct, strict unique top of four. Discovery J4 >=.80 per frame. Below: errors only. Also all six, conditional, top1, D=(m11-m12-m21+m22)/2. Controls full causal vs trie on 48 rows: relative final state error <.03, max four logit error <=.75, winner agreement >=.97. Failed anchors disallow inference.'
        exposure='Discovery only, first three objects of each of four discovery domains.' if stage=='pilot' else 'Nonpilot rows. 36 additional discovery objects, 36 confirmation, 60 heldout in five new domains, two new frames. No tuning on holdout.'
        boundary='trie BF16 unnormalized residuals at seven sites x 48 anchors, all rows final residual and four scores, true top1 and logsumexp'
        principle='同一事实前缀，两种编辑和不编辑，每种分叉问两个部位。按单个前缀树批量计算，位置按树深度。'
    else:
        from p4431_extra import spec
        cases,script,title,hyp,criteria,exposure,boundary,principle,extras=spec(code,stage,par)
        extra=[file_sha(HERE/'p4431_extra.py')];par.update(extras)
    assert len({r['case_id'] for r in cases})==len(cases)
    ci=tokenize(model,cases)
    cfg=dict(stage=stage,colors=C,color_ids=ci,seed=4431,method=criteria,
          budget='single GPU sequential BF16, full phase estimated <2h, limit 3h',selection=par)
    q=dict(snapshot=read(snap),cases=cases,design=cfg)
    print('prepared',tag,len(cases),max(len(r['ids']) for r in cases),flush=True)
    prep.prepare(tag,script,model,q,[],'P4431 '+stage+' '+title+' '+model,principle,hyp,
        '位置和词面匹配、全局调分、任务歧义、数值和分词差异、分布式冗余。',criteria,
        'same-colour-role-update-v1',4431,dict(layers=list(range(37 if code=='q4' else 41)),
        readouts=['query_end','shared_prefix'],boundary=boundary),exposure,'CUDA BF16 causal SDPA',dependencies=[file_sha(Path(__file__)),*extra])
if __name__=='__main__':
    if sys.argv[1]=='selftest':test()
    else:freeze(*sys.argv[1:])

