import json
from pathlib import Path
REPO = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(REPO/'models/hf/qwen3-4b/tokenizer.json'))
PAIRS = [('dog','狗'),('cat','猫'),('bird','鸟'),('fish','鱼'),('horse','马'),('cow','牛'),
('pig','猪'),('lion','狮子'),('wolf','狼'),('bear','熊'),('fox','狐狸'),('snake','蛇'),
('duck','鸭'),('goose','鹅'),('frog','青蛙'),('whale','鲸'),('tree','树'),('flower','花'),
('book','书'),('cup','杯子'),('box','盒子'),('door','门'),('key','钥匙'),('clock','钟'),
('chair','椅子'),('bed','床'),('ship','船'),('train','火车'),('car','汽车'),('moon','月亮'),
('star','星星'),('sun','太阳'),('cloud','云'),('rain','雨'),('snow','雪'),('fire','火'),
('water','水'),('lamp','灯'),('knife','刀'),('spoon','勺'),('plate','盘子'),('shell','贝壳'),
('crown','王冠'),('sword','剑'),('drum','鼓'),('bell','钟'),('flag','旗'),('map','地图'),
('rope','绳子'),('nail','钉子'),('wheel','轮子'),('pipe','管子'),('brick','砖'),('stone','石头'),
('leaf','叶子'),('root','根'),('seed','种子'),('branch','树枝'),('wave','波浪'),('storm','风暴'),
('cave','洞穴'),('hill','小山'),('field','田野'),('forest','森林'),('island','岛屿'),('beach','海滩'),
('ocean','海洋'),('valley','山谷'),('trail','小路'),('fence','栅栏'),('gate','大门'),('wall','墙'),
('roof','屋顶'),('floor','地板'),('stairs','楼梯'),('window','窗户'),('mirror','镜子'),('towel','毛巾'),
('pillow','枕头'),('blanket','毯子'),('sheet','床单'),('shirt','衬衫'),('shoe','鞋'),('boot','靴子'),
('hat','帽子'),('glove','手套'),('scarf','围巾'),('ring','戒指'),('necklace','项链'),('wallet','钱包'),
('purse','钱包'),('basket','筐'),('jar','罐子'),('kettle','水壶'),('pot','锅'),('pan','平底锅'),
('oven','烤箱'),('stove','炉子'),('fridge','冰箱'),('shelf','架子')]
out=[]
for en,zh in PAIRS:
    e1=len(tok.encode(' '+en).ids); z1=len(tok.encode(zh).ids)
    out.append((en,zh,e1,z1,e1==1 and z1==1))
good=[o for o in out if o[4]]
print(json.dumps(dict(total=len(PAIRS),good=len(good),
  good_list=[f'{a}/{b}' for a,b,_,_,_ in good],
  bad=[f'{a}/{b}(en{c},zh{d})' for a,b,c,d,ok in out if not ok]),ensure_ascii=False))
