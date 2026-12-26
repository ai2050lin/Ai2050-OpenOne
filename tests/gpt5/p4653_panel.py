from p4609_panel import *
import numpy as np
from collections import Counter
B=P/'p4653'
source=P/'human_feature_colour_material_v1/questions.jsonl'
colors='black blue brown gray green orange pink purple red white yellow'.split()
lex="""aluminium foil|铝箔|papel de aluminio
concrete|混凝土|hormigón
elephant|大象|elefante
gravel|砾石|grava
rainclouds|雨云|nubes de lluvia
rat|老鼠|rata
seal|海豹|foca
steel|钢铁|acero
stone|石头|piedra
ambulance|救护车|ambulancia
arctic fox|北极狐|zorro ártico
baking soda|小苏打|bicarbonato de sodio
bandage|绷带|venda
baseball|棒球|pelota de béisbol
bone|骨头|hueso
chalk|粉笔|tiza
clouds|云朵|nubes
cottage cheese|茅屋奶酪|requesón
duck|鸭子|pato
egg|鸡蛋|huevo
eraser|橡皮擦|goma de borrar
feta cheese|菲达奶酪|queso feta
flour|面粉|harina
garlic|大蒜|ajo
iceberg|冰山|iceberg
ivory|象牙|marfil
milk|牛奶|leche
paper|纸张|papel
polar bear|北极熊|oso polar
rabbit|兔子|conejo
rice|大米|arroz
sails|船帆|velas de barco
salt|盐|sal
sheep|绵羊|oveja
snow|雪|nieve
snow leopard|雪豹|leopardo de las nieves
snowman|雪人|muñeco de nieve
socks|袜子|calcetines
sugar|糖|azúcar
swan|天鹅|cisne
tooth|牙齿|diente
turnip|芜菁|nabo
yoghurt|酸奶|yogur
ant|蚂蚁|hormiga
bat|蝙蝠|murciélago
beetle|甲虫|escarabajo
camera|照相机|cámara
coal|煤炭|carbón
crow|乌鸦|cuervo
frying pan|煎锅|sartén
penguin|企鹅|pingüino
piano|钢琴|piano
shoes|鞋子|zapatos
suit|西装|traje
apple|苹果|manzana
blood|血液|sangre
brick|砖头|ladrillo
cherry|樱桃|cereza
dragonfly|蜻蜓|libélula
fire engine|消防车|camión de bomberos
fire extinguisher|灭火器|extintor
heart|心脏|corazón
lady bug|瓢虫|mariquita
rose|玫瑰|rosa
ruby|红宝石|rubí
stop sign|停车让行标志|señal de alto
strawberry|草莓|fresa
tomato|番茄|tomate
tulip|郁金香|tulipán
watermelon|西瓜|sandía
aubergine|茄子|berenjena
grape|葡萄|uva
lavender|薰衣草|lavanda
plum|李子|ciruela
banana|香蕉|plátano
bee|蜜蜂|abeja
butter|黄油|mantequilla
cheese|奶酪|queso
chick|小鸡|pollito
corn|玉米|maíz
daffodil|水仙花|narciso
dandelion|蒲公英|diente de león
duckling|小鸭子|patito
egg yolk|蛋黄|yema de huevo
excavator|挖掘机|excavadora
honey|蜂蜜|miel
lemon|柠檬|limón
parakeet|长尾小鹦鹉|periquito
pasta|意大利面|pasta
pencil|铅笔|lápiz
pineapple|菠萝|piña
school bus|校车|autobús escolar
scrambled eggs|炒蛋|huevos revueltos
sun|太阳|sol
sunflower|向日葵|girasol
taxi|出租车|taxi
tennis ball|网球|pelota de tenis
urine|尿液|orina
basil|罗勒|albahaca
broccoli|西兰花|brócoli
cucumber|黄瓜|pepino
frog|青蛙|rana
grass|草|hierba
guacamole|鳄梨酱|guacamole
ivy|常春藤|hiedra
leaf|树叶|hoja
lettuce|生菜|lechuga
lime|青柠|lima
locust|蝗虫|langosta migratoria
matcha|抹茶|té matcha
moss|苔藓|musgo
parsley|欧芹|perejil
pea|豌豆|guisante
pine tree|松树|pino
plants|植物|plantas
rainforest|雨林|selva tropical
seaweed|海藻|algas marinas
snake|蛇|serpiente
spinach|菠菜|espinaca
turtle|乌龟|tortuga
basketball|篮球|balón de baloncesto
carrot|胡萝卜|zanahoria
mandarin|柑|mandarina
pumpkin|南瓜|calabaza
tiger|老虎|tigre
jeans|牛仔裤|vaqueros
ocean|海洋|océano
sky|天空|cielo
cardboard|硬纸板|cartón
chair|椅子|silla
chocolate|巧克力|chocolate
chopsticks|筷子|palillos
cigar|雪茄|puro
cinnamon|肉桂|canela
cocoa|可可|cacao
coconut|椰子|coco
desk|书桌|escritorio
dog|狗|perro
donkey|驴|burro
flowerpot|花盆|maceta
fox|狐狸|zorro
guitar|吉他|guitarra
horse|马|caballo
monkey|猴子|mono
potato|土豆|patata
soil|土壤|tierra
sparrow|麻雀|gorrión
table|桌子|mesa
violin|小提琴|violín
wardrobe|衣柜|armario
wood|木材|madera
cherry blossoms|樱花|flores de cerezo
flamingo|火烈鸟|flamenco
pig|猪|cerdo
salmon meat|三文鱼肉|carne de salmón"""
def encode(tok,pre,n,post):
    text=pre+n+post
    out=tok.encode(text)
    ix=[j for j,(l,h)in enumerate(out.offsets) if l<len(pre)+len(n)and h>len(pre)]
    lo,hi=min(ix),max(ix)+1
    assert tok.decode(out.ids[lo:hi])==n,(text,tok.decode(out.ids[lo:hi]))
    return dict(text=text,start=lo,end=hi,ids=out.ids)
def prepare():
    check_write(B,6<<30)
    assert not (B/'seal.json').exists()
    assert sha(source)=='bd3341e2d7891c394dd7e3e3509a59f6545337e1b76de7dd65a365c47f7ce497'
    data={v['noun']:v for v in map(json.loads,source.read_text('utf8').splitlines())}
    rows=[]
    for line in lex.splitlines():
        names=line.split('|')
        if len(set(names))<3 or any(c in line for c in '红黄绿蓝黑白青紫橙灰粉')or names[0] in ['rose','turnip']:continue
        v=data[names[0]]
        y,=set(r['label']for r in v['refs'])
        rows.append(dict(names=names,gold=colors.index(y),refs=v['refs']))
    print(len(rows),Counter(r['gold']for r in rows),flush=True)
    write(B/'items.json',rows)
    files=[source,B/'items.json',B/'protocol.md',Path(__file__)]
    for tag,root in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(root/'tokenizer.json'))
        panel=[encode(tok,pre,n,post) for r in rows+[dict(names=['object'])] for n in r['names'] for pre,post in [('Object:\n','\nThe typical color is'),('Item:\n','\nIts usual color is')]]
        print(tag,len(panel),max(len(r['ids'])for r in panel),flush=True)
        write(B/(tag+'.json'),panel)
        files.extend([R/(tag+'.json'),B/(tag+'.json')])
    assert sha(P/'p4652/final.json')=='9919df523d6dac62d845c30b4d430e88ee88a0ee03cf34ba6845986b5cc5046f'
    seq={k:h for k,h in read(P/'p4652/seal.json').items()if 'models' in k}
    assert len([k for k in seq if 'model-'in k])==12
    for k,h in seq.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h
    for x in files+[P/'p4652/final.json']+[Path(__file__).with_name('p'+k+'.py')for k in ['4612_base','4609_stream','4609_panel','4651_run','4469_cuda']]:seq[str(x.relative_to(ROOT))]=sha(x)
    write(B/'seal.json',seq)
if __name__=='__main__':prepare()
