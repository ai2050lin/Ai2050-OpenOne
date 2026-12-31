"""Parallel authored color prompts. No candidate answer strings in the probes."""
from p4766_sources import *
prior=R;R=P/'p4767';release=base/'p4767'
UNITS=[4790,5099];LANG=['EN','ZH','ES']
names="""a banana|香蕉|un plátano
a lemon|柠檬|un limón
a ripe tomato|成熟番茄|un tomate maduro
a strawberry|草莓|una fresa
a ripe orange|成熟橙子|una naranja madura
a watermelon|西瓜|una sandía
a blueberry|蓝莓|un arándano
a grape|葡萄|una uva
an apple|苹果|una manzana
a pear|梨|una pera
a peach|桃子|un melocotón
a pineapple|菠萝|una piña
a kiwi|猕猴桃|un kiwi
a lime|青柠|una lima
a raspberry|树莓|una frambuesa
a cherry|樱桃|una cereza
a carrot|胡萝卜|una zanahoria
a cucumber|黄瓜|un pepino
broccoli|西兰花|el brócoli
spinach|菠菜|la espinaca
an eggplant|茄子|una berenjena
a pumpkin|南瓜|una calabaza
a radish|萝卜|un rábano
a potato|土豆|una patata
an onion|洋葱|una cebolla
a beet|甜菜根|una remolacha
a pea|豌豆|un guisante
corn|玉米|el maíz
lettuce|生菜|la lechuga
celery|芹菜|el apio
cauliflower|花椰菜|la coliflor
a mushroom|蘑菇|una seta
milk|牛奶|la leche
butter|黄油|la mantequilla
sugar|砂糖|el azúcar
salt|食盐|la sal
honey|蜂蜜|la miel
coffee|咖啡|el café
tea|茶水|el té
chocolate|巧克力|el chocolate
mustard|芥末酱|la mostaza
bread|面包|el pan
rice|大米|el arroz
flour|面粉|la harina
cheese|奶酪|el queso
an egg yolk|蛋黄|una yema de huevo
cinnamon|肉桂|la canela
caramel|焦糖|el caramelo
a tiger|老虎|un tigre
a panda|熊猫|un panda
a zebra|斑马|una cebra
an elephant|大象|un elefante
a giraffe|长颈鹿|una jirafa
a polar bear|北极熊|un oso polar
a fox|狐狸|un zorro
a frog|青蛙|una rana
a dolphin|海豚|un delfín
a flamingo|火烈鸟|un flamenco
a raven|渡鸦|un cuervo
a swan|天鹅|un cisne
a penguin|企鹅|un pingüino
a peacock|孔雀|un pavo real
a ladybug|瓢虫|una mariquita
a bee|蜜蜂|una abeja
snow|雪|la nieve
charcoal|木炭|el carbón vegetal
grass|草坪|la hierba
the sky|天空|el cielo
the sea|大海|el mar
sand|沙子|la arena
mud|泥土|el barro
a cloud|云朵|una nube
a tree trunk|树干|un tronco
a sunflower|向日葵|un girasol
a rose|玫瑰|una rosa
lavender|薰衣草|la lavanda
a tulip|郁金香|un tulipán
a daisy|雏菊|una margarita
moss|苔藓|el musgo
bamboo|竹子|el bambú
gold|黄金|el oro
silver|银|la plata
copper|铜|el cobre
iron|铁|el hierro
rust|铁锈|el óxido
a ruby|红宝石|un rubí
an emerald|祖母绿|una esmeralda
a sapphire|蓝宝石|un zafiro
an amethyst|紫水晶|una amatista
a pearl|珍珠|una perla
marble|大理石|el mármol
clay|黏土|la arcilla
granite|花岗岩|el granito
chalk|粉笔|la tiza
cotton|棉花|el algodón
wool|羊毛|la lana
a school bus|校车|un autobús escolar
a taxi|出租车|un taxi
a fire engine|消防车|un camión de bomberos
an ambulance|救护车|una ambulancia
a stop sign|停车标志|una señal de alto
a traffic cone|交通锥|un cono de tráfico
a bicycle|自行车|una bicicleta
a boat|小船|un barco
a tennis ball|网球|una pelota de tenis
a basketball|篮球|un balón de baloncesto
a baseball|棒球|una pelota de béisbol
a football|足球|un balón de fútbol
a tire|轮胎|un neumático
a brick|砖块|un ladrillo
a pencil|铅笔|un lápiz
an eraser|橡皮擦|una goma de borrar
a shirt|衬衫|una camisa
a dress|连衣裙|un vestido
a hat|帽子|un sombrero
a scarf|围巾|una bufanda
a shoe|鞋子|un zapato
a suitcase|行李箱|una maleta
a backpack|背包|una mochila
an umbrella|雨伞|un paraguas
a sofa|沙发|un sofá
a chair|椅子|una silla
a desk|书桌|un escritorio
a clock|时钟|un reloj
a plate|盘子|un plato
a candle|蜡烛|una vela
a vase|花瓶|un jarrón
a guitar|吉他|una guitarra"""
forms=[
[["What color is {o}? Answer:","List the colors of {o} in a numbered list. Answer:"],["{o}是什么颜色？回答：","请按编号列出{o}的颜色。回答："],["¿De qué color es {o}? Respuesta:","Enumera los colores de {o} en una lista numerada. Respuesta:"]],
[["Describe the color of {o} in one word. Reply:","Give numbered color examples for {o}. Reply:"],["用一个词描述{o}的颜色。答：","分条编号举例说明{o}的颜色。答："],["Describe el color de {o} en una palabra. Responde:","Da ejemplos numerados de colores de {o}. Responde:"]]]
def prepare():
    check_write(R,6<<30);R.mkdir(exist_ok=True)
    tag='llama';m=MODELS[tag];d=read(prior/'llama.json')
    ctrl=[d['ctrl']['31'][d['target']['31'].index(i)] for i in UNITS]
    assert describe(tag)==d['model']
    fp=read(prior/'verified.json');files={}
    for p in [*m.glob('*.safetensors'),m/'config.json',m/'tokenizer.json']:
        f=str(p.relative_to(ROOT));print('check',p.name,flush=True);files[f]=sha(p);assert files[f]==fp[f]
    for f,h in read(prior/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    write(R/'verified.json',files)
    tk=Tokenizer.from_file(str(m/'tokenizer.json'));assert tk.decode([220])==' '
    words=names.splitlines();assert len(words)==128
    rows=[];seq=[];rng=random.Random(4767)
    for a in range(8):
        group=words[a*16:a*16+16];rng.shuffle(group)
        for b,name in enumerate(group):
            discovery=b<8
            for frame in range(1 if discovery else 2):
                for lang,word in enumerate(name.split('|')):
                    for task in (0,1):
                        for nl in (0,1):
                            text=forms[frame][lang][task].format(o=word)+'\n'*nl
                            seq.append(tk.encode(text).ids)
                            rows.append(dict(text=text,concept=a*16+b,word=word,category=a,train=discovery,lang=lang,task=task,nl=nl,frame=frame))
    assert len(set(map(tuple,seq)))==len(seq)==2304
    print(len(seq),max(map(len,seq)),ctrl)
    write(R/'rows.json',rows);write(R/'llama.json',dict(model=d['model'],seq=seq,cols=[[220]],units=UNITS,control=ctrl))
if __name__=='__main__':prepare()
