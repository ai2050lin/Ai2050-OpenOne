"""Draw a literature and project evidence index. Does not run or fit a model."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from deploy.storage_policy import check_write

out = Path(__file__).resolve().parent / 'result/p4681'
check_write(out, 4 << 20)
out.mkdir(exist_ok=True)
im = Image.new('RGB', (1540, 932), '#fafbfa')
draw = ImageDraw.Draw(im)
navy,gray,green,rust = '#152f44','#445d71','#006d65','#a4451e'
def txt(x,y,s,size=28,color=navy,bold=False,right=1515):
    face='msyhbd' if bold else 'msyh'
    font=ImageFont.truetype(f'C:/Windows/Fonts/{face}.ttc',size)
    assert x+draw.textlength(s,font=font)<right, s
    draw.text((x,y),s,fill=color,font=font,anchor='lt')
txt(50,42,'外层是雪，内芯是烟灰。换个说法，模型如何继续答对？',43,navy,True)
txt(50,118,'从结果回溯贡献，再从输入预测新句。每行都是待连接的证据，层段允许重叠。',28,gray)
for x,t in [(54,'回溯顺序'),(398,'已有证据   ·   Qwen / GLM'),(973,'还要解释什么')]:
    txt(x,202,t,28,green,True)
rows=[
 ('01   颜色竞争','输出端','联合切换后仍被第三色阻挡','84 / 128 条，各 1,152 条','谁抬高黑色、谁压低白色？','谁让灰色或棕色胜出？'),
 ('02   神经元群','B28  ·  固定方向','同一向量作用于同一单元','Qwen 14250 号可响应反号','换内芯后，改变符号的单元','是否真的改变了最终答案？'),
 ('03   状态与读取','hs[28]  ·  固定接收者','只移入换序残差，切换到目标色','361 / 827 条，各 1,152 条','信息变了，还是读取条件变了？','用供体顺序 × 接收者顺序分离'),
 ('04   输入与浅中层','词嵌入至 hs[20]','预测最强第三色，五组特征','26.6% / 30.9%，均低于均值基线','哪些词片和位置先产生差异？','能否提前预报受阻和救援结果？')]
for i,(h,a,b,c,d,e) in enumerate(rows):
    y=259+i*135
    draw.line((50,y-8,1488,y-8),fill='#ccd8da',width=2)
    txt(54,y+17,h,30,navy,True,390)
    txt(54,y+69,a,25,gray,False,390)
    txt(398,y+17,b,29,navy,False,961)
    txt(398,y+69,c,27,green,True,961)
    txt(973,y+17,d,28,rust)
    txt(973,y+69,e,27,gray)
draw.rectangle((0,815,1540,932),fill='#e4efec')
txt(50,840,'外部方法参照    Goodfire  ·  Llama 3.1 8B  ·  每群至多 128 单元',26,navy,True)
txt(50,887,'通过因果检验的提示覆盖率    至少 1 层  10.3%     /     至少 4 层  8.7%     /     至少 12 层  3.3%     ·     与上方任务分母不同',23,gray)
im.save(out/'map.png')
