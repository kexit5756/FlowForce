"""Rebuild the scientific diagrams from archived CSV files on macOS (ReportLab + pdftoppm)."""
import csv, statistics, itertools, math, subprocess, os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
os.chdir(Path(__file__).resolve().parents[1])
for face,name in [('C','STHeiti Light.ttc'),('D','STHeiti Medium.ttc'),('A','Supplemental/Arial.ttf'),('B','Supplemental/Arial Bold.ttf')]:
 fm.registerFont(TTFont(face, '/System/Library/Fonts/'+name))

W,H=1440,690
out=Path('course/runs/plots')
out.mkdir(parents=True,exist_ok=True)
bg='#F8F8F3'; ink='#132E3C'; muted='#496270'; teal='#007F76'; mint='#DAF0E9'; amber='#C14B28'; apr='#FBE7DB'; grid='#CBDBD9'; white='#FFFFFF'; blue='#335FAD'; pale='#E7EFFB'; lime='#9BECD4'
def txt(x,y,s,z=23,col=ink,b=0,align='l',limit=None):
 s=str(s)
 def face(a):return ('B' if b else 'A') if ord(a)<256 or a in 'εθσΔ−' else ('D' if b else 'C')
 runs=[(f,''.join(g)) for f,g in itertools.groupby(s,face)]
 w=sum(fm.stringWidth(t,f,z) for f,t in runs)
 if limit and w>limit:print('width',round(w),limit,s)
 x-={'l':0,'c':w/2,'r':w}[align]
 if x<0 or x+w>W: print('outside',s)
 c.setFillColor(HexColor(col))
 for f,t in runs:
  for a in t:
   if ord(a) not in fm.getFont(f).face.charWidths:print('missing',a)
  c.setFont(f,z);c.drawString(x,H-y,t);x+=fm.stringWidth(t,f,z)
def mid(x,y,s,z=23,col=ink,b=0,limit=None):txt(x,y,s,z,col,b,'c',limit)
def box(x,y,w,h,fill,r=0,stroke=None,sw=1):
 c.setFillColor(HexColor(fill))
 if stroke:c.setStrokeColor(HexColor(stroke));c.setLineWidth(sw)
 c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=bool(stroke))
def line(x,y,X,Y,col=grid,sw=2,dash=None):
 c.setStrokeColor(HexColor(col));c.setLineWidth(sw);c.setDash(dash or []);c.line(x,H-y,X,H-Y);c.setDash([])
def dot(x,y,r,color,outline=None,sw=1):
 c.setFillColor(HexColor(color))
 if outline:c.setStrokeColor(HexColor(outline));c.setLineWidth(sw)
 c.circle(x,H-y,r,fill=1,stroke=bool(outline))
def arr(x,y,X,Y,col=teal,sw=3):
 line(x,y,X,Y,col,sw)
 a=math.atan2(Y-y,X-x)
 for u in (-0.52,0.52):line(X,Y,X-12*math.cos(a+u),Y-12*math.sin(a+u),col,sw)
def start(name,title,blurb):
 global c,stem
 stem=out/name
 c=canvas.Canvas(str(stem)+'.pdf',pagesize=(W,H))
 box(0,0,W,H,white)
 txt(48,73,title,40,ink,1)
 txt(50,121,blurb,24,muted,limit=1335)
 line(49,148,1391,148)
def finish(footer):
 line(48,617,1392,617)
 txt(50,662,footer,21,muted,limit=1340)
 c.showPage();c.save()
 subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','2304',str(stem)+'.pdf',str(stem)],check=True)
def block(x,y,w,v,b,fill=mint,col=teal):
 box(x,y,w,106,fill,9)
 mid(x+w/2,y+43,v,26,col,1,limit=w-12);mid(x+w/2,y+81,b,21,ink,limit=w-12)

start('pipeline','前臂肌电如何生成多区域接触力','图中以纯肌电模型为例。绿色表示条件编码和一步生成，蓝色表示训练时使用的速度监督。')
for x,w,v,b in [(50,223,'肌电窗口 E','8 通道 × 1248 点'),(323,216,'STFT','32 帧 × 64 频点'),(589,320,'① CA-EMGNet','坐标注意力与特征投影'),(960,430,'② 条件流匹配网络','输入为条件 c、带噪力和时间编码')]:
 block(x,183,w,v,b)
 if x!=960:arr(x+w+8,236,x+w+42,236)
txt(50,355,'训练路径',24,blue,1)
txt(50,402,'Z(t) = (1 − t) F + t ε',28,ink,1)
txt(50,445,'目标速度为 ε − F',22,muted)
block(392,339,328,'瞬时速度 v','监督当前位置的变化方向',pale,blue)
block(960,339,430,'③ 区间平均速度 u','通过局部一致性约束学习整段位移',pale,blue)
line(1010,289,1010,314,blue,3);line(1010,314,552,314,blue,3);arr(552,314,552,336,blue)
arr(1175,289,1175,337,blue);arr(730,397,950,397,blue)
mid(840,382,'JVP 停止梯度',20,blue,1)
box(50,491,1340,94,ink,9)
txt(79,548,'推理路径',25,lime,1);txt(255,548,'初始噪声 ε',25,white,1);arr(426,539,483,539,lime)
txt(515,548,'预测力 = ε − u(ε, 1, 0, c)',28,white,1);arr(897,539,951,539,lime)
txt(978,548,'一次前向得到 9 区域 × 32 帧',25,white,1)
finish('根据原论文图 2、式 1 至 6 与公开代码绘制。① 至 ③ 标记关键设计。单边频谱计算后只保留前 64 个频点。')
with open('course/timing.csv') as f: raw=list(csv.DictReader(f))
modes=['emg','emg_angles','emg_3d']
names=['纯肌电','肌电 + 关节角','肌电 + 3D 姿态']
def latency(mode,s,k):
 rows=[r for r in raw if r['model']==mode and int(r['draws'])==s and int(r['steps'])==k]
 return [statistics.median(float(r[key]) for r in rows) for key in ('baseline_ms','cached_ms')]
start('timing','固定同一窗口生成 100 个样本，条件只需编码一次','三套官方 EMA 权重，单样本一步生成。横轴为每组 100 个样本的推理中位耗时，越短越好。')
for i,(co,l) in enumerate([(blue,'原始逐样本推理'),(teal,'复用条件向量')]):
 x=53+i*273;box(x,174,29,15,co);txt(x+40,191,l,22,ink)
txt(1385,191,'加速倍数',22,muted,1,'r')
for tick in [0,100,200,300,400,500]:
 x=282+tick*1.74
 line(x,224,x,554,grid,1)
 mid(x,586,str(tick)+(' ms' if tick==500 else ''),19,muted)
for i,mode in enumerate(modes):
 a,b=latency(mode,100,1);y=266+119*i
 txt(51,y+10,names[i],25,ink,1)
 for j,(v,col) in enumerate([(a,blue),(b,teal)]):
  box(282,y-29+j*36,v*1.74,23,col,3)
  txt(296+v*1.74,y-10+j*36,f'{v:.2f}',22,col,1)
 txt(1385,y+11,f'{a/b:.2f}×',32,ink,1,'r')
finish('本机 CPU 双线程，批量 1，每种配置测量 10 对合成窗口。包含首次编码，不含模型载入和数据读取。原始数据见 timing.csv。')
start('pairs','何时值得复用条件向量？','每格显示原始路径与复用路径的耗时比。大于 1 表示复用更快。S 为采样次数，K 为每个样本的生成步数。')
pairs=[(1,1),(8,1),(1,10),(8,4),(8,10),(100,1)]
for j,(s,k) in enumerate(pairs):
 x=279+j*185
 mid(x+86,213,f'S={s}   K={k}',20,muted,1)
 for i,m in enumerate(modes):
  a,b=latency(m,s,k);v=a/b;y=242+103*i
  if j==0: txt(49,y+54,names[i],25,ink,1)
  fill,col=(apr,amber) if v<1 else ((mint,teal) if v<8 else (('#267E7A',white) if v<15 else (ink,white)))
  box(x,y,174,88,fill,6);mid(x+87,y+55,f'{v:.2f}×',29,col,1)
txt(51,585,'单样本单步没有重复编码可消除。采样次数或步数增加后，编码器的开销只需支付一次。',24,ink)
finish('180 组配对实验逐元素相等，随机数生成器的最终状态也一致。输入为合成信号，本图只衡量计算收益。')
with open('course/samples.csv') as f:samples=list(csv.DictReader(f))
start('samples','相同肌电窗口的 100 次随机输出','纯肌电模型最后一帧。每个点是一份预测，横线标记中位数。模型输出使用归一化单位，保留原始数值。')
vals=[float(r['reference']) for r in samples]
lo=math.floor(min(vals)*5)/5;hi=math.ceil(max(vals)*5)/5
def sy(v):return 535-(v-lo)/(hi-lo)*330
for i in range(5):
 v=lo+(hi-lo)*i/4
 line(130,sy(v),1385,sy(v),grid,1)
 txt(108,sy(v)+6,f'{v:.2f}',19,muted,0,'r')
for j,label in enumerate(['拇指','食指','中指','无名指','小指','拇指根部','食指根部','中指根部','小指根部']):
 col=blue if j<5 else teal;x=198+140*j
 vs=[float(r['reference']) for r in samples if int(r['region'])==j]
 for i,v in enumerate(vs):dot(x+((i*37)%101-50)*.84,sy(v),2.55,col)
 y=sy(statistics.median(vs));line(x-47,y,x+47,y,ink,4)
 mid(x,576,label,21,col,1)
finish('输入种子 200，推理种子 1000，K = 1。原始与复用路径数值一致。合成输入没有对应的真实力标签，散点仅用于展示随机性。')
