"""Generate the six scientific figures from the paper tables. macOS + ReportLab + Poppler."""
from pathlib import Path
import os, random, math, subprocess, itertools
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
os.chdir(Path(__file__).resolve().parents[1])
for face,name in [('C','STHeiti Light.ttc'),('D','STHeiti Medium.ttc'),('A','Supplemental/Arial.ttf'),('B','Supplemental/Arial Bold.ttf')]:
 fm.registerFont(TTFont(face, '/System/Library/Fonts/'+name))
W,H=1440,900
path='output/pdf/FlowForce.pdf'
for folder in ['output/pdf','output/figures']: Path(folder).mkdir(exist_ok=True,parents=True)
c=canvas.Canvas(path,pagesize=(W,H))
c.setTitle('FlowForce | 肌电与手部接触力 · 论文图解')
c.setAuthor('FlowForce 中文研读笔记')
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
def start(n,tag,title,sub):
 box(0,0,W,H,bg);box(66,42,12,26,teal)
 txt(92,64,'FlowForce',28,ink,1);txt(253,63,tag,21,teal,1)
 txt(1374,63,f'0{n}   /   06',21,muted,1,'r')
 txt(65,143,title,52,ink,1,limit=1300);txt(68,192,sub,25,muted,limit=1305)
 line(66,222,1374,222)
def end(src,note):
 line(66,833,1374,833)
 txt(66,871,'Xu & Zhu   /   arXiv 2612.05279v2   ·   '+src,18,muted,limit=740)
 txt(1374,871,note,18,muted,0,'r',limit=600)
 c.showPage()
def band(title,body,y=703):
 box(66,y,1308,105,ink,12)
 txt(94,y+63,title,26,lime,1,limit=245);txt(346,y+62,body,23,white,limit=1000)
def heading(x,y,s):txt(x,y,s,27,ink,1)
start(1,'研究动机','相似的前臂肌电，对应多大的手部接触力？','表面电极会混合记录多个运动单位的活动。只看肌电峰值，很难确定每个手部区域的受力。')
heading(66,278,'同一人重复同一动作');txt(66,320,'跨场次配对，肌电峰值相差不到 10%',22,muted)
for i in range(100):dot(80+i%10*23,372+i//10*23,8,amber if i<38 else '#CDDBD9')
txt(333,460,'38%',79,amber,1);txt(337,509,'的配对中，接触力',23,ink,1);txt(337,547,'峰值相差超过 20%',23,ink,1)
txt(66,646,'全部配对的力峰值差异中位数为 13.4%。',22,muted)
line(590,259,590,661)
heading(642,278,'从一个均值，到一组可能的受力组合')
txt(642,320,'固定肌电输入 E，示意两个区域的联合预测',22,muted)
rng=random.Random(2612)
for i in range(2):
 x=656+375*i
 line(x,574,x+283,574,muted);line(x,574,x,363,muted)
 txt(x+10,379,'区域 B',17,muted);txt(x+276,601,'区域 A',17,muted,0,'r')
 if i:
  for j in range(184):
   u=rng.gauss(0,1);v=rng.gauss(0,1)
   dot(x+142+u*42,474-24*u+v*21,3.6,teal if j%3 else '#68B7AB')
 else:
  line(x,474,x+142,474,muted,1,[5,5]);line(x+142,474,x+142,574,muted,1,[5,5]);dot(x+142,474,11,blue)
 mid(x+142,648,['MSE 回归  /  条件均值','FlowForce  /  条件分布'][i],23,[blue,teal][i],1)
band('如何理解这组证据','峰值相似并不代表整段波形相同。这个观察支持研究动机，不能单独证明存在多个概率峰。')
end('附录 P、图 1','左图每点代表 1% 的配对，右图为概念示意，非实测样本。')
start(2,'方法拆解','两个速度头如何把多步生成压到一步？','训练时同时学习瞬时速度和区间平均速度。推理时用平均速度，从随机噪声直接得到一份力预测。')
for i,(x,w,a,b) in enumerate([(66,230,'前臂肌电 E','D1 为 8 通道'),(348,230,'STFT 频谱','窗长 256，步长 32'),(630,293,'CA-EMGNet','坐标注意力编码器'),(975,399,'速度网络','条件 c + 带噪力 + 时间编码')]):
 box(x,254,w,108,mint if i==3 else white,10,grid)
 mid(x+w/2,298,a,26,teal if i==3 else ink,1);mid(x+w/2,336,b,21,muted)
 if i!=3:arr(x+w+10,308,x+w+41,308)
heading(66,425,'训练  /  从真实力到噪声的插值路径')
txt(66,477,'Z(t) = (1 − t) F + t ε',32,teal,1)
txt(66,518,'监督目标为 ε − F，ε 为标准高斯噪声。',22,muted)
arr(109,588,596,588,muted,3)
for x,l,v in [(109,'真实力 F','t = 0'),(338,'带噪力 Z(t)','0 < t < 1'),(598,'噪声 ε','t = 1')]:
 dot(x,588,10,teal if x<590 else amber);mid(x,566,l,20,ink,1);mid(x,630,v,20,muted)
line(687,402,687,658)
for y,l,title,detail,col,fill in [(433,'v','瞬时速度','学习当前位置的变化方向，参与一致性约束。',blue,pale),(568,'u','区间平均速度','沿 v 的方向计算导数，约束整段位移。',teal,mint)]:
 dot(757,y+13,36,fill);mid(757,y+23,l,36,col,1)
 txt(817,y+5,title,26,col,1);txt(817,y+46,detail,22,ink)
txt(817,653,'导数项用 JVP 计算，并停止梯度传播。',20,muted)
box(66,703,1308,105,ink,12);txt(96,767,'推理  /  K = 1',28,lime,1);txt(337,767,'预测力 = ε − u(ε, 1, 0; c)',30,white,1)
txt(825,765,'换一份噪声，就得到同一输入下的新样本。',22,white)
end('图 2、公式 1 至 6','t 表示生成路径上的时间，与肌电采集时间不同。')
start(3,'实验与消融','精度提升来自编码器，还是训练目标？','两者都有贡献。固定 CA-EMGNet 后，完整目标比直接回归高 1.17 个 R² 百分点。')
heading(66,279,'主实验  /  同为纯肌电输入')
for x,co,l in [(76,'#8297A4','EMGNet'),(243,teal,'FlowForce')]:
 dot(x,317,7,co);txt(x+18,324,l,20,muted)
txt(655,324,'R²（%）',19,muted,0,'r')
def ax(v):return 250+(v-82)*42
for v in (82,84,86,88,90,92):
 x=ax(v);line(x,379,x,637,grid,1);mid(x,366,v,18,muted)
for i,(dataset,a,b) in enumerate([('PiMForce',83.94,87.31),('SIGGRAPH Asia',85.55,90.07),('Reach & Grasp',82.92,85.78)]):
 y=416+i*94;txt(66,y-5,'D'+str(i+1),24,ink,1);txt(66,y+23,dataset,19,muted)
 line(ax(a),y,ax(b),y,'#84C4B8',5);dot(ax(a),y,8,'#8297A4');dot(ax(b),y,9,teal)
 mid(ax(a),y+32,f'{a:.2f}',20,muted,1);mid(ax(b),y-17,f'{b:.2f}',21,teal,1)
line(713,260,713,658)
heading(756,279,'D1 消融  /  每次只改一个条件')
for i,(name,v,diff) in enumerate([('完整模型',87.31,'基准'),('换回 EMGNet 编码器',86.28,'−1.03'),('改用 MSE 回归',86.14,'−1.17'),('去掉瞬时速度监督',85.61,'−1.70'),('去掉平均速度监督',86.19,'−1.12')]):
 y=389+i*57
 if i==0:box(745,y-36,629,52,mint,5)
 txt(761,y,name,22,ink,i==0);txt(1192,y,f'{v:.2f}',23,ink,1,'r');txt(1355,y,diff,22,teal if not i else amber,1,'r')
 if i>0:line(754,y+18,1374,y+18,grid,1)
for x,label in [(761,'配置'),(1192,'R²（%）'),(1355,'差值（百分点）')]:txt(x,327,label,19,muted,0,'l' if x==761 else 'r')
band('如何判断稳定性','D1 用 3 个训练种子复查，完整目标比 MSE 平均高 0.93 个百分点。各项消融差值不能相加。')
end('表 1、4、S12、S14','主表固定训练种子 123，分别计算 100 个推理种子的指标。')
start(4,'区域分析','掌区的平均提升约为指尖的 2.3 倍','D1 上，逐区域比较 FlowForce 和 EMGNet 的 R²，再在各组内取算术平均。数值越大，表示提升越多。')
heading(66,275,'九个区域的 R² 增量');txt(890,275,'单位为百分点',20,muted,0,'r')
regions=[('拇指',76.64,83.34),('食指',85.87,87.78),('中指',83.55,87.62),('无名指',81.08,85.06),('小指',83.65,86.52),('拇指根部',54.16,67.84),('食指根部',63.83,72.42),('中指根部',75.38,82.46),('小指根部',78.71,84.72)]
for v in range(0,16,3):
 x=210+v*41;line(x,328,x,779,grid,1);mid(x,315,v,18,muted)
for i,(n,a,b) in enumerate(regions):
 y=352+48*i+(26 if i>=5 else 0);co=teal if i>=5 else blue
 txt(66,y+7,n,21,ink);box(210,y-10,(b-a)*41,20,co,4);txt(226+(b-a)*41,y+7,f'+{b-a:.2f}',21,co,1)
line(66,581,890,581,grid,1)
line(936,260,936,796)
for y,n,v,col in [(293,'5 个指尖区域','+3.91',blue),(453,'4 个手掌区域','+8.84',teal)]:
 txt(983,y,n,23,col,1);txt(980,y+80,v,72,col,1);txt(1206,y+77,'个百分点',21,muted)
line(983,576,1374,576);heading(983,628,'为什么掌区提升更大？')
for i,s in enumerate(['多块肌肉的信号混合是一种解释。','掌区接触较少、受力也较小，','这些因素也可能影响结果。']):txt(983,675+i*40,s,22,muted)
end('表 S3、正文分区域分析','比较对象为纯肌电 EMGNet。各区域均值与全局 R² 口径不同。')
start(5,'推理与评估','多走九步，换来什么？','在 D1 上，一步推理更快，单样本 R² 也更高。十步推理的分布评分和区间覆盖率更好。')
heading(66,277,'FlowForce  /  固定同一编码器')
for x,lab in [(76,'指标'),(611,'一步  K = 1'),(879,'十步  K = 10'),(1052,'如何读这项指标')]:txt(x,336,lab,22,muted,1,'r' if x in (611,879) else 'l')
line(66,356,1374,356)
for i,(m,a,b,d) in enumerate([('单样本 R²  ↑','87.31%','83.75%','单次预测的拟合程度'),('单样本 GPU 延迟  ↓','1.08 ms','12.24 ms','生成一个样本所需时间'),('边际分布 CRPS  ↓','0.0528','0.0450','比较各区域的预测分布'),('平均绝对覆盖误差  ↓','0.1459','0.0432','区间实际与标称覆盖率的差距')]):
 y=406+78*i;txt(76,y,m,25,ink,1)
 for j,(x,val) in enumerate([(611,a),(879,b)]):
  win=(i<2)==(j==0)
  if win:box(x-205,y-40,223,56,mint,8)
  txt(x,y,val,32,teal if win else muted,win,'r')
 txt(1052,y-2,d,21,muted,limit=330);line(66,y+27,1374,y+27,grid,1)
box(66,700,1308,107,ink,12);txt(95,744,'K 是生成一个样本的步数。',25,lime,1);txt(95,782,'评估分布时，每个输入采样 100 次。',22,white)
line(667,721,667,785,'#527079',1);txt(710,744,'1.08 ms 是单个样本的前向延迟。',25,lime,1);txt(710,782,'实际应用还要计算信号采集、预处理和重复采样的耗时。',22,white)
end('表 5、S13、附录 H','批量为 1，RTX 5090 笔记本 GPU。绿色底纹标出该行较优值。')
start(6,'研究设计','下一步，怎样检验模型给出的不确定性？','建议先复核 D1，再验证预测区间能否用于新用户。下列实验是后续研究建议，尚未执行。')
for x,l in [(150,'要回答的问题'),(551,'实验怎么做'),(1020,'看哪些结果')]:txt(x,286,l,23,muted,1)
line(66,309,1374,309)
for i,(a,b,d,e,f,g) in enumerate([
 ('能否对齐论文主表？','先核对数据和单步推理','载入纯肌电 EMA 权重，先跑 1 个种子。','确认划分后，再分别跑 100 个推理种子。','核对全局 R² 和 NRMSE。','参考值为 87.31% 和 7.07%。'),
 ('区间能否更可信？','将校准和测试数据分开','按用户留出独立校准数据，固定权重。','调整区间宽度，并保留原始区间作对照。','同时报告覆盖误差和区间宽度，','检查掌区与指尖是否都受益。'),
 ('换人后需要多少标注？','比较不同的微调预算','在留一用户实验中，固定同一测试场次。','分别用 0%、10%、50%、100% 可用标注。','逐用户画出 R² 和 CRPS 曲线，','另报最差用户的表现。')]):
 y=373+123*i
 dot(97,y-6,25,teal);mid(97,y+2,i+1,23,white,1);txt(150,y,a,26,ink,1,limit=390);txt(150,y+40,b,21,muted)
 txt(551,y,d,21,ink,limit=450);txt(551,y+40,e,21,ink,limit=450);txt(1020,y,f,21,ink,limit=353);txt(1020,y+40,g,21,ink,limit=353)
 if i!=2:line(66,y+76,1374,y+76,grid,1)
band('优先做哪项','先检验一步模型能否用少量校准数据改善覆盖率，同时保留点预测精度，并控制区间宽度。')
end('表 1 至 3、附录 B、H、N、论文讨论','第 2、3 项需扩展官方代码。原文跨用户实验使用了目标用户微调。')
c.save()
subprocess.run(['pdftoppm','-scale-to','2592','-png',path,'output/figures/FlowForce'],check=True)
