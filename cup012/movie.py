"""Title and measurement overlay for pre-rendered Cycles sequences, independent of the browser."""
from pathlib import Path
import json,sys,os,subprocess,functools,math
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).parent;F=Path(sys.argv[1])
V=json.loads((H/'results/series.json').read_text())
chapters=[
 (7,'同一只杯子，三个撞点','金球速度 2 米 / 秒。杯沿和杯腹从左侧入射，杯把从右侧入射。',['single_rim','single_wall','single_handle'],['杯沿','杯腹','杯把'],'三路起点相同，第一次接触的部件已逐项核对。断键数量不等于碎片数量。'),
 (7,'原版没有钢球撞击，也会断裂','前两路使用 SE 的原始几何与运动条件。第三路合并重合点、对齐桌面，调整刚度与断裂判据。',['pilot_original','pilot_quiet','single_quiet'],['复现原版  ·  广角取景','原版  ·  把球移远','调整后  ·  把球移远'],'原版第 4 步已记录断裂，第 15 步才检测到接触。静置对照暴露了这个问题。'),
 (7,'保持撞点，只改变速度','从同一份杯体出发，撞击杯腹。三组均在计划接触前两步释放钢球。',['single_low','single_wall','single_fast'],['0.75 米 / 秒','2.00 米 / 秒','2.80 米 / 秒'],'三次均击中杯腹同一格点。本组使用一只模拟杯，不能据此标定真实陶瓷。'),
 (11,'第一击相同，第二击换个位置','金球第一次撞杯腹。第 64 步保存，再由蓝球选择不同的撞击位置。',['double_rim','double_wall','double_handle'],['再撞杯沿','再撞杯腹','再撞杯把'],'第二球进场前，位置、姿态、连接与损伤完全相同。下方显示从第 0 步起的累计断键。'),
 (8,'如果清掉旧伤，下一次还一样吗？','不恢复已经断开的连接。中间一组仅清除存活连接的累积损伤和对应软化。',['double_wall','double_wipe','double_stop'],['保留旧伤  ·  再撞杯腹','清除旧伤  ·  再撞杯腹','不再撞击  ·  自然延续'],'相同撞击程序下，保留旧伤与清零得到不同结果。即使不再撞击，杯子仍会继续演化。'),
 (8,'重放成功，直接恢复为什么不同？','Blender Bullet 方块刚体。前两路轨迹一致，第三路从存档重建刚体，但无法完整恢复求解历史。',['double_wall','double_wall','restore_wall'],['连续运行','从头重放  ·  完全相同','存档直接恢复  ·  未通过'],'五条直接恢复分支均未通过。以杯腹为例，最终平均位置相差 57.68 毫米。'),
 (8,'把下一步需要的状态全部存下来','显式 GPU 物元求解器。使用球形接触和弹性连接，独立新进程只从第 64 步开始。',['gpu_live_wall','gpu_live_wall','gpu_reset_wall'],['连续运行','存档直接恢复  ·  通过','仅清掉活键损伤'],'五条后续轨迹与连续运行逐值一致。这证明此后端能够接着算，仍须验证物理准确性。')]
@functools.lru_cache(None)
def font(size,b):
 return ImageFont.truetype(os.environ.get('CUP_BOLD'if b else 'CUP_REG', 'C:/Windows/Fonts/msyhbd.ttc' if b else 'C:/Windows/Fonts/msyh.ttc'),size)
@functools.lru_cache(36)
def pic(name,j):
 if name.startswith('restore_'):
  if j<32:name='double_wall'
  else:j-=32
 if name=='pilot_original':name='wide_'+name
 f=F/f'{name}_{j:03}.jpg'
 if not f.exists() and j<=32:f=F/(('gpu_live_wall'if name.startswith('gpu') else 'double_wall')+f'_{j:03}.jpg')
 with Image.open(f)as a:return a.convert('RGB').resize((480,449),Image.Resampling.LANCZOS)
def render(k,sec,n):
 length,title,desc,tracks,labels,tip=chapters[k]
 if k==3:
  if sec<3.2:i=round(32*sec/3.2)
  elif sec<4.7:i=32
  else:i=32+round(55*min(1,(sec-4.7)/5.25))
 elif k>3:i=32+round(55*min(1,max(0,sec-.65)/6.05))
 else:i=round(55*min(1,max(0,sec-.4)/5.45))
 ink='#0b2531';fg='#edf5f2';green='#67e1c7';amber='#ffba72';muted='#b4ced1'
 image=Image.new('RGB',(1600,900),ink);d=ImageDraw.Draw(image)
 def txt(x,y,s,sz=22,c=fg,b=False,anchor='lm'):
  d.text((x,y),s,font=font(sz,b),fill=c,anchor=anchor)
 txt(52,43,'PHYSON     /     CUP   0 · 1 · 2',20,green,True)
 txt(1548,43,('显式 GPU' if k==6 else 'Blender Bullet')+f'      /      0{k+1}    OF    07',19,muted,True,'rm')
 txt(50,97,title,40,fg,True);txt(52,152,desc,23,muted)
 for j,(tag,lab)in enumerate(zip(tracks,labels)):
  x=52+j*508;photo=pic(tag,i)
  d.rounded_rectangle((x,187,x+480,746),radius=9,fill='#163946')
  col=amber if j==2 and k==5 else green if j==1 and k>=5 else fg
  txt(x+240,213,lab,23,col,True,'mm')
  image.paste(photo,(x,240))
  y=V[tag];ii=i-y['offset']//2
  txt(x+19,715,'断键',19,muted);txt(x+78,714,str(y['fractures'][ii]),29,green,True)
  txt(x+460,715,'带伤活键  '+str(y['active'][ii]),20,muted,False,'rm')
 if k==3 and i==32:tip='S1 已保存    /    98 条连接已经断开，仍存活的连接中有 15 条带伤。'
 if k==6 and i==32:tip='独立的球形物元存档    /    已断 41 条，仍在传力的连接中有 87 条带伤。'
 txt(52,796,tip,21,green if i==32 else fg)
 txt(1548,795,f'第 {i*2} 步    /    {i/60:.3f} 秒',21,muted,True,'rm')
 for j in range(7):
  x=52+j*215
  d.rectangle((x,853,x+202,859),fill='#31515d')
  if j<=k:d.rectangle((x,853,x+(202 if j<k else int(202*sec/length)),859),fill=green)
 return image
if __name__=='__main__':
 out=H/'Cup-comparison.mp4'
 p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size','1600x900','-framerate','12','-i','pipe:0','-an','-c:v','libx264','-crf','16','-preset','fast','-threads','6','-pix_fmt','yuv420p','-r','24','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
 for k,(l,*_) in enumerate(chapters):
  for f in range(12*l):p.stdin.write(render(k,f/12.,f).tobytes())
  print('chapter',k+1,flush=True)
 p.stdin.close();assert p.wait()==0
 print(out,out.stat().st_size)
