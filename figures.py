from common import *
from html import escape
import xml.etree.ElementTree as ET
colors=['#056D65','#255792','#A04322']
dark='#152E45'
def label(x,y,s,size=16,c=dark,w=400,anchor='start'):
 lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>')
def rect(x,y,w,h,c):lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def line(x,y,x2,y2,c='#D3E0E6',w=1):lines.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
def start(title,note,h=700):
 global lines
 lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{h}" viewBox="0 0 1320 {h}" font-family="Arial, Microsoft YaHei, sans-serif"><title>{escape(title)}</title>']
 rect(0,0,1320,h,'#FFFFFF')
 label(40,46,title,26,dark,700);label(40,77,note,17,'#496272')
def end(name):
 lines.append('</svg>');s='\n'.join(lines);ET.fromstring(s);write(F[12]/(name+'.svg'),s)
a=read(F[4]/'summary.csv');methods=list(dict.fromkeys(x['method'] for x in a))
vals=idx(a,'dataset regime method')
start('HiBiSiT-DTI   /   Five-fold test means','Dark cells mark the best mean in each column. Warm start uses AP. Both cold-start settings use AUROC.')
for i,m in enumerate(methods):label(40,202+i*45,m,17,dark,700 if i==0 else 400)
for j,d in enumerate(DS.values()):
 x=292+j*497
 label(x+233,120,d,20,colors[j],700,'middle')
 for k,r in enumerate(RS):
  u=x+157*k;label(u+76,155,['Warm start','Drug cold start','Target cold start'][k],15,dark,500,'middle')
  for i,m in enumerate(methods):
   v=vals[d,r,m];pk=primary(r);y=174+i*45;first=int(v[pk+'_rank'])==1
   rect(u,y,151,41,colors[j] if first else ('#EDF3F7' if i%2==0 else '#F7F9FB'))
   label(u+76,y+27,'%.4f'%float(v[pk]),18,'white' if first else dark,700 if first else 400,'middle')
label(40,660,'Source: 04_Main_Experiments / summary.csv     ·     Ranks use unrounded means. Paired tests appear in 05_Statistical_Analysis.',15,'#466274')
end('performance')
start('Training history retained and test performance','Models and test pairs stay fixed. Each fold contributes five draws per reduced level and one full-history score. Folds have equal weight.',614)
hist=idx(read(F[7]/'five_fold.csv'),'dataset regime model retained_pct');pos=[10,25,50,75,100]
for j,r in enumerate(RS):
 x=82+j*427
 label(x+156,135,RS[r]+'   /   '+primary(r),20,dark,700,'middle')
 for h in range(7):
  y=455-45*h;label(x-12,y+5,'%.1f'%(.4+h/10),14,dark,400,'end');line(x,y,x+330,y)
 for i,d in enumerate(DS):
  prev=None
  for b in pos:
   u=x+330*(b-10)/90;y=455-(float(hist[d,r,M,str(b)][primary(r)])-.4)*450
   assert 180<=y<=455
   if i==0:label(u,482,str(b)+'%',14,dark,400,'middle')
   if prev:line(*prev,u,y,colors[i],2.5)
   if i==0:lines.append(f'<circle cx="{u}" cy="{y}" r="5" fill="{colors[i]}"/>')
   elif i==1:rect(u-4.5,y-4.5,9,9,colors[i])
   else:lines.append(f'<path d="M{u} {y-6} l6 6 -6 6 -6 -6 Z" fill="{colors[i]}"/>')
   prev=u,y
for i,d in enumerate(DS.values()):label(495+210*i,541,['●   ','■   ','◆   '][i]+d,18,colors[i],700)
label(40,586,'Horizontal axis: training labels available at inference (%)     ·     Source: 07_History_Sensitivity / five_fold.csv',15,'#466274')
end('history')
null=idx(read(F[8]/'five_fold.csv'),'dataset regime mode')
start('Loss in the primary metric after label shuffling','Left: preserve class counts per drug and target. Right: shuffle globally. Each drop is the original mean minus the shuffled mean.',497)
for i,(d,name) in enumerate(DS.items()):
 for j,r in enumerate(RS):
  y=160+47*(i*3+j)
  label(40,y,name,17,dark,700);label(133,y,RS[r],16);label(288,y,primary(r),15)
  for m,mode in enumerate(['exact','global']):
   x=380+m*456;c=colors[m]
   if i+j==0:label(x,116,['Fixed counts per drug and target','Global shuffle'][m],17,c,700)
   v=null[d,r,mode];drop=float(v['drop_'+primary(r)])
   assert 0<=drop<.75
   rect(x,y-16,315,17,'#EDF3F7');rect(x,y-16,315*drop/.75,17,c)
   label(x+407,y,f'{drop:.4f}',17,dark,600,'end')
  if j==2:line(40,y+15,1270,y+15)
label(40,465,'Common scale from 0 to 0.75. The fraction of labels changed varies by dataset and shuffle. See 08_History_Randomization / five_fold.csv.',15,'#466274')
end('randomization')
