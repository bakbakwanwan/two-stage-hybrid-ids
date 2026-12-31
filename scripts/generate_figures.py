"""Regenerate the two result plots as scalable SVG. No plotting packages required."""
from verify_results import rows, CASES, ROOT
from html import escape
OUTPUT = ROOT/'runs/figures'
OUTPUT.mkdir(exist_ok=True,parents=True)
I='#171717';svgs=[]
def start(h):
 global out
 out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" font-family="Arial, Malgun Gothic, 맑은 고딕, sans-serif" fill="#171717"><rect width="100%" height="100%" fill="white"/>']
def text(x,y,v,z=21,c=I,b=False,a='l',mono=False):
 anchor=dict(l='start',r='end',m='middle')[a]
 bold= b and (z>=25 or v=='1차 판정 기준')
 out.append(f'<text x="{x}" y="{y+z*.35}" font-size="{z}" text-anchor="{anchor}" fill="{c}" font-weight="{700 if bold else 400}" xml:space="preserve">{escape(v)}</text>')
def rec(x,y,w,h,col,fill='white',s=1.7):
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" stroke="{col}" stroke-width="{s}" fill="{fill}"/>')
def line(*p,c=I,s=2,arrow=False):
 pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in p)
 out.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="{s}" fill="none"/>')
 if arrow:
  (u,v),(x,y)=p[-2:];q=math.atan2(y-v,x-u)
  ps=' '.join(f'{x-12*math.cos(q+t)},{y-12*math.sin(q+t)}' for t in [-.42,.42])
  out.append(f'<polygon points="{x},{y} {ps}"/>')

def save(name):
    (OUTPUT/name).write_text('\n'.join(out)+'</svg>\n',encoding='utf8')

def t(x,y,v,z):
    text(x,y,v,z,a='m')

colors=['#343434','#4472C4']
def legend(names):
 for j,n in enumerate(names):
  x=406+204*j;rec(x,16,40,16,'none',colors[j]);text(x+52,24,n,21)
d={r['method']:r for r in rows('chronological/confidence','metrics')}
start(490);legend(['Recall','F1-score'])
for n in range(0,101,20):
 y=414-n*3.47;line((92,y),(1180,y),s=1,c='#dcdcdc');text(78,y,str(n),20,a='r')
out.append('<text transform="translate(29 240) rotate(-90)" font-size="22" text-anchor="middle">Score (%)</text>')
for i,(m,n) in enumerate(zip(['fast_gate','always_benign','always_attack','llm_only','cti_augmented'],['Fast Gate 단독','일괄 정상 판정','일괄 공격 판정','LLM 단독','CTI 증강'])):
 x=201+i*217;t(x,453,n,21)
 for j,key in enumerate(['recall','f1']):
  v=float(d[m][key])*100;y=414-3.47*v;cx=x-41+82*j
  rec(cx-38,y,76,414-y,'none',colors[j]);t(cx,y-19,f'{v:.2f}',20)
line((92,67),(92,414),(1180,414),s=1.4);save('fig04_performance.svg')
start(460);legend(['LLM 단독','CTI 증강']);text(1160,24,'변화량 (%p)',21,a='r')
a,b=zip(*[[100*(int(r['unknown'])/int(r['requests'])) for r in rows(case,'inference')] for case in CASES])
for n in range(0,61,10):
 x=274+n*11.55;line((x,60),(x,382),s=1,c='#ddd');t(x,402,str(n),19)
for i,n in enumerate(['S1   신뢰도 기반 유보','S2   무작위 유보','S2   신뢰도 기반 유보']):
 y=113+i*107;text(252,y,n,21,a='r');text(1155,y,f'{b[i]-a[i]:+.2f}'.replace('-','−'),23,a='r')
 for j,v in enumerate([a[i],b[i]]):
  cy=y-18+36*j;rec(274,cy-15,v*11.55,30,'none',colors[j]);text(283+v*11.55,cy,f'{v:.2f}',20)
line((274,60),(274,382),(989,382),s=1.4);t(629,438,'UNKNOWN 응답률 (%)',21);save('fig05_unknown_rate.svg')
