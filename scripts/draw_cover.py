"""Generate the two static README figures from the original role contrasts (stdlib only)."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'results/camera_ready_sensitivity/matched_role_contrasts.csv').open(encoding='utf-8') as f:
    data={row["contrast"]:row for row in csv.DictReader(f) if row["adapter"]=="all"}
def make(mobile):
    w,h=(390,690) if mobile else (1000,480)
    left=24 if mobile else 42
    items=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<title>What changes with equal oversight?</title>
<desc>Table 2 and the combined baseline. The full team gains 0.07649 against the basic team. With equal oversight, its estimate falls to minus 0.00315 and the 95% interval crosses zero.</desc>
<defs><linearGradient id="gradient"><stop stop-color="#64f1ee"/><stop offset="1" stop-color="#bf9cff"/></linearGradient></defs>
<style>text{{font-family:Arial,sans-serif;fill:#f1f6ff}}.a{{font-size:{16 if mobile else 18}px;fill:#bdcfe1}}.b{{font-size:{16 if mobile else 18}px;font-weight:bold;fill:#bed4f4;letter-spacing:1px}}.serif{{font-family:Georgia,'Times New Roman',serif;font-size:{45 if mobile else 62}px;letter-spacing:-2px}}.axis{{font-family:monospace;font-size:{15.5 if mobile else 17}px;fill:#b4c9e8}}.t{{fill:url(#gradient);font-style:italic}}.n{{font-size:{17 if mobile else 20}px;font-weight:bold}}</style>
<rect width="100%" height="100%" rx="18" fill="#07122b"/>''']
    def txt(x,y,t,cls='a',anchor='start',extra=''):
        items.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" {extra}>{t}</text>')
    def line(x1,y1,x2,y2,col,sw=1):
        items.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{col}" stroke-width="{sw}"/>')
    txt(left,40 if mobile else 63,"CAMERA-READY  /  REPLICATION","b")
    for j,t in enumerate(['What changes','with equal','oversight?']):
        txt(left,(101 if mobile else 162)+j*(47 if mobile else 67),t,"serif t" if j==1 else "serif")
    txt(left,233 if mobile else 366,'30 paired seeds  ·  Synthetic benchmark')
    txt(left,258 if mobile else 397,'22 sensitivity settings')
    x1,x2,yt=(29,360,338) if mobile else (534,944,85)
    if mobile:line(24,286,366,286,"#43557c")
    else:line(484,60,484,420,"#344762")
    def coord(a):return round(x1+(x2-x1)*(a+.02)/.12,3)
    txt(x1,yt-8,"Net utility difference","n")
    txt(x1,yt+19,"Mean and pointwise 95% interval")
    for n in (-.02,0,.04,.08):
        x=coord(n)
        for a,b in [(83,144),(191,254)]:
            line(x,yt+a,x,yt+b,'#9eafd3' if n==0 else '#263658',1.45 if not n else 1)
        txt(x,yt+282,('0' if n==0 else f'{n:+.2f}'.replace('-','−')),'axis','middle')
    for i,(key,name,c) in enumerate([("111--000","Full vs. basic","#6be5ed"),("111--001","Equal oversight","#c6abff")]):
        row=data[key]
        val,lo,hi=[float(row[k]) for k in ("mean","ci95_low","ci95_high")]
        y=yt+106+i*111
        txt(x1,y-39,name,"n")
        txt(x2,y-39,f'{val:+.5f}'.replace('-','−'),"n","end",f'style="fill:{c}"')
        line(x1,y,x2,y,'#3a5175')
        line(coord(lo),y,coord(hi),y,c,4)
        for v in (lo,hi):line(coord(v),y-8,coord(v),y+8,c,2)
        items.append(f'<circle cx="{coord(val)}" cy="{y}" r="7.5" fill="{c}" stroke="#092044" stroke-width="2"/>')
    txt(x1,yt+324,'Positive values favor the full team.')
    items.append('</svg>')
    return '\n'.join(items)
if __name__=='__main__':
    for mode,fn in [(False,"cover"),(True,"mobile")]:
        (ROOT/'docs'/f'{fn}.svg').write_text(make(mode),encoding='utf-8')
