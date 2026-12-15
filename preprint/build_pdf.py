"""Build a review preprint from manuscript.md and frozen aggregate inputs."""
import csv
import html
import json
from pathlib import Path
import re
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'output/pdf/feature_size_preprint_arxiv.pdf'
FONT=HERE/'assets/fonts'
for name, file in [('Serif','DejaVuSerif.ttf'),('SerifBold','DejaVuSerif-Bold.ttf'),('SerifItalic','DejaVuSerif-Italic.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONT/file)))
pdfmetrics.registerFontFamily('Serif',normal='Serif',bold='SerifBold',italic='SerifItalic',boldItalic='SerifBold')
W=504
S={
 'body':ParagraphStyle('body',fontName='Serif',fontSize=9.6,leading=13.2,spaceAfter=7,alignment=TA_JUSTIFY,allowWidows=0,allowOrphans=0),
 'title':ParagraphStyle('title',fontName='SerifBold',fontSize=19,leading=24,spaceAfter=14,alignment=TA_CENTER),
 'author':ParagraphStyle('author',fontName='Serif',fontSize=11,leading=15,spaceAfter=6,alignment=TA_CENTER),
 'meta':ParagraphStyle('meta',fontName='Serif',fontSize=8.3,leading=11,spaceAfter=16,alignment=TA_CENTER,textColor=colors.HexColor('#555555')),
 'h1':ParagraphStyle('h1',fontName='SerifBold',fontSize=12.1,leading=16,spaceBefore=13,spaceAfter=7,keepWithNext=True),
 'h2':ParagraphStyle('h2',fontName='SerifBold',fontSize=10.1,leading=14,spaceBefore=9,spaceAfter=5,keepWithNext=True),
 'caption':ParagraphStyle('caption',fontName='Serif',fontSize=8.2,leading=11,spaceBefore=6,spaceAfter=10),
 'table':ParagraphStyle('table',fontName='Serif',fontSize=7.5,leading=10),
 'tablehead':ParagraphStyle('tablehead',fontName='SerifBold',fontSize=7.6,leading=10),
 'reference':ParagraphStyle('reference',fontName='Serif',fontSize=8.2,leading=11,spaceAfter=6),
 'formula':ParagraphStyle('formula',fontName='Serif',fontSize=10.1,leading=15,spaceBefore=5,spaceAfter=10,alignment=TA_CENTER)
}


def clean(s):
    return s.replace('\u2011','-').replace('\u2013','-').replace('\u2014','-').replace('∧',' and ').replace('′',"'")


def inline(s):
    s=html.escape(clean(s))
    s=re.sub(r'https?://[^\s<>]+',lambda m:f'<link href="{m[0]}" color="#205777">{m[0]}</link>',s)
    return s


def table(rows,widths):
    vals=[[Paragraph(inline(str(v)),S['tablehead' if i==0 else 'table']) for v in row] for i,row in enumerate(rows)]
    t=Table(vals,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ecf0f2')),
                          ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#56636b')),
                          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f8f9')]),
                          ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
                          ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    return t


def gettable(name):
    if name=='matched_control':
        summary=json.loads((HERE/'data/matched_control.json').read_text())
        rows=[['Layer','Sources','Geometry / encoder energy','Geometry / random energy','Extra input norm']]
        for L in (5,12,20):
            c=summary['cells'][f'L{L}'];d=c['doses']['0.1'];vals=[]
            for key in ('geometry_vs_encoder','geometry_vs_random'):
                a=d[key];vals.append(f"{a['ratio']:.3f} [{a['ratio_ci'][0]:.3f}, {a['ratio_ci'][1]:.3f}]")
            rows.append([f"{L}"+(' (primary)' if L==12 else ''),c['n_included'],*vals,f"{100*(d['median_norm_ratio_to_encoder']['geometry']-1):.1f}%"])
        return table(rows,[80,50,142,142,90])
    if name=='nulls':
        rows=[['Recipe','Data','Size / density','Size / tightness','Tightness / density']]
        for a,b,*v in json.loads((HERE/'data/nulls.json').read_text()): rows.append([a,b,*[f'{x:.3f}' for x in v]])
        return table(rows,[86,86,110,110,112])
    if name=='cells':
        rows=[['Model / layer','Recipe','N entropy','Size / density','Size / tightness','Size / entropy']]
        for r in csv.DictReader((HERE/'data/cells.csv').open()):
            rows.append([r['label'],r['recipe'],f"{int(r['n_entropy']):,}",*[f'{float(r[k]):+.3f}' for k in ['size_density','size_tightness','size_entropy']]])
        return table(rows,[140,80,64,73,73,74])
    if name in ['transfer','transfer_secondary']:
        rep='raw' if name=='transfer' else 'percentile'
        summary=json.loads((HERE/'data/transfer.json').read_text())['summary']
        rows=[['Outcome','Held-out lineage','Cells','Norm only','Five inputs','Linear']]
        labels={'single':'Token locking (AUC)','tokH':'Token entropy','lograte':'Log firing rate','eps_cur':'Current-token determinacy',
                'eps_next':'Next-token determinacy','conc':'Output concentration'}
        for target in ['single','tokH','lograte','eps_cur','eps_next']:
            for group in ['Gemma','Llama','Qwen']:
                matches=[r for r in summary if r['representation']==rep and r['target']==target and r['heldout']==group]
                if not matches:continue
                r=matches[0];s=r['median_scores']
                rows.append([labels[target],group,r['n_cells'],*[f'{s[k]:.3f}' for k in ['norm','geo','linear']]])
        return table(rows,[162,102,42,66,66,66])
    if name=='ledger':
        rows=[['Test','Recorded outcome','Verdict']]
        for r in json.loads((HERE/'data/ledger.json').read_text()):
            affected = 'conc' in ' '.join(r).lower() or 'CH1-repro' in r[0]
            rows.append([r[0] + (' [AUDIT]' if affected else ''),r[2],r[3]])
        return table(rows,[127,291,86])
    raise ValueError(name)


def page(canvas,doc):
    canvas.saveState();canvas.setFont('Serif',7.4);canvas.setFillColor(colors.HexColor('#687078'))
    if doc.page>1:canvas.drawString(54,763,'Feature size, decoder geometry, and semantic specificity')
    canvas.drawString(54,29,'Preprint - December 2026');canvas.drawRightString(558,29,str(doc.page));canvas.restoreState()


def main():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    text=(HERE/'manuscript.md').read_text();blocks=text.split('\n\n');story=[];refs=False;i=0
    while i<len(blocks):
        b=blocks[i].strip();i+=1
        if not b:continue
        if b=='APPENDIX':story.append(PageBreak());refs=False;continue
        if b.startswith('# '):story.append(Paragraph(inline(b[2:]),S['title']));continue
        if b=='Alexander Knox':story.append(Paragraph(b,S['author']));continue
        if b.startswith('Preprint |'):story.append(Paragraph(inline(b),S['meta']));continue
        if b.startswith('## '):
            refs=b[3:]=='References';story.append(Paragraph(inline(b[3:]),S['h1']));continue
        if b.startswith('### '):story.append(Paragraph(inline(b[4:]),S['h2']));continue
        if b.startswith('FORMULA:'):story.append(Paragraph(inline(b.split(':',1)[1].strip()),S['formula']));continue
        if b.startswith('FIGURE:'):
            ls=b.splitlines();p=HERE/ls[0].split(':',1)[1].strip();caption=' '.join(x.removeprefix('CAPTION:').strip() for x in ls[1:])
            iw,ih=ImageReader(str(p)).getSize();w=W;h=w*ih/iw
            if h>450:w*=450/h;h=450
            im=Image(str(p),width=w,height=h);story.append(KeepTogether([im,Paragraph(inline(caption),S['caption'])]));continue
        if b.startswith('TABLE:'):
            ls=b.splitlines();name=ls[0].split(':',1)[1].strip();caption=' '.join(x.removeprefix('CAPTION:').strip() for x in ls[1:])
            story.append(gettable(name));story.append(Paragraph(inline(caption),S['caption']));continue
        story.append(Paragraph(inline(b.replace('\n',' ')),S['reference' if refs else 'body']))
    doc=SimpleDocTemplate(str(OUT),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=48,bottomMargin=49,
                          title='Feature Size, Decoder Geometry, and Semantic Specificity in Sparse Autoencoders',author='Alexander Knox',
                          pageCompression=1)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    reader=PdfReader(OUT);full='\n'.join(p.extract_text() or '' for p in reader.pages)
    assert len(reader.pages)>=8
    assert 'Alexander Knox' in full and '0.651' in full and '0.123' in full and 'Table C1' in full
    assert not any(s in full for s in ['[PENDING:', 'TODO', 'TBD'])
    (HERE/'pdf_text.txt').write_text(full)
    print(json.dumps({'pdf':str(OUT),'pages':len(reader.pages),'characters':len(full),'words':len(full.split())},indent=2))


if __name__=='__main__':main()
