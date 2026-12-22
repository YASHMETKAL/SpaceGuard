from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from xml.sax.saxutils import escape
import math

OUT = Path('deliverables/SpaceGuard_Project_Deck.pptx')
W,H = 1280,720
EMU=9525
NAVY='081B2E'; NAVY2='0D2942'; TEAL='39D0C5'; SKY='8FD9FF'; WHITE='F4F8FC'; MUTED='A8BDCF'; GOLD='FFCF70'; RED='FF8C8C'; PANEL='12334D'; LIGHT='DCE9F3'; DARK='071726'
FONT='Aptos'
slides=[]

def shape(name,x,y,w,h,fill='none',geom='rect',line='none',radius=None,text=None,color=WHITE,size=20,bold=False,align='l',valign='mid',margin=0,italic=False):
    i=len(shapes)+2
    # text shape or drawing primitive; fill and line colors are hex without #
    prst={'rect':'rect','round':'roundRect','ellipse':'ellipse','line':'line'}.get(geom,'rect')
    x,y,w,h=[int(v*EMU) for v in (x,y,w,h)]
    fillxml='<a:noFill/>' if fill=='none' else f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
    linexml='<a:ln><a:noFill/></a:ln>' if line=='none' else f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
    tx=''
    if text is not None:
        paras=[]
        for n,t in enumerate(str(text).split('\n')):
            # newline paragraphs keep every line explicit
            pPr=f'<a:pPr algn="{align}" marL="0" marR="0" indent="0"><a:lnSpc><a:spcPct val="105000"/></a:lnSpc></a:pPr>'
            rpr=f'<a:rPr lang="en-US" sz="{int(size*75)}" b="{1 if bold else 0}" i="{1 if italic else 0}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="{FONT}"/></a:rPr>'
            paras.append(f'<a:p>{pPr}<a:r>{rpr}<a:t xml:space="preserve">{escape(t)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{int(size*75)}"/></a:p>')
        tx='<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"/><a:lstStyle/>'+''.join(paras)+'</p:txBody>'
    return f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>{fillxml}{linexml}</p:spPr>{tx}</p:sp>'

def base(title,eyebrow,num):
    global shapes
    shapes=[]
    shapes.append(shape('background',0,0,W,H,NAVY))
    shapes.append(shape('accent stripe',0,0,9,H,TEAL))
    shapes.append(shape('eyebrow',66,30,530,24,'none',text=eyebrow.upper(),color=TEAL,size=14,bold=True))
    shapes.append(shape('title',66,64,1135,62,'none',text=title,color=WHITE,size=34,bold=True))
    shapes.append(shape('footer',66,680,1080,20,'none',text='SPACEGUARD  /  BIG DATA ANALYTICS',color='7895AB',size=10,bold=True))
    shapes.append(shape('folio',1170,676,42,24,'none',text=f'{num:02d}',color=TEAL,size=13,bold=True,align='r'))

def txt(name,x,y,w,h,text,size=18,color=WHITE,bold=False,align='l'):
    shapes.append(shape(name,x,y,w,h,'none',text=text,color=color,size=size,bold=bold,align=align))
def box(name,x,y,w,h,fill=PANEL): shapes.append(shape(name,x,y,w,h,fill,'round',line=fill))
def circle(name,x,y,d,fill): shapes.append(shape(name,x,y,d,d,fill,'ellipse'))
def line(name,x,y,w,h,color=TEAL): shapes.append(shape(name,x,y,w,h,'none','line',line=color))

# Slide 1: Introduction
base('SpaceGuard', 'INTRODUCTION  /  ORBITAL DATA ANALYTICS',1)
txt('subtitle',68,142,610,56,'Finding structure in orbital records at scale',25,SKY,True)
txt('intro copy',68,218,560,140,'A reproducible pipeline for cleaning TLE-derived observations, exploring orbital patterns, and screening similar records.',20,LIGHT)
# metrics
for x,big,small in [(68,'20.8M','raw observations'),(258,'17.8M','clean observations'),(448,'31,711','NORAD catalog IDs')]:
    box('metric '+big,x,390,170,112,NAVY2)
    txt(big+' number',x+14,405,145,42,big,26,TEAL,True)
    txt(big+' label',x+14,450,145,36,small,13,MUTED)
# right mission framing
box('motivation panel',700,156,500,360,NAVY2)
txt('question label',735,186,420,30,'THE PROBLEM',14,GOLD,True)
txt('question',735,226,420,90,'How can millions of observations be compared without an unsafe all-to-all join?',23,WHITE,True)
line('separator',735,335,418,1,'2C536E')
txt('scope',735,358,420,114,'SpaceGuard uses Spark-based data preparation and bounded similarity analysis. A separate SGP4 pilot demonstrates geometric close-approach refinement.',17,LIGHT)
txt('scope note',735,480,420,24,'Historical analysis and SGP4 pilot use separate inputs.',12,MUTED)
slides.append(shapes)

# Slide 2: Literature review
base('What prior work establishes', 'LITERATURE REVIEW  /  FOUNDATIONS AND GAP',2)
# 3 lanes
items=[
 ('01','Large-scale tabular analytics','Spark SQL combines relational DataFrames with optimized query planning for structured workloads.','Armbrust et al. · SIGMOD 2015'),
 ('02','Orbit propagation from TLEs','SGP4 provides a standard propagation model for TLE inputs, with implementation and test guidance.','Vallado et al. · AIAA 2006-6753'),
 ('03','Operational conjunction risk','Collision probability needs predicted states, uncertainty information, and a hard-body radius.','NASA · Spacecraft Conjunction Assessment Handbook')]
for j,(n,head,body,ref) in enumerate(items):
    y=152+j*133
    circle('literature index '+n,68,y+13,46,TEAL if j==0 else '1D526A')
    txt('index '+n,68,y+15,46,42,n,15,NAVY if j==0 else WHITE,True,'ctr')
    txt('lit head '+n,135,y,332,36,head,20,WHITE,True)
    txt('lit body '+n,475,y-1,690,55,body,16,LIGHT)
    txt('lit source '+n,475,y+65,690,28,ref,12,TEAL)
    if j<2: line('rule '+n,135,y+112,1030,1,'23455E')
box('gap panel',68,560,1138,88,'183B55')
txt('gap label',90,574,122,48,'PROJECT GAP',13,GOLD,True)
txt('gap text',230,570,940,58,'Similarity helps explore orbital patterns, but it does not screen every conjunction. SpaceGuard keeps that distinction explicit and reports no collision probability.',16,WHITE,True)
txt('refs small',68,650,1090,20,'Sources: doi.org/10.1145/2723372.2742797  ·  celestrak.org/publications/aiaa/2006-6753  ·  NASA OCE-51 handbook',10,MUTED)
slides.append(shapes)

# Slide 3 methodology
base('Methodology: prepare, compare, validate', 'METHOD  /  HISTORICAL SIMILARITY PIPELINE',3)
steps=[
 ('1','Inspect & clean','Read Parquet with Spark. Remove exact duplicate rows and retain flagged records for audit.'),
 ('2','Describe orbits','Summarize epoch, mean motion, inclination, eccentricity, and angular distributions.'),
 ('3','Block candidates','Use adjacent epoch and parameter bins, with wraparound for circular angles.'),
 ('4','Apply exact rules','Filter on project thresholds, exclude same-NORAD pairs, and preserve occurrence identity.'),
 ('5','Validate & present','Compare blocking against a reference on synthetic data; publish audited summaries to dashboard.')]
for j,(n,h,b) in enumerate(steps):
    x=68+j*232
    box('method step '+n,x,184,204,292,NAVY2)
    circle('method marker '+n,x+18,202,42,TEAL if j==0 else '1D526A')
    txt('method number '+n,x+18,202,42,42,n,16,NAVY if j==0 else WHITE,True,'ctr')
    txt('method title '+n,x+18,267,168,52,h,19,WHITE,True)
    txt('method body '+n,x+18,327,168,126,b,14,LIGHT)
    if j<4:
        line('method connector '+n,x+204,326,28,2,TEAL)
box('threshold band',68,515,1138,111,'14364F')
txt('threshold label',90,529,260,24,'PROJECT-DEFINED SIMILARITY LIMITS',13,TEAL,True)
txt('threshold values',90,560,1060,42,'Epoch ≤ 1 day   ·   Mean motion ≤ 0.05 rev/day   ·   Inclination ≤ 2°   ·   RAAN ≤ 5°   ·   Eccentricity ≤ 0.02',15,WHITE,True)
txt('threshold note',90,600,1060,22,'These are descriptive screening parameters, not universal conjunction or collision-risk limits.',12,MUTED)
slides.append(shapes)

# Slide 4 Working model / video
base('Working model: dashboard walkthrough', 'WORKING MODEL  /  VIDEO DEMONSTRATION',4)
# video placeholder visual
box('video frame',68,150,738,440,'071726')
# inner frame and play button
shapes.append(shape('video outline',87,170,700,400,'none','rect',line='31526A'))
circle('play button',365,296,140,TEAL)
# triangle approximation as text glyph
shapes.append(shape('play glyph',411,331,52,68,'none',text='▶',color=NAVY,size=42,bold=True,align='ctr'))
txt('video placeholder',111,192,652,30,'SCREEN RECORDING PLACEHOLDER',12,TEAL,True,'ctr')
txt('video placeholder sub',132,464,610,42,'Drop a short capture of the Streamlit dashboard here',17,WHITE,True,'ctr')
txt('video duration',132,512,610,26,'Suggested walkthrough: 45–60 seconds',13,MUTED,False,'ctr')
# storyboard
box('story panel',842,150,364,440,NAVY2)
txt('story title',870,176,305,36,'DEMO STORYBOARD',15,GOLD,True)
for j,(t,b) in enumerate([
 ('01  Dataset Explorer','Show coverage, quality flags, and the cleaned view.'),
 ('02  Similarity Analysis','Open the bounded pilot and explain its candidate counts.'),
 ('03  3D Orbit View','Select an object and describe the geometry as illustrative.')]):
    y=232+j*102
    txt('story head '+str(j),870,y,305,30,t,16,TEAL,True)
    txt('story body '+str(j),870,y+34,300,54,b,14,LIGHT)
    if j<2: line('story separator '+str(j),870,y+91,300,1,'31526A')
txt('demo caution',842,602,364,36,'Keep the historical similarity and SGP4 prototype separate.',12,MUTED)
slides.append(shapes)

# Slide 5 conclusion
base('Conclusion: a credible foundation, with clear limits', 'CONCLUSION  /  RESULTS AND NEXT STEP',5)
# left outcome
box('outcome panel',68,154,670,440,NAVY2)
txt('outcomes title',98,180,590,34,'What the project demonstrates',21,TEAL,True)
for j,(head,body) in enumerate([
 ('Data at scale','20.8M source records become a cleaned, quality-audited analytical view.'),
 ('Bounded similarity','A one-day pilot produced 211,933 unique unordered NORAD pairs after exact filters.'),
 ('Reproducible methods','Occurrence identity, deterministic ownership, and validation make runs auditable.')]):
    y=238+j*104
    circle('outcome bullet '+str(j),99,y+5,16,TEAL)
    txt('outcome head '+str(j),128,y,565,28,head,17,WHITE,True)
    txt('outcome body '+str(j),128,y+34,565,52,body,15,LIGHT)
# right limitation and next
box('next panel',774,154,432,440,'14364F')
txt('limit title',804,182,370,28,'LIMITS THAT SHAPE THE CLAIM',14,GOLD,True)
txt('limit body',804,222,370,124,'Similarity is not physical proximity. The bounded SGP4 extension refines geometric minima, but missing covariance and hard-body-radius inputs prevent collision probability.',16,WHITE)
line('next divider',804,369,370,1,'31526A')
txt('next title',804,394,370,28,'NEXT STEP',14,TEAL,True)
txt('next body',804,434,370,104,'Price and validate the full-year workload on managed Spark or institutional HPC before scaling candidate generation.',16,LIGHT)
txt('closing line',68,620,1138,40,'SpaceGuard turns orbital data into traceable analysis while keeping scientific claims inside the evidence.',17,SKY,True)
slides.append(shapes)

# OOXML helpers
def slide_xml(shapes):
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{''.join(shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'''

ctypes='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'''+''.join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1,len(slides)+1))+'''</Types>'''
rels_root='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/></Relationships>'''
pres=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>{''.join(f'<p:sldId id="{256+i}" r:id="rId{i+1}"/>' for i in range(len(slides)))}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:defPPr><a:defRPr lang="en-US"/></a:defPPr></p:defaultTextStyle></p:presentation>'''
presrels='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'''+''.join(f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(len(slides)))+'</Relationships>'
master='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap accent1="39D0C5" accent2="8FD9FF" accent3="FFCF70" accent4="12334D" accent5="A8BDCF" accent6="FF8C8C" bg1="081B2E" tx1="F4F8FC" bg2="0D2942" tx2="DCE9F3" hlink="39D0C5" folHlink="8FD9FF"/><p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'''
masterrels='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>'''
layout='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'''
layoutrels='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>'''
theme='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="SpaceGuard"><a:themeElements><a:clrScheme name="SpaceGuard"><a:dk1><a:srgbClr val="081B2E"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="0D2942"/></a:dk2><a:lt2><a:srgbClr val="F4F8FC"/></a:lt2><a:accent1><a:srgbClr val="39D0C5"/></a:accent1><a:accent2><a:srgbClr val="8FD9FF"/></a:accent2><a:accent3><a:srgbClr val="FFCF70"/></a:accent3><a:accent4><a:srgbClr val="12334D"/></a:accent4><a:accent5><a:srgbClr val="A8BDCF"/></a:accent5><a:accent6><a:srgbClr val="FF8C8C"/></a:accent6><a:hlink><a:srgbClr val="39D0C5"/></a:hlink><a:folHlink><a:srgbClr val="8FD9FF"/></a:folHlink></a:clrScheme><a:fontScheme name="Aptos"><a:majorFont><a:latin typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/></a:minorFont></a:fontScheme><a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'''
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml',ctypes)
    z.writestr('_rels/.rels',rels_root)
    z.writestr('ppt/presentation.xml',pres)
    z.writestr('ppt/_rels/presentation.xml.rels',presrels)
    z.writestr('ppt/slideMasters/slideMaster1.xml',master)
    z.writestr('ppt/slideMasters/_rels/slideMaster1.xml.rels',masterrels)
    z.writestr('ppt/slideLayouts/slideLayout1.xml',layout)
    z.writestr('ppt/slideLayouts/_rels/slideLayout1.xml.rels',layoutrels)
    z.writestr('ppt/theme/theme1.xml',theme)
    for i,ss in enumerate(slides,1):
        z.writestr(f'ppt/slides/slide{i}.xml',slide_xml(ss))
        z.writestr(f'ppt/slides/_rels/slide{i}.xml.rels','''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>''')
print(OUT.resolve())
