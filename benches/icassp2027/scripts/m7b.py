import sys, glob, traceback
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))) if (os:=__import__('os')) else None
from lib2 import *
from multiprocessing import Pool
OUT=HERE+'/out/'
ALL=sorted(glob.glob(IMGDIR+'/*.png'))
def by_name(n): return IMGDIR+'/'+n
def dump(fam,recs):
    with open(OUT+f'7b_{fam}_raw.jsonl','w') as f:
        for r in recs: f.write(json.dumps(r)+'\n')
    s=summarize(recs); json.dump(s,open(OUT+f'7b_{fam}_summary.json','w'),indent=1)
    print(fam,json.dumps(s)); return s
def sub(recs,key):
    d={}
    for r in recs: d.setdefault(r[key],[]).append(r)
    return {k:summarize(v) for k,v in d.items()}

# ---------- (i) decalages ----------
I_IMGS=['flowers_cls000.png','flowers_cls011.png','flowers_cls004.png','pets_cls11.png']
def i_task(a):
    name,mode,arg=a
    e=enc_img(load_rgb(by_name(name))); H,W=e.shape[:2]
    rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    cw=2*tw+tw//2; ch=2*th+th//2; out=[]
    if mode=='x':   # decalage x de 1..tw-1, y = 0 (aligne) puis y = th//2
        for dy in (0,th//2):
            for dx in range(1,tw):
                r=measure(e,dx,dy,cw,ch,rects,grid); r.update(image=name,mode='x',dx=dx,dy=dy); out.append(r)
    elif mode=='y':
        for dx in (0,tw//2):
            for dy in range(1,th):
                r=measure(e,dx,dy,cw,ch,rects,grid); r.update(image=name,mode='y',dx=dx,dy=dy); out.append(r)
    elif mode=='xy8':   # grille reguliere pas 8 sur (dx,dy) in 1..s-1
        for dy in range(1,th,8):
            for dx in range(1,tw,8):
                r=measure(e,dx,dy,cw,ch,rects,grid); r.update(image=name,mode='xy8',dx=dx,dy=dy); out.append(r)
    elif mode=='xyfull':  # tous les (dx,dy), une ligne dy par tache
        dy=arg
        for dx in range(1,tw):
            r=measure(e,dx,dy,cw,ch,rects,grid); r.update(image=name,mode='xyfull',dx=dx,dy=dy); out.append(r)
    return out
def fam_i():
    tasks=[(n,m,None) for n in I_IMGS for m in ('x','y','xy8')]
    # balayage 2D complet 1px sur une image : flowers_cls000 (tw=th=125)
    tasks+=[('flowers_cls000.png','xyfull',dy) for dy in range(0,125)]
    with Pool(3) as p: res=p.map(i_task,tasks,chunksize=4)
    recs=[r for o in res for r in o]
    dump('i',recs)
    json.dump(sub(recs,'mode'),open(OUT+'7b_i_bymode.json','w'),indent=1)
    json.dump({n:summarize([r for r in recs if r['image']==n]) for n in I_IMGS},open(OUT+'7b_i_byimage.json','w'),indent=1)

# ---------- (ii) tailles non multiples de 128 ----------
SIZES=[(978,678),(670,500),(670,670),(129,129),(130,200),(191,300),(192,192),(193,257),(255,255),(256,256),(257,300),(320,240),
       (383,500),(384,384),(385,385),(448,320),(500,333),(577,433),(640,480),(700,400),(767,600),(768,768),(769,513),(900,610),
       (1023,700),(1024,768),(1025,769),(1100,800),(1279,719),(1500,1000),(1999,1499),(1996,1496),(1990,1490)]
SRC=['coco_03_outdoor_scene.png','flowers_cls000.png','pets_cls11.png']
def ii_task(a):
    srcn,(Wt,Ht)=a
    src=Image.open(by_name(srcn)).convert('RGB')
    # image test creee par redimensionnement LANCZOS (declare)
    im=src.resize((Wt,Ht),Image.LANCZOS); arr=np.array(im)
    e=enc_img(arr); H,W=e.shape[:2]; rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    nm=f'{srcn}@{Wt}x{Ht}'
    std=verify(e).green_count; ntiles=cols*rows
    rng=np.random.default_rng(seed32('B-ii:'+nm)); out=[]
    for i in range(24):
        cw=int(round(math.exp(rng.uniform(math.log(min(tw,W)),math.log(W))))); ch=int(round(math.exp(rng.uniform(math.log(min(th,H)),math.log(H)))))
        cw=min(cw,W); ch=min(ch,H)
        x0=int(rng.integers(0,W-cw+1)); y0=int(rng.integers(0,H-ch+1))
        r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=nm,i=i,Wt=Wt,Ht=Ht,std_full_green=std,ntiles=ntiles,
            tile_h_ne_w=(tw!=th)); out.append(r)
    return out
def fam_ii():
    tasks=[(s,z) for z in SIZES for s in SRC]
    with Pool(3) as p: res=p.map(ii_task,tasks,chunksize=2)
    recs=[r for o in res for r in o]; dump('ii',recs)
    # controle: verify() complet sans recadrage
    full={}
    for r in recs: full[r['image']]=(r['std_full_green'],r['ntiles'])
    json.dump(dict(full_verify={k:list(v) for k,v in full.items()},bysize={f'{k}':v for k,v in sub([dict(r,key=f"{r['Wt']}x{r['Ht']}") for r in recs],'key').items()}),open(OUT+'7b_ii_bysize.json','w'),indent=1)
    print('full verify mismatches:',[k for k,v in full.items() if v[0]!=v[1]])

# ---------- (iii) bandes ----------
def iii_task(name):
    e=enc_img(load_rgb(by_name(name))); H,W=e.shape[:2]; rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    rng=np.random.default_rng(seed32('B-iii:'+name)); out=[]
    for i in range(40):
        # bande horizontale : exactement UNE rangee de tuiles (alignee en y), x non aligne
        ty=int(rng.integers(0,rows)); ys=ty*th; ye=(ty+1)*th if ty<rows-1 else H
        cw=int(round(rng.uniform(0.4,1.0)*W)); cw=max(cw,min(tw,W)); x0=int(rng.integers(0,W-cw+1))
        r=measure(e,x0,ys,cw,ye-ys,rects,grid); r.update(image=name,kind='row',edge_band=(ty==rows-1),tiles_across=cols,band_idx=ty,tw_ne_th=(tw!=th)); out.append(r)
        # bande verticale : exactement UNE colonne de tuiles
        tx=int(rng.integers(0,cols)); xs=tx*tw; xe=(tx+1)*tw if tx<cols-1 else W
        ch=int(round(rng.uniform(0.4,1.0)*H)); ch=max(ch,min(th,H)); y0=int(rng.integers(0,H-ch+1))
        r=measure(e,xs,y0,xe-xs,ch,rects,grid); r.update(image=name,kind='col',edge_band=(tx==cols-1),tiles_across=rows,band_idx=tx,tw_ne_th=(tw!=th)); out.append(r)
    return out
III_IMGS=lambda: [os.path.basename(p) for p in pick20()]
def pick20():
    c=[p for p in ALL if min(Image.open(p).size)>=300]
    rng=np.random.default_rng(seed32('icassp-limites-7b-sel20'))
    return [c[i] for i in sorted(rng.choice(len(c),20,replace=False).tolist())]
def fam_iii():
    names=III_IMGS()
    with Pool(3) as p: res=p.map(iii_task,names)
    recs=[r for o in res for r in o]; dump('iii',recs)
    d={}
    for r in recs: d.setdefault((r['kind'],r['edge_band'],r['tw_ne_th']),[]).append(r)
    json.dump({str(k):summarize(v) for k,v in d.items()},open(OUT+'7b_iii_split.json','w'),indent=1)
    json.dump(names,open(OUT+'7b_20images.json','w'))

# ---------- (iv) bord ----------
def iv_task(name):
    e=enc_img(load_rgb(by_name(name))); H,W=e.shape[:2]; rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    rng=np.random.default_rng(seed32('B-iv:'+name)); out=[]
    exW=(cols-1)*tw; exH=(rows-1)*th   # zone sans tuiles de bord
    for i in range(30):
        # sans bord : x1<=exW et y1<=exH
        if exW>=tw and exH>=th:
            cw=int(rng.integers(min(tw,exW)//2+tw//2,exW+1)); ch=int(rng.integers(min(th,exH)//2+th//2,exH+1))
            cw=min(cw,exW); ch=min(ch,exH); x0=int(rng.integers(0,exW-cw+1)); y0=int(rng.integers(0,exH-ch+1))
            r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,var='sans_bord'); out.append(r)
        # avec bord droit seulement : x1=W, y1<=exH
        if exH>=th:
            cw=int(rng.integers(tw//2+tw//2,W+1)); ch=int(rng.integers(th//2+th//2,exH+1)); ch=min(ch,exH)
            x0=W-cw; y0=int(rng.integers(0,exH-ch+1))
            r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,var='bord_droit'); out.append(r)
        # bord bas seulement
        if exW>=tw:
            cw=int(rng.integers(tw,exW+1)); ch=int(rng.integers(th,H+1))
            x0=int(rng.integers(0,exW-cw+1)); y0=H-ch
            r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,var='bord_bas'); out.append(r)
        # coin
        cw=int(rng.integers(tw,W+1)); ch=int(rng.integers(th,H+1)); x0=W-cw; y0=H-ch
        r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,var='coin'); out.append(r)
    return out
def fam_iv():
    names=III_IMGS()
    with Pool(3) as p: res=p.map(iv_task,names)
    recs=[r for o in res for r in o]; dump('iv',recs)
    json.dump(sub(recs,'var'),open(OUT+'7b_iv_byvar.json','w'),indent=1)

# ---------- (v) une seule tuile complete ----------
def v_task(name):
    e=enc_img(load_rgb(by_name(name))); H,W=e.shape[:2]; rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    rng=np.random.default_rng(seed32('B-v:'+name)); out=[]
    keys=sorted(rects)
    for i in range(40):
        tx,ty=keys[int(rng.integers(0,len(keys)))]
        a,b,c,d=rects[(tx,ty)]; w,h=c-a,d-b
        # marges: aucune tuile voisine ne doit etre complete -> marge gauche+droite < taille de la voisine (tw) ; on se limite a ml+mr<=tw-1
        if i<8: ml=mr=mt=mb=0                       # exactement la tuile, alignee
        elif i<16: ml,mr,mt,mb=[int(rng.integers(0,3)) for _ in range(4)]   # 0-2 px
        else:
            ml=int(rng.integers(0,tw)); mr=int(rng.integers(0,tw-ml)); mt=int(rng.integers(0,th)); mb=int(rng.integers(0,th-mt))
            mr=min(mr,tw-1-ml) if ml<=tw-1 else 0; mb=min(mb,th-1-mt)
        ml=min(ml,a); mt=min(mt,b); mr=min(mr,W-c); mb=min(mb,H-d)
        x0,y0=a-ml,b-mt; cw,ch=w+ml+mr,h+mt+mb
        r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,tile=[tx,ty],edge_tile=(tx==cols-1 or ty==rows-1),margins=[ml,mr,mt,mb],aligned=(i<8)); out.append(r)
    return out
def fam_v():
    names=III_IMGS()
    with Pool(3) as p: res=p.map(v_task,names)
    recs=[r for o in res for r in o]
    nogt1=[r for r in recs if r['gt']!=1]
    print('crops with gt != 1 (should be 0 normally):',len(nogt1))
    dump('v',recs)
    d={}
    for r in recs: d.setdefault(('aligned' if r['aligned'] else 'marges','edge' if r['edge_tile'] else 'interieure'),[]).append(r)
    json.dump({str(k):summarize(v) for k,v in d.items()},open(OUT+'7b_v_split.json','w'),indent=1)

if __name__=='__main__':
    {'i':fam_i,'ii':fam_ii,'iii':fam_iii,'iv':fam_iv,'v':fam_v}[sys.argv[1]]()
