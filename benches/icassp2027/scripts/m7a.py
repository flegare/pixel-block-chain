import sys, glob
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib2 import *
from multiprocessing import Pool
N=64
def pick():
    ps=sorted(glob.glob(IMGDIR+'/*.png'))
    rng=np.random.default_rng(seed32('icassp-limites-7a-selection'))
    idx=sorted(rng.choice(len(ps),60,replace=False).tolist())
    return [ps[i] for i in idx]
def work(p):
    name=os.path.basename(p); a=load_rgb(p); e=enc_img(a); H,W=e.shape[:2]
    rects,grid=tile_rects(W,H); cols,rows,tw,th=grid
    rng=np.random.default_rng(seed32('A:'+name)); out=[]
    for i in range(N):
        cw=int(round(math.exp(rng.uniform(math.log(min(tw,W)),math.log(W)))))
        ch=int(round(math.exp(rng.uniform(math.log(min(th,H)),math.log(H)))))
        cw=min(cw,W); ch=min(ch,H)
        x0=int(rng.integers(0,W-cw+1)); y0=int(rng.integers(0,H-ch+1))
        r=measure(e,x0,y0,cw,ch,rects,grid); r.update(image=name,i=i); out.append(r)
    return out
if __name__=='__main__':
    ps=pick()
    with Pool(3) as pl: res=pl.map(work,ps,chunksize=2)
    recs=[r for o in res for r in o]
    with open(HERE+'/out/7a_raw.jsonl','w') as f:
        for r in recs: f.write(json.dumps(r)+'\n')
    s=summarize(recs); s['images']=[os.path.basename(p) for p in ps]
    json.dump(s,open(HERE+'/out/7a_summary.json','w'),indent=1)
    print(json.dumps({k:v for k,v in s.items() if k!='images'},indent=1))
