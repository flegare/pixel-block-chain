import json,glob,csv,math,collections,sys
W=sys.argv[1]
R=[]
for f in sorted(glob.glob(W+'/out/raw_shard*.jsonl')):
    R+=[json.loads(l) for l in open(f)]
skips=[r for r in R if r['measure']=='skip']; R=[r for r in R if r['measure']!='skip']
json.dump(R,open(W+'/out/raw_all.json','w'))
def binom_cdf(k,n,p): return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
def cp(k,n):
    lo=0.0 if k==0 else None
    def bis(f,a,b):
        for _ in range(100):
            m=(a+b)/2
            if f(m): b=m
            else: a=m
        return (a+b)/2
    up=1.0 if k==n else bis(lambda p: binom_cdf(k,n,p)<0.025,0,1)
    if k>0: lo=bis(lambda p: (1-binom_cdf(k-1,n,p))>0.025,0,1)
    return lo,up
out={}
for m in ('M1','M2','M2b'):
    rs=[r for r in R if r['measure']==m]
    o={}
    o['images']=len({r['image'] for r in rs}); o['crops']=len(rs)
    o['gt']=sum(r['n_gt'] for r in rs); o['gt_recovered']=sum(r['green_in_gt'] for r in rs)
    o['gt_missed']=sum(r['gt_missed'] for r in rs)
    o['crops_gt_gt0']=sum(1 for r in rs if r['n_gt']>0)
    o['green_total']=sum(r['n_green'] for r in rs)
    ex=[(r,e) for r in rs for e in r['green_extra']]
    o['green_outside_gt']=len(ex); o['crops_with_green_outside_gt']=len({(r['image'],r['k']) for r,e in ex})
    trunc=[(r,e) for r,e in ex if e['in_grid'] and e['intersects'] and (e['miss_w'] or e['miss_h'])]
    other=[(r,e) for r,e in ex if (r,e) not in trunc]
    o['green_outside_gt_truncated_edge']=len(trunc); o['green_outside_gt_other']=len(other)
    o['truncated_missing_px']=sorted([(e['miss_w'],e['miss_h']) for r,e in trunc])
    o['other_detail']=[dict(image=r['image'],measure=m,k=r['k'],crop=[r['x0'],r['y0'],r['cw'],r['ch']],**e) for r,e in other]
    o['crops_no_geometry']=sum(1 for r in rs if r['geo'] is None)
    o['crops_no_geometry_gt_gt0']=sum(1 for r in rs if r['geo'] is None and r['n_gt']>0)
    o['crops_geo_inexact']=sum(1 for r in rs if r['geo'] is not None and not r['geo_exact'])
    o['crops_geo_inexact_gt_gt0']=sum(1 for r in rs if r['geo'] is not None and not r['geo_exact'] and r['n_gt']>0)
    o['crops_geo_exact']=sum(1 for r in rs if r['geo_exact'])
    o['crops_set_equal_gt']=sum(1 for r in rs if r['gt_missed']==0 and r['n_green']==r['green_in_gt'])
    o['std_green']=sum(r['std'] for r in rs) if m=='M1' else None
    o['conflicts']=sum(r['conflicts'] for r in rs)
    t=[r['t']*1000 for r in rs]; o['t_mean_ms']=sum(t)/len(t); ts=sorted(t); o['t_median_ms']=ts[len(ts)//2]; o['t_p95_ms']=ts[int(.95*len(ts))]
    o['dims']=sorted({(r['W'],r['H']) for r in rs})
    # CI
    n_t=o['green_total']; n_c=o['crops']
    o['ci_false_real_tiles']=dict(k=len(other),n=max(n_t,1),cp95=cp(len(other),max(n_t,1)))
    o['ci_false_real_crops']=dict(k=len({(r['image'],r['k']) for r,e in other}),n=n_c,cp95=cp(len({(r['image'],r['k']) for r,e in other}),n_c))
    o['ci_any_green_outside_gt_crops']=dict(k=o['crops_with_green_outside_gt'],n=n_c,cp95=cp(o['crops_with_green_outside_gt'],n_c))
    o['ci_any_green_outside_gt_tiles']=dict(k=len(ex),n=max(n_t,1),cp95=cp(len(ex),max(n_t,1)))
    out[m]=o
    with open(f'{W}/out/{m}.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['image','k','W','H','x0','y0','cw','ch','n_gt','n_green','green_in_gt','gt_missed','n_green_outside_gt','geo_none','geo_exact'])
        for r in rs: w.writerow([r['image'],r['k'],r['W'],r['H'],r['x0'],r['y0'],r['cw'],r['ch'],r['n_gt'],r['n_green'],r['green_in_gt'],r['gt_missed'],len(r['green_extra']),r['geo'] is None,r['geo_exact']])
out['skips']=[s['image'] for s in skips]
json.dump(out,open(W+'/out/summary.json','w'),indent=1)
for m in ('M1','M2','M2b'):
    o=out[m]; print(m,{k:v for k,v in o.items() if k not in('truncated_missing_px','dims')})
