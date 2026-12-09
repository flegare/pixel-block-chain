import glob,hashlib,os,sys,json
from PIL import Image
D=os.environ.get('PBC_CORPUS','corpus')
dirs=['hdrplus','fivek_autre_canal','fivek_confirmation_continu','fivek_recup','fivek_sans_oracle','fivek_serie4']
seen={};rows=[]
for d in dirs:
    for f in sorted(glob.glob(f'{D}/{d}/crops/*.png')):
        h=hashlib.sha256(open(f,'rb').read()).hexdigest()
        im=Image.open(f); w,hh=im.size
        dup=h in seen
        rows.append(dict(subdir=d,name=os.path.basename(f),path=f,sha256=h,W=w,H=hh,duplicate_of=seen.get(h),mode=im.mode))
        seen.setdefault(h,f'{d}/{os.path.basename(f)}')
json.dump(rows,open(sys.argv[1],'w'),indent=0)
import collections
for d in dirs:
    r=[x for x in rows if x['subdir']==d]; u=[x for x in r if not x['duplicate_of']]
    ws=[x['W'] for x in r];hs=[x['H'] for x in r]
    print(d,len(r),'distinct-new',len(u),'W',min(ws),max(ws),'H',min(hs),max(hs),collections.Counter(x['mode'] for x in r))
print('total',len(rows),'distinct',len(seen))
