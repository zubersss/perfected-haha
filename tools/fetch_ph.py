# Fetch CC0 assets from Poly Haven: fetch_ph.py <outdir> id:res ...
import sys,json,os,urllib.request,concurrent.futures as cf
out=sys.argv[1]
def get(u):
    r=urllib.request.Request(u,headers={'User-Agent':'asset-fetch/1.0'});return urllib.request.urlopen(r,timeout=90).read()
jobs=[]
for a in sys.argv[2:]:
    i,res=a.split(':');f=json.loads(get('https://api.polyhaven.com/files/'+i));d=os.path.join(out,i);os.makedirs(d,exist_ok=True)
    if 'gltf' in f:
        g=f['gltf'][res]['gltf'];jobs.append((g['url'],os.path.join(d,i+'.gltf')))
        for p,v in g['include'].items():jobs.append((v['url'],os.path.join(d,p)))
    else:
        for m in ('Diffuse','nor_gl','Rough','AO','Displacement'):
            if m in f:
                fm='png' if m=='Displacement' and 'png' in f[m][res] else 'jpg';jobs.append((f[m][res][fm]['url'],os.path.join(d,m+'.'+fm)))
def run(j):
    u,p=j
    if os.path.exists(p):return 0
    os.makedirs(os.path.dirname(p),exist_ok=True);b=get(u);open(p,'wb').write(b);return len(b)
with cf.ThreadPoolExecutor(8) as ex:n=sum(ex.map(run,jobs))
print(len(jobs),'files',round(n/1e6,1),'MB')
