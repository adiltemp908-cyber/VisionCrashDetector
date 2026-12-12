"""Check shared visual landmarks across edited dashcam releases."""
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

import av
import cv2
import numpy as np

from .storage import configure, local, read_json, write_json


def active_picture(gray):
    # Strip constant black/white bars left by different publishers.
    rows = np.flatnonzero(gray.std(axis=1)>7)
    cols = np.flatnonzero(gray.std(axis=0)>7)
    if len(rows)>gray.shape[0]*.45 and len(cols)>gray.shape[1]*.45:
        gray = gray[rows[0]:rows[-1]+1,cols[0]:cols[-1]+1]
    return cv2.resize(gray,(240,144),interpolation=cv2.INTER_AREA)


def appearance(gray):
    small = cv2.resize(gray,(24,16),interpolation=cv2.INTER_AREA).astype(np.float32)
    freq = cv2.dct(small)[:6,:9].flatten()
    freq[0] = 0
    return freq/max(np.linalg.norm(freq),1.)


def inspect(item):
    path,meta=item
    cache=local(".cache/landmarks-v1")/(meta["sha256"]+".npz")
    if not cache.exists():
        sift=cv2.SIFT_create(nfeatures=130)
        descriptor=[]; points=[]; appearances=[]
        with av.open(str(local(path))) as c:
            stream=c.streams.video[0]
            duration=float(stream.duration*stream.time_base) if stream.duration else c.duration/av.time_base
            targets=np.linspace(.04*duration,.94*duration,5)
            origin=None
            for f in c.decode(stream):
                if origin is None:
                    origin=float(f.time)
                if float(f.time)-origin+.00001<targets[len(appearances)]:
                    continue
                w=320; h=max(2,round(w*f.height/f.width))
                gray=active_picture(f.reformat(width=w,height=h,format="gray").to_ndarray())
                appearances.append([appearance(gray),appearance(gray[14:-14,24:-24])])
                keys,desc=sift.detectAndCompute(gray,None)
                xy=np.zeros((130,2),np.float32); ds=np.zeros((130,128),np.uint8)
                if keys:
                    k=min(130,len(keys))
                    xy[:k]=[x.pt for x in keys[:k]]
                    ds[:k]=desc[:k].astype(np.uint8)
                points.append(xy); descriptor.append(ds)
                if len(appearances)==5: break
        if not appearances: raise ValueError("No landmark frames: "+path)
        while len(appearances)<5:
            appearances.append(appearances[-1]); points.append(points[-1]); descriptor.append(descriptor[-1])
        with tempfile.NamedTemporaryFile(dir=cache.parent,suffix=".npz",delete=False) as tmp:
            np.savez(tmp,a=appearances,p=points,d=descriptor)
        os.replace(tmp.name,cache)
    with np.load(cache) as z:
        return z["a"],z["p"],z["d"]


def geometric_match(a,b,features):
    ai,af=a; bi,bf=b
    _,p,d=features[ai]; _,q,e=features[bi]
    amask=p[af,:,0]>0; bmask=q[bf,:,0]>0
    if min(amask.sum(),bmask.sum())<12: return False
    matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(d[af][amask],e[bf][bmask],k=2)
    good=[m for m,n in matches if m.distance<.73*n.distance]
    if len(good)<12: return False
    x=p[af][amask][[m.queryIdx for m in good]]
    y=q[bf][bmask][[m.trainIdx for m in good]]
    _,mask=cv2.findHomography(x,y,cv2.RANSAC,3.0)
    if mask is None or int(mask.sum())<12: return False
    for frame in (x,y):
        pts=frame[mask.ravel().astype(bool)]
        if cv2.contourArea(cv2.convexHull(pts))<240*144*.075 or np.ptp(pts[:,1])<32:
            return False
    return True


def audit(old=None,new=None,output=".cache/expansion-landmark-matches.json"):
    configure()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(41)
    if old is None:
        old={r["path"]:r for r in read_json("data/manifest.json")}
    if new is None:
        new=read_json(".cache/expansion-media.json")
    paths=list(old)+sorted(new)
    rows=old|new
    from .storage import digest
    for path,row in old.items():
        if digest(local(path))!=row["sha256"]:
            raise ValueError("Historical recording changed: "+path)
    local(".cache/landmarks-v1").mkdir(exist_ok=True,parents=True)
    features=[]
    with ThreadPoolExecutor(4) as pool:
        for i,feat in enumerate(pool.map(inspect,((p,rows[p]) for p in paths)),1):
            features.append(feat)
            if i%1000==0: print("Indexed",i,"of",len(paths),flush=True)
    vectors=np.ascontiguousarray(np.stack([v[0] for v in features]).reshape(-1,54))
    index=cv2.flann_Index(vectors,dict(algorithm=1,trees=4))
    candidates={}
    for i in range(len(old),len(paths)):
        ids,dist=index.knnSearch(vectors[i*10:i*10+10],24,params=dict(checks=64))
        matches={}
        for frame,(ids_row,dist_row) in enumerate(zip(ids,dist)):
            for idx,distance in zip(ids_row,dist_row):
                j=int(idx)//10
                if j==i or distance>.38: continue
                pair=(frame//2,(int(idx)%10)//2)
                options=matches.setdefault(j,{})
                options[pair]=min(float(distance),options.get(pair,2.))
        for j,options in matches.items():
            key=tuple(sorted((i,j)))
            best=candidates.setdefault(key,{})
            for pair,dist in options.items():
                f=pair if i==key[0] else pair[::-1]
                best[f]=min(dist,best.get(f,2.))
    def verify(item):
        (a,b),opts=item
        for fa,fb in sorted(opts,key=opts.get)[:3]:
            if geometric_match((a,fa),(b,fb),features):
                return paths[a],paths[b]
    edges=[]
    print("Checking",len(candidates),"candidate pairs",flush=True)
    with ThreadPoolExecutor(5) as pool:
        for edge in pool.map(verify,candidates.items()):
            if edge: edges.append(edge)
    write_json(output,edges)
    print("Verified",len(edges),"visual overlaps",flush=True)
    return edges


if __name__=="__main__":
    audit()
