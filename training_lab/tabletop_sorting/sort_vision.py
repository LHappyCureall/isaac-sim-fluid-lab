"""Shape-only classifier and camera-to-table fit for the six pickup stations."""
import math
import numpy as np
from scipy import ndimage

PADS = np.array([[x, y] for y in (-.205, -.085) for x in (.335, .455, .575)])
BINS = {"round": (.335, .171), "box": (.575, .171)}
# Width, depth, height in millimetres; nominal mass in grams.
CATALOG = {
    "baseball": ("round", 42, 42, 42, 25), "orange": ("round", 46, 45, 44, 33),
    "apple": ("round", 45, 43, 40, 31), "pingpong": ("round", 38, 38, 38, 5),
    "lime": ("round", 47, 37, 36, 25), "plum": ("round", 40, 36, 41, 27),
    "brick_2x2": ("box", 34, 34, 27, 20), "brick_2x3": ("box", 49, 33, 27, 26),
    "brick_1x2": ("box", 39, 23, 26, 15), "eraser": ("box", 44, 28, 24, 25),
    "small_carton": ("box", 46, 37, 39, 22), "wood_block": ("box", 40, 30, 34, 30),
}
PALETTE = [(1.,.025,.04),(.025,.62,.04),(.04,.16,.95),(.82,.04,.68),(.95,.25,.015),(.03,.73,.84)]


def layout(pair_seed, half):
    names = np.random.default_rng(pair_seed).permutation(list(CATALOG))[6*half:6*half+6]
    rng = np.random.default_rng([pair_seed,half,37])
    colors = rng.permutation(6)
    items = []
    for name, pad, color in zip(names.tolist(), PADS, colors):
        items.append(dict(name=name, xy=(pad+rng.uniform(-.006,.006,2)).tolist(),
                          yaw=float(rng.uniform(-22,22)), mass_g=CATALOG[name][4]*float(rng.uniform(.85,1.15)),
                          color=int(color)))
    return items


def observe(rgb):
    arr=rgb[:,:,:3].astype(float)
    chroma=(arr.max(2)>65)&((arr.max(2)-arr.min(2))>50)&(arr.max(2)>1.48*arr.min(2)+12)
    views=[]
    h,w=chroma.shape
    for x,y in PADS:
        u=int(w/2+(x-.465)*w/.64)
        v=int(h/2-(y+.145)*w/.64)
        x0,y0=u-36,v-36
        crop=chroma[y0:v+37,x0:u+37]
        labels,count=ndimage.label(crop)
        if not count:
            views.append(None)
            continue
        mask=ndimage.binary_fill_holes(labels==1+np.argmax(np.bincount(labels.ravel())[1:]))
        yy,xx=np.nonzero(mask)
        if len(xx)<100 or np.any((xx==0)|(xx==72)|(yy==0)|(yy==72)):
            views.append(None)
            continue
        points=np.c_[xx-xx.mean(),yy-yy.mean()]
        areas=[]
        for a in np.linspace(0,np.pi/2,46):
            rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            lengths=np.ptp(points@rot,axis=0)+1
            areas.append(float(np.prod(lengths)))
        eig=np.linalg.eigvalsh(points.T@points/len(points))
        unit=points@np.linalg.inv(np.linalg.cholesky(points.T@points/len(points))).T
        radius=np.linalg.norm(unit,axis=1)
        views.append(dict(pixel=[float(xx.mean()+x0),float(yy.mean()+y0)],
                          shape=[float(len(xx)/min(areas)),float(np.quantile(radius,.98)),float(np.mean(radius**4))],
                          aspect=float(math.sqrt(eig[-1]/eig[0]))))
    return views


def fit(samples):
    x=np.array([s["shape"] for s in samples])
    pix=np.array([[*s["pixel"],1] for s in samples])
    targets=np.array([s["xy"] for s in samples])
    weights,_,rank,_=np.linalg.lstsq(pix,targets,rcond=None)
    if rank!=3 or len(set(s["bin"] for s in samples))!=2:
        raise ValueError("Incomplete training observations")
    # Store a small labelled prototype per product instead of raw frames.
    prototypes=[]
    for name in sorted(CATALOG):
        group=[s["shape"] for s in samples if s["name"]==name]
        if not group:
            raise ValueError("No training silhouettes for "+name)
        prototypes.append(dict(shape=np.median(group,axis=0).tolist(),bin=CATALOG[name][0]))
    return dict(scale=np.maximum(x.std(0),.001).tolist(), prototypes=prototypes, affine=weights.tolist())


def infer(view,model):
    def dist(p):
        return np.linalg.norm((np.array(view["shape"])-p["shape"])/model["scale"])
    label=min(model["prototypes"],key=dist)["bin"]
    return label, np.r_[view["pixel"],1.]@np.asarray(model["affine"])
