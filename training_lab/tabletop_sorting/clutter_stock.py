"""Procedural stock and deterministic placement specifications for a cluttered table."""
import math
import numpy as np

# Nominal full dimensions (mm). Two sizes per profile, with color assigned per layout.
PROFILES = {
    "ball": ("round",32,32,32), "egg": ("round",36,30,30), "olive": ("round",40,27,27),
    "puck": ("round",34,34,20), "oval_puck": ("round",41,29,22), "barrel": ("round",34,34,32),
    "bottle_cap": ("round",34,34,22), "bobbin": ("round",34,34,27), "stadium": ("round",42,27,23),
    "carton": ("box",39,29,25), "triangle": ("box",38,35,23), "trapezoid": ("box",40,31,24),
    "kite": ("box",39,33,24), "hexagon": ("box",37,34,25), "pentagon": ("box",38,37,25),
    "cross": ("box",38,36,24), "elbow": ("box",37,34,24), "tee": ("box",39,35,23),
}
STOCK = {family+"_"+label:(kind,*(round(v*scale,2) for v in (w,d,h)))
         for family,(kind,w,d,h) in PROFILES.items() for label,scale in (("small",.88),("large",1.08))}
FLAT = set(PROFILES)-{"ball","egg","olive","barrel"}
CAM = np.array([.465,-.145,.78])
BENCH_Z = .1


def variant(name):
    return name.partition("__")[0]


def spec(name):
    sku = variant(name)
    if sku in STOCK:
        return STOCK[sku]
    from conveyor_general_stock import EXTRA_STOCK
    return EXTRA_STOCK[sku]


def instance_pool(capacity):
    """One named rigid body per possible copy of each stock variant."""
    copies = (capacity + len(STOCK) - 1) // len(STOCK)
    return [name if i == 0 else f"{name}__{i+1}"
            for i in range(copies) for name in STOCK]


def names_for(count,rng):
    if count < 1:
        raise ValueError("Count must be positive")
    if count > len(STOCK):
        full,remainder=divmod(count,len(STOCK))
        names=instance_pool(full*len(STOCK))
        if remainder:
            names.extend(f"{name}__{full+1}" for name in names_for(remainder,rng))
        return rng.permutation(names).tolist()
    if count == len(STOCK):
        return rng.permutation(list(STOCK)).tolist()
    # Keep the original draw for the historical 16-piece benchmark.
    if count <= len(PROFILES) and count % 2 == 0:
        families=[name for kind in ("round","box") for name in rng.choice(
            [key for key,spec in PROFILES.items() if spec[0]==kind],count//2,replace=False)]
        return rng.permutation([f+"_"+rng.choice(["small","large"]) for f in families]).tolist()
    extra_kind = rng.choice(["round","box"]) if count % 2 else None
    names = []
    for kind in ("round","box"):
        qty = count // 2 + int(kind == extra_kind)
        pool = [family for family,spec in PROFILES.items() if spec[0] == kind]
        families = rng.permutation(pool)[:qty]
        first_sizes = {f:rng.choice(["small","large"]) for f in families}
        names.extend(f+"_"+s for f,s in first_sizes.items())
        for f in rng.permutation(families)[:max(0, qty-len(families))]:
            names.append(f+("_large" if first_sizes[f]=="small" else "_small"))
    return rng.permutation(names).tolist()


def include_item(names,item,rng):
    """Keep the count and order distribution while guaranteeing a requested variant."""
    if item is None or item in names:
        return names
    family = item.rsplit("_",1)[0]
    sibling = next((n for n in names if n.rsplit("_",1)[0] == family), None)
    same_kind = [n for n in names if STOCK[n][0] == STOCK[item][0]]
    replaced = sibling or rng.choice(same_kind or names)
    return [item if n == replaced else n for n in names]


def layout(names,seed,stacked):
    rng=np.random.default_rng(seed)
    names=list(names)
    rng.shuffle(names)
    upper_count=len(names)//4 if stacked else 0
    if stacked and len(names)>36:
        upper_count=max(upper_count,len(names)-28)
    supports=[n for n in names if variant(n).rsplit("_",1)[0] in FLAT]
    rng.shuffle(supports)
    upper_count=min(upper_count,len(supports))
    supports=supports[:upper_count]
    upper=[n for n in names if n not in supports][:upper_count]
    rows={}
    bottom=[i for i in names if i not in upper]
    for n in bottom:
        kind,w,d,h=spec(n)
        radius=math.hypot(w,d)/2000 if kind=="box" else max(w,d)/2000
        for _ in range(8000):
            xy=rng.uniform([.275,-.253],[.653,-.045])
            if all(np.linalg.norm(xy-r["xy"])>radius+r["radius"]+.001 for r in rows.values()):
                break
        else:
            # Greedy packing can strand the last object. Repack the whole bottom
            # layer; every target and its assigned support stays in the order.
            rows=repack_bottom(bottom,rng)
            break
        rows[n]=dict(xy=xy.tolist(),radius=radius,z=BENCH_Z+h/2000+.001)
    for n,base in zip(upper,supports):
        pivot=rows[base]
        rows[n]=dict(xy=(np.asarray(pivot["xy"])+rng.uniform(-.004,.004,2)).tolist(),
                     z=pivot["z"]+spec(base)[3]/2000+spec(n)[3]/2000+.003,stack_on=base)
    for n,r in rows.items():
        r.update(yaw=float(rng.uniform(-180,180)),mass_g=float(rng.uniform(13,32)),color=int(rng.integers(6)))
        r.pop("radius",None)
    return rows


def repack_bottom(names,rng):
    def radius(name):
        kind,w,d,_=spec(name)
        return (math.hypot(w,d) if kind=="box" else max(w,d))/2000

    positions=[]
    radii=[]
    ordered=sorted(names,key=radius,reverse=True)
    mode="random_repack"
    for name in ordered:
        candidates=rng.uniform([.275,-.253],[.653,-.045],size=(512,2))
        r=radius(name)
        point=candidates[0]
        if positions:
            margin=np.linalg.norm(candidates[:,None]-np.array(positions),axis=2)-np.array(radii)-r
            gap=margin.min(axis=1)
            best=np.flatnonzero(gap>=max(.001,gap.max()-.003))
            if not len(best):
                mode="jittered_repack"
                slots=np.array([(x,y) for y in np.linspace(-.25,-.048,4)
                                for x in np.linspace(.278,.650,7)])
                if len(ordered)>len(slots):
                    raise ValueError("Bottom layer exceeds the supported 28 positions")
                positions=rng.permutation(slots)[:len(ordered)]+rng.uniform(-.0015,.0015,(len(ordered),2))
                break
            point=candidates[rng.choice(best)]
        positions.append(point)
        radii.append(r)
    return {n:dict(xy=xy.tolist(),z=BENCH_Z+spec(n)[3]/2000+.001,placement=mode)
            for n,xy in zip(ordered,positions)}
