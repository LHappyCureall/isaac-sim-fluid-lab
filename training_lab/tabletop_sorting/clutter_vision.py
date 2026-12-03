"""Full pickup-area RGB-D detections and supervised shape prototypes. No slot or instance IDs."""
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, distance

from clutter_stock import CAM, STOCK, spec


def silhouette(mask,xx,yy,depth,w,h, *, outline=False):
    ys,xs=np.nonzero(mask)
    if len(xs)<78:
        return None
    u,v=xs+xx,ys+yy
    depths=depth[v,u]
    z=CAM[2]-depths
    points=np.column_stack([xs-xs.mean(),ys-ys.mean()])
    eig,axes=np.linalg.eigh(points.T@points/len(xs))
    if eig[0]<2:
        return None
    aligned=points@axes/np.sqrt(eig)
    radii=np.linalg.norm(aligned,axis=1)
    hull=ConvexHull(points)
    boundary=points[hull.vertices]
    angles=np.arange(36)*np.pi/72
    cs,sn=np.cos(angles),np.sin(angles)
    widths=np.ptp(boundary@np.array([cs,sn]),axis=0)+1
    heights=np.ptp(boundary@np.array([-sn,cs]),axis=0)+1
    # Distance of the outline from a fitted ellipse and its oriented box both
    # help distinguish a regular hexagon from an oblong or a rectangular block.
    phi=(np.arctan2(aligned[:,1],aligned[:,0])+np.pi)%(2*np.pi)
    sector=np.floor(phi*(16/(2*np.pi))).astype(int)
    outer=np.zeros(16)
    np.maximum.at(outer,sector,radii)
    desc=[len(xs)/min(widths*heights),np.quantile(radii,.98),np.mean(radii**4),
          np.std(outer),len(xs)/(hull.volume+hull.area/2+1),np.sqrt(eig[1]/eig[0]),
          (np.quantile(z,.9)-np.quantile(z,.25))*1000]
    x=CAM[0]+(u+.5-w/2)*depths/w
    y=CAM[1]-(v+.5-h/2)*depths/w
    extra = {}
    if outline:
        from conveyor_outline_features import outline_features
        extra['shape_extra_v1'] = outline_features(len(xs), widths, heights, depths, w, aligned[hull.vertices])
    return dict(**extra,xy=[float(x.mean()),float(y.mean())],z=float(np.quantile(z,.90)),shape=list(map(float,desc)),
                major_yaw=float(np.arctan2(-axes[1,1],axes[0,1])),pixels=len(xs),pixel=[float(u.mean()),float(v.mean())])


def split_component(mask):
    # Split a joined same-hue component only when two broad interior peaks
    # have a narrow neck between them. Hidden bodies reappear on later scans.
    dist=ndimage.distance_transform_edt(mask)
    peaks=(dist==ndimage.maximum_filter(dist,size=13)) & (dist>=6.2)
    groups,n=ndimage.label(peaks)
    centers=[]
    for idx in range(1,n+1):
        pos=np.argwhere(groups==idx)
        center=pos[len(pos)//2]
        centers.append((dist[tuple(center)],center))
    selected=[]
    for radius,point in sorted(centers,key=lambda pair:-pair[0]):
        for prev in selected:
            line=np.rint(np.linspace(prev,point,15)).astype(int)
            if np.linalg.norm(prev-point)<14 or dist[line[:,0],line[:,1]].min()>.68*radius:
                break
        else:
            selected.append(point)
    if len(selected)<2:
        return [mask]
    y,x=np.indices(mask.shape)
    closest=np.argmin([(y-p[0])**2+(x-p[1])**2 for p in selected],axis=0)
    return [mask & (closest==i) for i in range(len(selected))]


def observe(rgb,depth,world_roi=None, *, outline=False):
    h,w=depth.shape
    u0 = v0 = 0
    if world_roi is not None:
        # Project both ends of the accepted depth range. Keep global pixel
        # coordinates for backprojection and for all silhouette measurements.
        x0, x1, y0, y1 = world_roi
        us = [w/2 + (x-CAM[0])*w/d for x in (x0,x1) for d in (.44,.68)]
        vs = [h/2 - (y-CAM[1])*w/d for y in (y0,y1) for d in (.44,.68)]
        u0, u1 = max(0,int(np.floor(min(us)))-2), min(w,int(np.ceil(max(us)))+2)
        v0, v1 = max(0,int(np.floor(min(vs)))-2), min(h,int(np.ceil(max(vs)))+2)
        depth_region = depth[v0:v1,u0:u1]
        rgb = rgb[v0:v1,u0:u1]
    else:
        depth_region = depth
    v,u=np.ogrid[v0:v0+depth_region.shape[0],u0:u0+depth_region.shape[1]]
    valid=np.isfinite(depth_region)&(depth_region>.44)&(depth_region<.68)
    d=np.where(valid,depth_region,0.)
    x=CAM[0]+(u+.5-w/2)*d/w
    y=CAM[1]-(v+.5-h/2)*d/w
    area=valid & (x>.202)&(x<.725)&(y>-.288)&(y<.039)&(CAM[2]-d>.109)
    rgb=rgb.astype(float)
    high=rgb.max(2)
    low=rgb.min(2)
    foreground=area&(high-low>45)&(high>65)
    r,g,b=np.moveaxis(rgb,-1,0)
    hue=np.arctan2(np.sqrt(3)*(g-b),2*r-g-b)
    palette=np.deg2rad([0,120,228,307,33,185])
    hue_class=np.argmax(np.cos(hue[:,:,None]-palette),axis=2)
    views=[]
    for i in range(len(palette)):
        mask=foreground & (hue_class==i)
        groups,_=ndimage.label(mask)
        for idx,box in enumerate(ndimage.find_objects(groups),1):
            if box is None:
                continue
            part=groups[box]==idx
            if part.sum()<78:
                continue
            solid=ndimage.binary_fill_holes(part)
            for component in split_component(np.pad(solid,1)):
                result=silhouette(component[1:-1,1:-1],u0+box[1].start,v0+box[0].start,depth,w,h,outline=outline)
                if result:
                    views.append(result)
    return views


def associate(views,names,poses):
    """Referee only. One-to-one assignment; reject ambiguous long matches."""
    if not views or not names:
        return []
    xy=np.asarray([v["xy"] for v in views])
    err=distance.cdist(xy,poses[:,:2])
    truth_top=poses[:,2]+np.array([spec(n)[3] for n in names])/2000
    dz=abs(np.asarray([v["z"] for v in views])[:,None]-truth_top)
    valid=(err<=.024)&(dz<=.024)
    ii,jj=linear_sum_assignment(np.where(valid,err+.8*dz,2.))
    return [(int(i),names[j],float(err[i,j])) for i,j in zip(ii,jj) if valid[i,j]]


def fit(samples,k):
    desc=np.array([v["shape"] for v in samples])
    scale=np.maximum(np.std(desc,axis=0),[.025,.065,.15,.04,.025,.20,1.5])
    return dict(k=k,scale=scale.tolist(),training=[dict(shape=v["shape"],bin=STOCK[v["name"]][0],
                height_mm=STOCK[v["name"]][3]) for v in samples])


def infer(view,model,feature_matrix=None):
    rows=model["training"]
    x=feature_matrix if feature_matrix is not None else np.array([v["shape"] for v in rows])
    observed = view["shape"]
    if "height_reference_z_m" in model:
        height_mm = 1000.0 * (view["z"] - model["height_reference_z_m"])
        if not np.isfinite(height_mm):
            raise ValueError("Non-finite RGB-D surface height at the pickup station")
        observed = np.append(observed, height_mm)
    d=np.linalg.norm((x-observed)/model["scale"],axis=1)
    idx=np.argsort(d)[:model["k"]]
    weights=1/(.25+d[idx])
    vote=sum(w for w,i in zip(weights,idx) if rows[i]["bin"]=="round")/sum(weights)
    height=float(np.average([rows[i]["height_mm"] for i in idx],weights=weights))
    parent = ("round" if vote>=.5 else "box"),height,abs(vote-.5)*2
    if "refined" in model and "shape_extra_v1" in view and "z" in view:
        from conveyor_refined_vision import infer_refined
        return infer_refined(view, model, parent)
    return parent


def choose(views,model,policy,history,feature_matrix=None):
    if not views:
        return None
    xy=np.array([v["xy"] for v in views])
    gaps=distance.cdist(xy,xy)
    np.fill_diagonal(gaps,np.inf)
    scores=[]
    predictions=[]
    for i,v in enumerate(views):
        prediction=infer(v,model,feature_matrix)
        predictions.append(prediction)
        clearance=min(float(gaps[i].min()),.095)/.095
        elevation=np.clip((v["z"]-.135)/.035,0,1.8)
        recent=sum(np.linalg.norm(xy[i]-p)<.015 for p in history[-5:])
        score=clearance+(.35 if policy=="clearance" else 2.1)*elevation+.12*prediction[2]-2*recent
        scores.append(score)
    idx=int(np.argmax(scores))
    return idx,predictions[idx]
