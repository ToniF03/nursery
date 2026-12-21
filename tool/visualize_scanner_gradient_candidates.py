#!/usr/bin/env python3
"""Overlay GT and initial scanner boundaries with strongest nearby Sobel candidates."""
import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

DOC_IDS = ("nursing_0002", "vitals_0017", "medication_0027")

def point_xy(p):
    if isinstance(p, dict):
        if "x" in p and "y" in p: return float(p["x"]), float(p["y"])
        if "X" in p and "Y" in p: return float(p["X"]), float(p["Y"])
    if isinstance(p, (list, tuple)) and len(p) >= 2: return float(p[0]), float(p[1])
    raise ValueError(f"Unsupported point: {p!r}")

def polygon_points(v):
    if isinstance(v, dict):
        for k in ("points","corners","polygon","vertices","visible_ground_truth_polygon"):
            if k in v: return polygon_points(v[k])
        for keys in (("topLeft","topRight","bottomRight","bottomLeft"),
                     ("top_left","top_right","bottom_right","bottom_left")):
            if all(k in v for k in keys): return [point_xy(v[k]) for k in keys]
    if isinstance(v, list): return [point_xy(x) for x in v]
    raise ValueError(f"Unsupported polygon format: {v!r}")

def load_jsonl(path):
    out={}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r=json.loads(line); k=r.get("document_id",r.get("id",r.get("sample_id")))
            if k is not None: out[str(k)]=r
    return out

def load_report(path):
    data=json.loads(path.read_text(encoding="utf-8"))
    rows=data if isinstance(data,list) else data.get("documents",data.get("results",[]))
    if isinstance(rows,dict): return {str(k):v for k,v in rows.items()}
    out={}
    for r in rows:
        k=r.get("document_id",r.get("id",r.get("sample_id")))
        if k is not None: out[str(k)]=r
    return out

def gt_poly(r):
    for k in ("visible_ground_truth_polygon","corners","points","polygon","vertices","ground_truth"):
        if k in r: return polygon_points(r[k])
    raise ValueError(f"No GT polygon. Keys: {list(r)}")

def det_poly(r):
    for k in ("initial_corners","initialCorners","corners","initial_detection"):
        if k in r: return polygon_points(r[k])
    raise ValueError(f"No initial corners. Keys: {list(r)}")

def peaks_for_edge(mag, poly, radius, n):
    h,w=mag.shape; offsets=np.arange(-radius,radius+1); result=[]
    for si,a in enumerate(poly):
        b=poly[(si+1)%len(poly)]; dx,dy=b[0]-a[0],b[1]-a[1]
        length=math.hypot(dx,dy)
        if length<1: continue
        nx,ny=-dy/length,dx/length
        for sample,t in enumerate(np.linspace(.02,.98,n)):
            x,y=a[0]+t*dx,a[1]+t*dy
            xs=np.rint(x+offsets*nx).astype(int); ys=np.rint(y+offsets*ny).astype(int)
            valid=(xs>=0)&(xs<w)&(ys>=0)&(ys<h)
            if not np.any(valid): continue
            vals=mag[ys[valid],xs[valid]].astype(float); offs=offsets[valid]
            j=int(np.argmax(vals)); off=int(offs[j])
            result.append(dict(side=si,x=float(x+off*nx),y=float(y+off*ny),
                               strength=float(vals[j]),offset=off))
    return result

def setup(ax,mag,title):
    vmax=max(80,float(np.percentile(mag,99.5)))
    ax.imshow(mag,cmap="gray",vmin=0,vmax=vmax,origin="upper")
    ax.set_title(title,fontsize=10); ax.set_aspect("equal")
    ax.set_xlim(0,mag.shape[1]-1); ax.set_ylim(mag.shape[0]-1,0)
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")

def boundary(ax,poly,color,label):
    p=np.asarray(poly); p=np.vstack([p,p[0]])
    ax.plot(p[:,0],p[:,1],color=color,lw=2,label=label,zorder=5)
    ax.scatter(p[:-1,0],p[:-1,1],color=color,s=20,edgecolors="white",zorder=6)

def draw_peaks(ax,pts,cmap,label,threshold):
    q=[p for p in pts if p["strength"]>=threshold]
    if q:
        ax.scatter([p["x"] for p in q],[p["y"] for p in q],
                   c=[p["strength"] for p in q],cmap=cmap,
                   vmin=threshold,vmax=max(160,threshold+1),
                   s=12,alpha=.8,label=label,zorder=3)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sobel-dir",type=Path,default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test"))
    ap.add_argument("--report",type=Path,default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"))
    ap.add_argument("--ground-truth",type=Path,default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl"))
    ap.add_argument("--output-dir",type=Path,default=None)
    ap.add_argument("--radius",type=int,default=30); ap.add_argument("--samples",type=int,default=160)
    ap.add_argument("--min-strength",type=float,default=80)
    ap.add_argument("--documents",nargs="*",default=list(DOC_IDS))
    a=ap.parse_args(); out=a.output_dir or a.sobel_dir/"gradient_candidate_visualizations"
    out.mkdir(parents=True,exist_ok=True)
    gt=load_jsonl(a.ground_truth); report=load_report(a.report)
    contact,axs=plt.subplots(len(a.documents),2,figsize=(14,5*len(a.documents)),squeeze=False)
    for ri,did in enumerate(a.documents):
        if did not in gt or did not in report: raise SystemExit(f"Missing report/GT record: {did}")
        ip=a.sobel_dir/did/"sobel_magnitude.png"
        if not ip.exists(): raise SystemExit(f"Missing image: {ip}")
        mag=np.asarray(Image.open(ip).convert("L"))
        gp=gt_poly(gt[did]); dp=det_poly(report[did])
        gpk=peaks_for_edge(mag,gp,a.radius,a.samples)
        dpk=peaks_for_edge(mag,dp,a.radius,a.samples)
        fig,ax=plt.subplots(1,3,figsize=(20,7))
        for axis,title,poly,pk,col in (
            (ax[0],"Ground truth + nearby peaks",gp,gpk,"#00e676"),
            (ax[1],"Initial detection + nearby peaks",dp,dpk,"#ff5252")):
            setup(axis,mag,f"{did} — {title}"); boundary(axis,poly,col,"boundary")
            draw_peaks(axis,pk,"turbo","strongest-gradient candidates",a.min_strength)
            axis.legend(loc="lower right",fontsize=8)
        setup(ax[2],mag,f"{did} — combined overlay")
        boundary(ax[2],gp,"#00e676","ground truth")
        boundary(ax[2],dp,"#ff5252","initial detection")
        draw_peaks(ax[2],gpk,"winter","GT candidates",a.min_strength)
        draw_peaks(ax[2],dpk,"autumn","detection candidates",a.min_strength)
        ax[2].legend(loc="lower right",fontsize=8)
        fig.suptitle(f"{did} | search ±{a.radius}px | displayed peaks ≥{a.min_strength}")
        fig.tight_layout(); dest=out/f"{did}_gradient_overlay.png"
        fig.savefig(dest,dpi=170); plt.close(fig); print(f"Saved: {dest}")

        axis=axs[ri,0]; setup(axis,mag,f"{did} — GT (green) / detection (red)")
        boundary(axis,gp,"#00e676","ground truth"); boundary(axis,dp,"#ff5252","initial detection")
        draw_peaks(axis,gpk,"winter","GT candidates",a.min_strength)
        draw_peaks(axis,dpk,"autumn","detection candidates",a.min_strength)
        axis.legend(loc="lower right",fontsize=7)
        axis=axs[ri,1]; setup(axis,mag,f"{did} — peak locations")
        for pts,marker,cmap,label in ((gpk,"o","winter","GT"),(dpk,"x","autumn","detection")):
            q=[p for p in pts if p["strength"]>=a.min_strength]
            if q: axis.scatter([p["x"] for p in q],[p["y"] for p in q],
                               c=[p["strength"] for p in q],cmap=cmap,
                               vmin=a.min_strength,vmax=max(160,a.min_strength+1),
                               s=13,marker=marker,alpha=.8,label=label)
        axis.legend(loc="lower right",fontsize=7)
    contact.tight_layout(); cp=out/"gradient_overlay_contact_sheet.png"
    contact.savefig(cp,dpi=160); plt.close(contact)
    print(f"Saved: {cp}\nOutput directory: {out}")

if __name__=="__main__": main()
