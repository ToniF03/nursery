#!/usr/bin/env python3
"""
Evaluate scanner detections against the *visible physical page edges*.

Uses:
  - documents_test.jsonl (source dimensions and rotation)
  - gradient_refinement_report.json (initial four-corner detection)
  - geometry_test_ground_truth.jsonl (stored visible polygon, cross-check only)

Metrics:
  - visible_area_iou: polygon overlap against the clipped page polygon
  - visible_edge_distance: distance from sampled visible physical page-edge
    points to the nearest detected quadrilateral segment
  - visible_original_corner_error: nearest detected corner distance, only for
    original page corners that remain inside the image

Important: image-frame clipping edges are NOT treated as physical page edges.
This is a diagnostic evaluator, not production scanner logic.
"""
from __future__ import annotations
import argparse, json, math, csv
from pathlib import Path
import numpy as np


DATASET=Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT=DATASET/"scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_REPORT=DATASET/"scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"


def rotate_point(x,y,w,h,angle):
    cx,cy=w/2.0,h/2.0
    t=math.radians(angle); c,s=math.cos(t),math.sin(t)
    dx,dy=x-cx,y-cy
    return (cx+c*dx+s*dy,cy-s*dx+c*dy)


def clip_segment(a,b,w,h):
    """Liang-Barsky clip to [0,w-1] x [0,h-1]."""
    dx,dy=b[0]-a[0],b[1]-a[1]
    p=(-dx,dx,-dy,dy)
    q=(a[0],w-1-a[0],a[1],h-1-a[1])
    u0,u1=0.0,1.0
    for pi,qi in zip(p,q):
        if abs(pi)<1e-12:
            if qi<0: return None
            continue
        t=qi/pi
        if pi<0: u0=max(u0,t)
        else: u1=min(u1,t)
        if u0>u1: return None
    return ((a[0]+u0*dx,a[1]+u0*dy),
            (a[0]+u1*dx,a[1]+u1*dy),u0,u1)


def clip_poly(poly,w,h):
    def clip_edge(points,inside,intersect):
        if not points:return []
        out=[]; prev=points[-1]; pin=inside(prev)
        for cur in points:
            cin=inside(cur)
            if cin:
                if not pin:out.append(intersect(prev,cur))
                out.append(cur)
            elif pin:out.append(intersect(prev,cur))
            prev,pin=cur,cin
        return out
    def ix(a,b,x):
        d=b[0]-a[0]; t=0 if abs(d)<1e-12 else (x-a[0])/d
        return (x,a[1]+t*(b[1]-a[1]))
    def iy(a,b,y):
        d=b[1]-a[1]; t=0 if abs(d)<1e-12 else (y-a[1])/d
        return (a[0]+t*(b[0]-a[0]),y)
    out=list(poly)
    out=clip_edge(out,lambda p:p[0]>=0,lambda a,b:ix(a,b,0))
    out=clip_edge(out,lambda p:p[0]<=w-1,lambda a,b:ix(a,b,w-1))
    out=clip_edge(out,lambda p:p[1]>=0,lambda a,b:iy(a,b,0))
    out=clip_edge(out,lambda p:p[1]<=h-1,lambda a,b:iy(a,b,h-1))
    return out


def area(poly):
    if len(poly)<3:return 0.0
    return abs(sum(poly[i][0]*poly[(i+1)%len(poly)][1]-
                   poly[(i+1)%len(poly)][0]*poly[i][1]
                   for i in range(len(poly)))*.5)


def signed_area(poly):
    if len(poly)<3:return 0.0
    return sum(poly[i][0]*poly[(i+1)%len(poly)][1]-
               poly[(i+1)%len(poly)][0]*poly[i][1]
               for i in range(len(poly)))*.5


def intersect_convex(subject,clip):
    out=list(subject)
    cp=list(clip)
    if signed_area(cp)<0:cp.reverse()
    for i,a in enumerate(cp):
        b=cp[(i+1)%len(cp)]
        def inside(p):
            return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])>=-1e-8
        def inter(p,q):
            dx1,dy1=q[0]-p[0],q[1]-p[1]
            dx2,dy2=b[0]-a[0],b[1]-a[1]
            den=dx1*dy2-dy1*dx2
            if abs(den)<1e-12:return q
            t=((a[0]-p[0])*dy2-(a[1]-p[1])*dx2)/den
            return (p[0]+t*dx1,p[1]+t*dy1)
        if not out:break
        new=[];prev=out[-1];pin=inside(prev)
        for cur in out:
            cin=inside(cur)
            if cin:
                if not pin:new.append(inter(prev,cur))
                new.append(cur)
            elif pin:new.append(inter(prev,cur))
            prev,pin=cur,cin
        out=new
    return out


def iou(a,b):
    if len(a)<3 or len(b)<3:return 0.0
    inter=area(intersect_convex(a,b))
    union=area(a)+area(b)-inter
    return inter/union if union>0 else 0.0


def point_segment_distance(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    den=dx*dx+dy*dy
    if den<1e-12:return math.dist(p,a)
    t=max(0.0,min(1.0,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den))
    q=(a[0]+t*dx,a[1]+t*dy)
    return math.dist(p,q)


def load_jsonl(path):
    out={}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r=json.loads(line);out[str(r["document_id"])]=r
    return out


def detection_points(row):
    c=row["initial_corners"]
    keys=("top_left","top_right","bottom_right","bottom_left")
    if all(k in c for k in keys):
        return [(float(c[k]["x"]),float(c[k]["y"])) for k in keys]
    keys=("topLeft","topRight","bottomRight","bottomLeft")
    if all(k in c for k in keys):
        return [(float(c[k]["x"]),float(c[k]["y"])) for k in keys]
    if isinstance(c,list):return [(float(p[0]),float(p[1])) for p in c]
    raise ValueError(f"Unknown initial_corners format: {c}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset-dir",type=Path,default=DATASET)
    ap.add_argument("--manifest",type=Path,default=None)
    ap.add_argument("--ground-truth",type=Path,default=DEFAULT_GT)
    ap.add_argument("--report",type=Path,default=DEFAULT_REPORT)
    ap.add_argument("--output-dir",type=Path,default=None)
    args=ap.parse_args()
    manifest=args.manifest or args.dataset_dir/"documents_test.jsonl"
    out=args.output_dir or args.dataset_dir/"scanner_geometry_audit"/"visible_edge_evaluation"
    out.mkdir(parents=True,exist_ok=True)
    docs=load_jsonl(manifest); gts=load_jsonl(args.ground_truth)
    report=json.loads(args.report.read_text(encoding="utf-8"))
    rows=report if isinstance(report,list) else report.get("documents",report.get("results",[]))
    if isinstance(rows,dict):reports={str(k):v for k,v in rows.items()}
    else:reports={str(r["document_id"]):r for r in rows}
    ids=sorted(set(docs)&set(gts)&set(reports))
    if not ids:raise SystemExit("No matching document IDs across manifest, GT and report.")
    output=[]
    for did in ids:
        m,g,r=docs[did],gts[did],reports[did]
        w,h=int(m["width"]),int(m["height"])
        angle=float((m.get("transform") or {}).get("rotation_deg",0.0))
        physical=[rotate_point(0,0,w,h,angle),
                  rotate_point(w-1,0,w,h,angle),
                  rotate_point(w-1,h-1,w,h,angle),
                  rotate_point(0,h-1,w,h,angle)]
        visible=clip_poly(physical,w,h)
        stored=[(float(p[0]),float(p[1])) for p in g["visible_ground_truth_polygon"]]
        det_small=detection_points(r)
        rw,rh=int(r.get("image_width",w)),int(r.get("image_height",h))
        sx=(w-1)/max(1,rw-1);sy=(h-1)/max(1,rh-1)
        det=[(x*sx,y*sy) for x,y in det_small]
        det_clipped=clip_poly(det,w,h)
        # Sample only physical page edges after clipping; never sample image-frame edges.
        edge_values=[]
        side_rows=[]
        for si,a in enumerate(physical):
            b=physical[(si+1)%4]
            clipped=clip_segment(a,b,w,h)
            if clipped is None:
                side_rows.append({"side":si,"status":"outside","visible_fraction":0.0,
                                  "samples":0,"mean_distance_px":None,"p90_distance_px":None})
                continue
            ca,cb,u0,u1=clipped
            frac=max(0.0,min(1.0,u1-u0))
            status="visible" if frac>=.999999 else "partially_clipped"
            pts=[(ca[0]+t*(cb[0]-ca[0]),ca[1]+t*(cb[1]-ca[1]))
                 for t in np.linspace(0,1,max(2,int(math.ceil(math.dist(ca,cb)/8))+1))]
            distances=[min(point_segment_distance(p,det[j],det[(j+1)%len(det)])
                           for j in range(len(det))) for p in pts]
            edge_values.extend(distances)
            side_rows.append({"side":si,"status":status,"visible_fraction":frac,
                              "samples":len(distances),
                              "mean_distance_px":float(np.mean(distances)),
                              "median_distance_px":float(np.median(distances)),
                              "p90_distance_px":float(np.percentile(distances,90))})
        # Only original corners that are genuinely inside image bounds are observable.
        visible_corners=[p for p in physical if 0<=p[0]<=w-1 and 0<=p[1]<=h-1]
        corner_errors=[min(math.dist(p,q) for q in det) for p in visible_corners]
        area_iou=iou(det_clipped,visible)
        gt_consistency=iou(visible,stored)
        record={
            "document_id":did,"rotation_deg":angle,
            "visible_area_iou":area_iou,
            "reconstructed_visible_gt_iou_vs_stored":gt_consistency,
            "visible_physical_edge_sample_count":len(edge_values),
            "visible_edge_mean_distance_px":float(np.mean(edge_values)) if edge_values else None,
            "visible_edge_median_distance_px":float(np.median(edge_values)) if edge_values else None,
            "visible_edge_p90_distance_px":float(np.percentile(edge_values,90)) if edge_values else None,
            "visible_edge_fraction_within_2px":float(np.mean(np.array(edge_values)<=2)) if edge_values else None,
            "visible_edge_fraction_within_5px":float(np.mean(np.array(edge_values)<=5)) if edge_values else None,
            "visible_edge_fraction_within_10px":float(np.mean(np.array(edge_values)<=10)) if edge_values else None,
            "observable_original_corner_count":len(visible_corners),
            "visible_original_corner_mean_nearest_detection_error_px":float(np.mean(corner_errors)) if corner_errors else None,
            "physical_edge_sides":side_rows,
            "note":"Edge distances sample only clipped portions of the four physical page edges. Image-frame clipping boundaries are excluded. Corner metric uses only original page corners inside the image and nearest detected vertex, so it is diagnostic rather than a strict ordered-corner metric."
        }
        output.append(record)
        print(f"{did}: area IoU={area_iou:.4f}, edge median={record['visible_edge_median_distance_px']:.2f}px, "
              f"edge p90={record['visible_edge_p90_distance_px']:.2f}px, "
              f"observable corners={len(visible_corners)}")

    json_path=out/"visible_edge_evaluation.jsonl"
    json_path.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in output),encoding="utf-8")
    flat=[]
    for x in output:
        for side in x["physical_edge_sides"]:
            flat.append({"document_id":x["document_id"],"rotation_deg":x["rotation_deg"],
                         "visible_area_iou":x["visible_area_iou"],**side})
    csv_path=out/"visible_edge_evaluation_sides.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    vals=[x["visible_edge_median_distance_px"] for x in output if x["visible_edge_median_distance_px"] is not None]
    summary={
        "documents_evaluated":len(output),
        "mean_visible_area_iou":float(np.mean([x["visible_area_iou"] for x in output])),
        "mean_document_visible_edge_median_distance_px":float(np.mean(vals)) if vals else None,
        "documents_with_observable_original_corners":sum(x["observable_original_corner_count"]>0 for x in output),
        "warning":"Nearest-segment edge distance is a diagnostic metric; it can reward a nearby unrelated detection side. Inspect per-side values and overlays before using it as a benchmark score.",
        "files":[json_path.name,csv_path.name]
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nSaved:")
    print(json_path);print(csv_path);print(out/"summary.json")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
