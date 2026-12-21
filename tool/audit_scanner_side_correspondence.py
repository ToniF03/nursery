#!/usr/bin/env python3
"""
Side-correspondence audit for the Nursery document scanner.

For each physical page side (only its visible clipped segment) and each of the
four detected quadrilateral sides, computes:
- orientation difference (undirected, degrees)
- symmetric point-to-segment distance (mean, median, p90)
- normalized length difference

Then finds the one-to-one assignment minimizing a transparent combined cost.
This is diagnostic only: it does not change scanner output or train V8.
"""
from __future__ import annotations
import argparse, csv, itertools, json, math
from pathlib import Path
import numpy as np

DATASET=Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT=DATASET/"scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_REPORT=DATASET/"scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"


def rot(x,y,w,h,deg):
    cx,cy=w/2.0,h/2.0;t=math.radians(deg);c,s=math.cos(t),math.sin(t)
    dx,dy=x-cx,y-cy
    return cx+c*dx+s*dy,cy-s*dx+c*dy


def clip_seg(a,b,w,h):
    dx,dy=b[0]-a[0],b[1]-a[1]
    p=(-dx,dx,-dy,dy);q=(a[0],w-1-a[0],a[1],h-1-a[1])
    u0,u1=0.,1.
    for pi,qi in zip(p,q):
        if abs(pi)<1e-12:
            if qi<0:return None
            continue
        t=qi/pi
        if pi<0:u0=max(u0,t)
        else:u1=min(u1,t)
        if u0>u1:return None
    return ((a[0]+u0*dx,a[1]+u0*dy),(a[0]+u1*dx,a[1]+u1*dy))


def point_seg_dist(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1];den=dx*dx+dy*dy
    if den<1e-12:return math.dist(p,a)
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den))
    return math.dist(p,(a[0]+t*dx,a[1]+t*dy))


def sample(a,b,step=8.):
    length=math.dist(a,b);n=max(2,int(math.ceil(length/step))+1)
    return [(a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])) for t in np.linspace(0,1,n)]


def angle_diff(a,b):
    def angle(seg):
        return math.degrees(math.atan2(seg[1][1]-seg[0][1],seg[1][0]-seg[0][0]))%180
    d=abs(angle(a)-angle(b))
    return min(d,180-d)


def load_jsonl(p):
    out={}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r=json.loads(line);out[str(r["document_id"])]=r
    return out


def det_points(row):
    c=row["initial_corners"]
    keys=("top_left","top_right","bottom_right","bottom_left")
    if all(k in c for k in keys):return [(float(c[k]["x"]),float(c[k]["y"])) for k in keys]
    keys=("topLeft","topRight","bottomRight","bottomLeft")
    if all(k in c for k in keys):return [(float(c[k]["x"]),float(c[k]["y"])) for k in keys]
    if isinstance(c,list):return [(float(x[0]),float(x[1])) for x in c]
    raise ValueError(f"Unknown corners format: {c}")


def segment_metrics(gt_seg,det_seg):
    gp=sample(*gt_seg);dp=sample(*det_seg)
    d_g=np.array([point_seg_dist(p,*det_seg) for p in gp])
    d_d=np.array([point_seg_dist(p,*gt_seg) for p in dp])
    vals=np.concatenate([d_g,d_d])
    return {
        "angle_diff_deg":angle_diff(gt_seg,det_seg),
        "mean_symmetric_distance_px":float(np.mean(vals)),
        "median_symmetric_distance_px":float(np.median(vals)),
        "p90_symmetric_distance_px":float(np.percentile(vals,90)),
        "gt_to_detection_mean_px":float(np.mean(d_g)),
        "detection_to_gt_mean_px":float(np.mean(d_d)),
        "gt_visible_length_px":math.dist(*gt_seg),
        "detection_length_px":math.dist(*det_seg),
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset-dir",type=Path,default=DATASET)
    ap.add_argument("--manifest",type=Path,default=None)
    ap.add_argument("--ground-truth",type=Path,default=DEFAULT_GT)
    ap.add_argument("--report",type=Path,default=DEFAULT_REPORT)
    ap.add_argument("--output-dir",type=Path,default=None)
    ap.add_argument("--documents",nargs="*",default=None,
        help="Optional document IDs; default is all matching test documents.")
    ap.add_argument("--angle-weight",type=float,default=0.5,
        help="Pixels-equivalent penalty per degree of orientation difference.")
    ap.add_argument("--length-weight",type=float,default=0.10,
        help="Pixels-equivalent penalty per pixel of length difference.")
    args=ap.parse_args()
    manifest=args.manifest or args.dataset_dir/"documents_test.jsonl"
    out=args.output_dir or args.dataset_dir/"scanner_geometry_audit"/"side_correspondence_audit"
    out.mkdir(parents=True,exist_ok=True)
    docs=load_jsonl(manifest);gts=load_jsonl(args.ground_truth)
    data=json.loads(args.report.read_text(encoding="utf-8"))
    rows=data if isinstance(data,list) else data.get("documents",data.get("results",[]))
    reports={str(k):v for k,v in rows.items()} if isinstance(rows,dict) else {str(r["document_id"]):r for r in rows}
    ids=args.documents or sorted(set(docs)&set(gts)&set(reports))
    pair_rows=[];doc_rows=[]
    for did in ids:
        m,g,r=docs[did],gts[did],reports[did]
        w=int(g["image_width"]);h=int(g["image_height"]);deg=float(g["rotation_deg"])
        physical=[rot(0,0,w,h,deg),rot(w-1,0,w,h,deg),
                  rot(w-1,h-1,w,h,deg),rot(0,h-1,w,h,deg)]
        visible=[]
        for i,a in enumerate(physical):
            clipped=clip_seg(a,physical[(i+1)%4],w,h)
            if clipped and math.dist(*clipped)>1:visible.append((i,clipped))
        det0=det_points(r)
        rw=int(r.get("image_width",w));rh=int(r.get("image_height",h))
        sx=(w-1)/max(1,rw-1);sy=(h-1)/max(1,rh-1)
        det=[(x*sx,y*sy) for x,y in det0]
        detsegs=[(det[i],det[(i+1)%4]) for i in range(4)]
        metrics={}
        for gi,gseg in visible:
            for di,dseg in enumerate(detsegs):
                met=segment_metrics(gseg,dseg)
                # Cost balances orientation, symmetric distance, and scale.
                cost=(met["median_symmetric_distance_px"]
                      +args.angle_weight*met["angle_diff_deg"]
                      +args.length_weight*abs(met["gt_visible_length_px"]-met["detection_length_px"]))
                metrics[(gi,di)]={**met,"assignment_cost":cost}
                pair_rows.append({"document_id":did,"physical_side":gi,"detection_side":di,
                                  **met,"assignment_cost":cost})
        # Assign distinct detection sides to visible physical sides; brute-force <=4! options.
        best=None
        for perm in itertools.permutations(range(4),len(visible)):
            costs=[metrics[(visible[k][0],perm[k])]["assignment_cost"] for k in range(len(visible))]
            total=sum(costs)
            if best is None or total<best[0]:best=(total,perm)
        assigned=[]
        if best:
            for k,di in enumerate(best[1]):
                gi,gseg=visible[k];met=metrics[(gi,di)]
                assigned.append({"physical_side":gi,"detection_side":di,**met})
        doc_rows.append({
            "document_id":did,"rotation_deg":deg,"visible_physical_side_count":len(visible),
            "assignment_total_cost":best[0] if best else None,
            "assignment":assigned,
            "interpretation_note":"Assignment is a diagnostic minimum-cost matching, not guaranteed semantic correspondence. Review angle and symmetric distance together; the chosen weights are explicit heuristics."
        })
        print(f"{did}: "+", ".join(
            f"GT{a['physical_side']}→D{a['detection_side']} "
            f"angle={a['angle_diff_deg']:.1f}° med={a['median_symmetric_distance_px']:.1f}px"
            for a in assigned))
    pairpath=out/"side_correspondence_pairs.csv"
    with pairpath.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(pair_rows[0]));wr.writeheader();wr.writerows(pair_rows)
    jsonpath=out/"side_correspondence_assignments.json"
    jsonpath.write_text(json.dumps(doc_rows,indent=2),encoding="utf-8")
    print(f"\nSaved: {pairpath}\nSaved: {jsonpath}")
    print("Pair CSV contains every visible GT side × all four detection sides.")
    print("JSON contains the minimum-cost one-to-one assignment per document.")


if __name__=="__main__":main()
