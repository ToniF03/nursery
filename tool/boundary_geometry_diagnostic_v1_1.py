#!/usr/bin/env python3
"""
Nursery Boundary Geometry Diagnostic V1.1.

Purpose: diagnose why V1 generated zero quadrilateral candidates.
No geometric score is trained or changed. This script logs candidate-generation
stages and saves overlays of raw Hough lines, long lines, and GT polygon.

Run from repository root:
  python tool/boundary_geometry_diagnostic_v1_1.py

Outputs:
  tool/output/boundary_geometry_diagnostic_v1_1/
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"

def load_gt(path):
    out={}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r=json.loads(line); out[r["document_id"]]=r
    return out

def xy(p):
    return (float(p["x"]),float(p["y"])) if isinstance(p,dict) else (float(p[0]),float(p[1]))

def adiff(a,b):
    d=abs(a-b)%180
    return min(d,180-d)

def line(seg):
    x1,y1,x2,y2=map(float,seg); dx,dy=x2-x1,y2-y1
    length=math.hypot(dx,dy)
    if length<1: return None
    aa,bb=-dy/length,dx/length
    return {"a":aa,"b":bb,"c":-(aa*x1+bb*y1),
            "angle":math.degrees(math.atan2(dy,dx))%180,
            "length":length,"p1":(x1,y1),"p2":(x2,y2)}

def intersect(l1,l2):
    det=l1["a"]*l2["b"]-l2["a"]*l1["b"]
    if abs(det)<1e-5:return None
    return ((l1["b"]*l2["c"]-l2["b"]*l1["c"])/det,
            (l1["c"]*l2["a"]-l2["c"]*l1["a"])/det)

def signed_area(p):
    return .5*sum(p[i][0]*p[(i+1)%len(p)][1]-p[(i+1)%len(p)][0]*p[i][1] for i in range(len(p)))

def order_quad(points):
    p=np.asarray(points,np.float32); c=p.mean(axis=0)
    ang=np.arctan2(p[:,1]-c[1],p[:,0]-c[0])
    q=p[np.argsort(ang)]
    if signed_area(q.tolist())<0:q=q[::-1]
    return q.tolist()

def convex(q):
    p=np.asarray(q,float); cr=[]
    for i in range(4):
        u=p[(i+1)%4]-p[i]; v=p[(i+2)%4]-p[(i+1)%4]
        cr.append(u[0]*v[1]-u[1]*v[0])
    return all(x>1e-3 for x in cr) or all(x< -1e-3 for x in cr)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root",type=Path,default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth",type=Path,default=DEFAULT_GT)
    ap.add_argument("--documents",nargs="*",default=None)
    ap.add_argument("--canny-low",type=int,default=35)
    ap.add_argument("--canny-high",type=int,default=110)
    ap.add_argument("--hough-threshold",type=int,default=25)
    ap.add_argument("--min-line-length",type=int,default=35)
    ap.add_argument("--max-line-gap",type=int,default=18)
    ap.add_argument("--max-lines",type=int,default=300)
    ap.add_argument("--max-pairs",type=int,default=500)
    ap.add_argument("--min-pair-separation-ratio",type=float,default=.04)
    ap.add_argument("--output-dir",type=Path,default=Path("tool/output/boundary_geometry_diagnostic_v1_1"))
    args=ap.parse_args()
    gt=load_gt(args.ground_truth); ids=args.documents or sorted(gt)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    summaries=[]; line_rows=[]; pair_rows=[]
    for did in ids:
        if did not in gt: raise SystemExit(f"Missing GT: {did}")
        rec=gt[did]; ip=args.dataset_root/rec["image"]
        gray=np.asarray(Image.open(ip).convert("L"),np.uint8); h,w=gray.shape
        poly=[xy(p) for p in rec["visible_ground_truth_polygon"]]
        edges=cv2.Canny(gray,args.canny_low,args.canny_high,L2gradient=True)
        raw=cv2.HoughLinesP(edges,1,np.pi/180,args.hough_threshold,
                            minLineLength=args.min_line_length,maxLineGap=args.max_line_gap)
        rawarr=np.asarray(raw).reshape(-1,4) if raw is not None else np.empty((0,4))
        lines=[line(s) for s in rawarr]; lines=[x for x in lines if x]
        lines.sort(key=lambda x:x["length"],reverse=True)
        used=lines[:args.max_lines]
        for ix,l in enumerate(used):
            line_rows.append({"document_id":did,"line_index":ix,"length_px":l["length"],
                              "angle_deg":l["angle"],"x1":l["p1"][0],"y1":l["p1"][1],
                              "x2":l["p2"][0],"y2":l["p2"][1]})
        # Keep all qualifying approximate-parallel pairs, no early geometry pruning.
        pairs=[]
        minsep=min(w,h)*args.min_pair_separation_ratio
        for i in range(len(used)):
            for j in range(i+1,len(used)):
                if adiff(used[i]["angle"],used[j]["angle"])>15: continue
                m1=np.mean([used[i]["p1"],used[i]["p2"]],axis=0)
                m2=np.mean([used[j]["p1"],used[j]["p2"]],axis=0)
                n=np.array([used[i]["a"],used[i]["b"]])
                sep=abs(float(np.dot(np.asarray(m2)-np.asarray(m1),n)))
                if sep>=minsep:pairs.append((i,j,sep))
        pairs.sort(key=lambda x:used[x[0]]["length"]+used[x[1]]["length"],reverse=True)
        pairs=pairs[:args.max_pairs]
        stats={"document_id":did,"raw_hough_lines":len(lines),"lines_used":len(used),
               "parallel_separated_pairs":len(pairs),"pair_pair_combinations":0,
               "different_orientation_combinations":0,"four_valid_intersections":0,
               "convex_quads":0,"in_frame_quads":0,"area_valid_quads":0,
               "angle_valid_quads":0,"final_candidates":0}
        overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        for i,l in enumerate(used):
            col=(0,0,255) if i<40 else (255,120,0)
            cv2.line(overlay,tuple(map(lambda v:int(round(v),),l["p1"])),
                     tuple(map(lambda v:int(round(v),),l["p2"])),col,1)
        gp=np.asarray([[round(x),round(y)] for x,y in poly],np.int32)
        cv2.polylines(overlay,[gp],True,(0,220,0),3)
        for pi in range(len(pairs)):
            i,j,_=pairs[pi]
            for pj in range(pi+1,len(pairs)):
                k,m,_=pairs[pj]; stats["pair_pair_combinations"]+=1
                if adiff(used[i]["angle"],used[k]["angle"])<50: continue
                stats["different_orientation_combinations"]+=1
                cs=[intersect(used[i],used[k]),intersect(used[i],used[m]),
                    intersect(used[j],used[m]),intersect(used[j],used[k])]
                if any(c is None for c in cs):continue
                stats["four_valid_intersections"]+=1
                q=order_quad(cs)
                if not convex(q):continue
                stats["convex_quads"]+=1
                qp=np.asarray(q)
                if not (np.all(qp[:,0]>=0) and np.all(qp[:,0]<=w-1) and
                        np.all(qp[:,1]>=0) and np.all(qp[:,1]<=h-1)):continue
                stats["in_frame_quads"]+=1
                ar=abs(signed_area(q))/(w*h)
                if ar<.03 or ar>.995:continue
                stats["area_valid_quads"]+=1
                lens=[np.linalg.norm(qp[(x+1)%4]-qp[x]) for x in range(4)]
                ang=[]
                for x in range(4):
                    u=qp[(x-1)%4]-qp[x];v=qp[(x+1)%4]-qp[x]
                    ang.append(math.degrees(math.acos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9),-1,1))))
                if min(ang)<12 or max(ang)>168 or min(lens)<min(w,h)*.04:continue
                stats["angle_valid_quads"]+=1
                stats["final_candidates"]+=1
                if stats["final_candidates"]<=12:
                    qpts=np.asarray([[round(x),round(y)] for x,y in q],np.int32)
                    cv2.polylines(overlay,[qpts],True,(0,255,255),2)
                if stats["final_candidates"]>=args.max_pairs*args.max_pairs:break
        cv2.imwrite(str(args.output_dir/f"{did}_line_diagnostic.png"),overlay)
        summaries.append(stats)
    def write(path,rows):
        if rows:
            with path.open("w",newline="",encoding="utf-8-sig") as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    write(args.output_dir/"stage_counts_v1_1.csv",summaries)
    write(args.output_dir/"hough_lines_v1_1.csv",line_rows)
    (args.output_dir/"metadata_v1_1.json").write_text(json.dumps({
        "version":"boundary_geometry_diagnostic_v1_1","documents":ids,
        "parameters":vars_to_json(args),
        "note":"Diagnostic only. Yellow lines are preliminary quadrilateral candidates; green is GT; red/orange are Hough lines."
    },indent=2),encoding="utf-8")
    print("Documents:",len(summaries))
    print("Total final candidates:",sum(s["final_candidates"] for s in summaries))
    print("Output:",args.output_dir.resolve())

def vars_to_json(args):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}

if __name__=="__main__":main()
