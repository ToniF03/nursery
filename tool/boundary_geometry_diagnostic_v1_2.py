#!/usr/bin/env python3
"""Boundary Geometry Diagnostic V1.2: orientation-balanced line-pair generation."""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import cv2,numpy as np
from PIL import Image

DEFAULT_DATASET=Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT=DEFAULT_DATASET/"scanner_geometry_audit/geometry_test_ground_truth.jsonl"

def load_gt(p):
 d={}
 with p.open(encoding="utf-8") as f:
  for s in f:
   if s.strip():
    r=json.loads(s);d[r["document_id"]]=r
 return d
def xy(p): return (float(p["x"]),float(p["y"])) if isinstance(p,dict) else (float(p[0]),float(p[1]))
def ad(a,b):
 d=abs(a-b)%180;return min(d,180-d)
def mk(s):
 x1,y1,x2,y2=map(float,s);dx,dy=x2-x1,y2-y1;L=math.hypot(dx,dy)
 if L<1:return None
 a,b=-dy/L,dx/L
 return {"a":a,"b":b,"c":-(a*x1+b*y1),"angle":math.degrees(math.atan2(dy,dx))%180,
         "length":L,"p1":(x1,y1),"p2":(x2,y2)}
def cross(l,m):
 d=l["a"]*m["b"]-m["a"]*l["b"]
 if abs(d)<1e-5:return None
 return ((l["b"]*m["c"]-m["b"]*l["c"])/d,(l["c"]*m["a"]-m["c"]*l["a"])/d)
def area(q):return .5*sum(q[i][0]*q[(i+1)%len(q)][1]-q[(i+1)%len(q)][0]*q[i][1] for i in range(len(q)))
def order(cs):
 p=np.asarray(cs,float);c=p.mean(0);p=p[np.argsort(np.arctan2(p[:,1]-c[1],p[:,0]-c[0]))]
 return p.tolist()
def convex(q):
 p=np.asarray(q,float);v=[]
 for i in range(4):
  a=p[(i+1)%4]-p[i];b=p[(i+2)%4]-p[(i+1)%4];v.append(a[0]*b[1]-a[1]*b[0])
 return all(x>1e-3 for x in v) or all(x< -1e-3 for x in v)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument("--dataset-root",type=Path,default=DEFAULT_DATASET)
 ap.add_argument("--ground-truth",type=Path,default=DEFAULT_GT)
 ap.add_argument("--documents",nargs="*",default=None)
 ap.add_argument("--canny-low",type=int,default=35);ap.add_argument("--canny-high",type=int,default=110)
 ap.add_argument("--hough-threshold",type=int,default=25);ap.add_argument("--min-line-length",type=int,default=35)
 ap.add_argument("--max-line-gap",type=int,default=18);ap.add_argument("--max-lines",type=int,default=300)
 ap.add_argument("--max-pairs-per-orientation",type=int,default=35)
 ap.add_argument("--orientation-bin-deg",type=float,default=10.0)
 ap.add_argument("--min-pair-separation-ratio",type=float,default=.04)
 ap.add_argument("--max-candidates",type=int,default=5000)
 ap.add_argument("--output-dir",type=Path,default=Path("tool/output/boundary_geometry_diagnostic_v1_2"))
 a=ap.parse_args();gt=load_gt(a.ground_truth);ids=a.documents or sorted(gt);a.output_dir.mkdir(parents=True,exist_ok=True)
 rows=[];docs=[]
 for did in ids:
  if did not in gt:raise SystemExit(f"Missing GT {did}")
  rec=gt[did];ip=a.dataset_root/rec["image"];gray=np.asarray(Image.open(ip).convert("L"),np.uint8);h,w=gray.shape
  poly=[xy(p) for p in rec["visible_ground_truth_polygon"]]
  ed=cv2.Canny(gray,a.canny_low,a.canny_high,L2gradient=True)
  raw=cv2.HoughLinesP(ed,1,np.pi/180,a.hough_threshold,minLineLength=a.min_line_length,maxLineGap=a.max_line_gap)
  raw=np.asarray(raw).reshape(-1,4) if raw is not None else np.empty((0,4))
  lines=[mk(s) for s in raw];lines=[l for l in lines if l];lines.sort(key=lambda x:x["length"],reverse=True);lines=lines[:a.max_lines]
  bins={}
  for i,l in enumerate(lines):
   key=int(l["angle"]//a.orientation_bin_deg)
   bins.setdefault(key,[]).append(i)
  pair_bins={};all_pairs=0
  for key,idxs in bins.items():
   pairs=[]
   for ii in range(len(idxs)):
    for jj in range(ii+1,len(idxs)):
     i,j=idxs[ii],idxs[jj];l,m=lines[i],lines[j]
     if ad(l["angle"],m["angle"])>15:continue
     p1=np.mean([l["p1"],l["p2"]],axis=0);p2=np.mean([m["p1"],m["p2"]],axis=0)
     sep=abs(float(np.dot(p2-p1,np.array([l["a"],l["b"]]))))
     if sep>=min(w,h)*a.min_pair_separation_ratio:
      pairs.append((i,j,sep,(l["angle"]+m["angle"])/2%180,l["length"]+m["length"]))
   pairs.sort(key=lambda x:x[4],reverse=True);all_pairs+=len(pairs)
   if pairs:pair_bins[key]=pairs[:a.max_pairs_per_orientation]
  # Combine pair groups by orientation, never combine same-orientation families.
  candidate_count=0;valid_intersections=0;convex_count=0;inframe=0;area_valid=0;angle_valid=0
  overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
  gp=np.asarray([[round(x),round(y)] for x,y in poly],np.int32);cv2.polylines(overlay,[gp],True,(0,220,0),3)
  keys=sorted(pair_bins)
  for ii,k1 in enumerate(keys):
   for k2 in keys[ii+1:]:
    p1s,p2s=pair_bins[k1],pair_bins[k2]
    for p1 in p1s:
     for p2 in p2s:
      if ad(p1[3],p2[3])<50:continue
      i,j=p1[0],p1[1];k,m=p2[0],p2[1]
      cs=[cross(lines[i],lines[k]),cross(lines[i],lines[m]),cross(lines[j],lines[m]),cross(lines[j],lines[k])]
      if any(x is None for x in cs):continue
      valid_intersections+=1;q=order(cs)
      if not convex(q):continue
      convex_count+=1;qp=np.asarray(q)
      if not(np.all(qp[:,0]>=0) and np.all(qp[:,0]<=w-1) and np.all(qp[:,1]>=0) and np.all(qp[:,1]<=h-1)):continue
      inframe+=1;ar=abs(area(q))/(w*h)
      if ar<.03 or ar>.995:continue
      area_valid+=1
      ang=[]
      for x in range(4):
       u=qp[(x-1)%4]-qp[x];v=qp[(x+1)%4]-qp[x]
       ang.append(math.degrees(math.acos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9),-1,1))))
      lens=[np.linalg.norm(qp[(x+1)%4]-qp[x]) for x in range(4)]
      if min(ang)<12 or max(ang)>168 or min(lens)<min(w,h)*.04:continue
      angle_valid+=1;candidate_count+=1
      if candidate_count<=15:
       cv2.polylines(overlay,[np.asarray([[round(x),round(y)] for x,y in q],np.int32)],True,(0,255,255),2)
      rows.append({"document_id":did,"candidate_index":candidate_count,"area_ratio":ar,
                   "min_angle_deg":min(ang),"max_angle_deg":max(ang),"corners_json":json.dumps(q)})
      if candidate_count>=a.max_candidates:break
     if candidate_count>=a.max_candidates:break
    if candidate_count>=a.max_candidates:break
   if candidate_count>=a.max_candidates:break
  cv2.imwrite(str(a.output_dir/f"{did}_geometry_diagnostic.png"),overlay)
  docs.append({"document_id":did,"raw_hough_lines":len(raw),"lines_used":len(lines),
               "orientation_bins_with_lines":len(bins),"orientation_bins_with_pairs":len(pair_bins),
               "raw_parallel_pairs_before_cap":all_pairs,
               "retained_parallel_pairs":sum(map(len,pair_bins.values())),
               "pair_orientation_combinations":sum(1 for i,k in enumerate(keys) for k2 in keys[i+1:] if ad(k*a.orientation_bin_deg,k2*a.orientation_bin_deg)>=50),
               "valid_intersections":valid_intersections,"convex_quads":convex_count,
               "in_frame_quads":inframe,"area_valid_quads":area_valid,
               "angle_valid_quads":angle_valid,"final_candidates":candidate_count})
 def write(path,data):
  if data:
   with path.open("w",newline="",encoding="utf-8-sig") as f:
    wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
 write(a.output_dir/"stage_counts_v1_2.csv",docs);write(a.output_dir/"candidate_quads_v1_2.csv",rows)
 (a.output_dir/"metadata_v1_2.json").write_text(json.dumps({
  "version":"boundary_geometry_diagnostic_v1_2","documents":ids,
  "parameters":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
  "method":"Hough lines are grouped by orientation before parallel-pair generation; top pairs are retained per orientation bin.",
  "caveats":["Candidate generation remains exploratory and may produce many false quadrilaterals.",
             "No candidate score or production integration is performed.",
             "Inspect overlays and candidate counts before interpreting geometric quality."]
 },indent=2),encoding="utf-8")
 print("Documents:",len(docs),"final candidates:",sum(x["final_candidates"] for x in docs))
 print("Output:",a.output_dir.resolve())
if __name__=="__main__":main()
