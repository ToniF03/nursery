#!/usr/bin/env python3
"""
Audit physical document geometry vs image-clipped visible geometry.

Reads the test manifest, reconstructed visible GT JSONL, and V7.2 report.
Writes:
  - ground_truth_visibility_audit.jsonl
  - ground_truth_visibility_audit.csv
  - per-document overlays and contact sheet

Run from the Nursery repository root:
  python tool/audit_scanner_ground_truth_visibility.py

No scanner code or dataset images are modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_REPORT = DEFAULT_DATASET / "scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"


def rotate_point(x, y, width, height, angle_deg):
    cx, cy = width / 2.0, height / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    return (cx + c * dx + s * dy, cy - s * dx + c * dy)


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    return abs(sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )) * 0.5


def clip_segment(a, b, width, height):
    """Liang-Barsky clip to pixel-coordinate image bounds [0,w-1] x [0,h-1]."""
    xmin, ymin, xmax, ymax = 0.0, 0.0, width - 1.0, height - 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    p = (-dx, dx, -dy, dy)
    q = (a[0] - xmin, xmax - a[0], a[1] - ymin, ymax - a[1])
    u0, u1 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0:
                return None
            continue
        t = qi / pi
        # Liang-Barsky: p < 0 updates the entering parameter (u0);
        # p > 0 updates the leaving parameter (u1).
        if pi < 0:
            u1 = min(u1, t)
        else:
            u0 = max(u0, t)
        if u0 > u1:
            return None
    return (
        (a[0] + u0 * dx, a[1] + u0 * dy),
        (a[0] + u1 * dx, a[1] + u1 * dy),
        u0, u1,
    )


def load_jsonl(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["document_id"])] = row
    return rows


def load_report(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get(
        "documents", data.get("results", []))
    if isinstance(rows, dict):
        return {str(k): v for k, v in rows.items()}
    return {str(r["document_id"]): r for r in rows}


def point_xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def detection_points(row):
    corners = row["initial_corners"]
    keys = ("top_left", "top_right", "bottom_right", "bottom_left")
    if all(k in corners for k in keys):
        return [point_xy(corners[k]) for k in keys]
    keys = ("topLeft", "topRight", "bottomRight", "bottomLeft")
    if all(k in corners for k in keys):
        return [point_xy(corners[k]) for k in keys]
    if isinstance(corners, list):
        return [point_xy(p) for p in corners]
    raise ValueError(f"Unsupported initial_corners for {row.get('document_id')}")


def clip_polygon(poly, width, height):
    """Sutherland-Hodgman clip to the image rectangle."""
    def clip_edge(points, inside, intersect):
        if not points:
            return []
        out = []
        prev = points[-1]
        prev_in = inside(prev)
        for cur in points:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(intersect(prev, cur))
            prev, prev_in = cur, cur_in
        return out

    def ix(a, b, x):
        t = 0.0 if abs(b[0]-a[0]) < 1e-12 else (x-a[0])/(b[0]-a[0])
        return (x, a[1]+t*(b[1]-a[1]))

    def iy(a, b, y):
        t = 0.0 if abs(b[1]-a[1]) < 1e-12 else (y-a[1])/(b[1]-a[1])
        return (a[0]+t*(b[0]-a[0]), y)

    out = list(poly)
    out = clip_edge(out, lambda p:p[0]>=0, lambda a,b:ix(a,b,0))
    out = clip_edge(out, lambda p:p[0]<=width-1, lambda a,b:ix(a,b,width-1))
    out = clip_edge(out, lambda p:p[1]>=0, lambda a,b:iy(a,b,0))
    out = clip_edge(out, lambda p:p[1]<=height-1, lambda a,b:iy(a,b,height-1))
    return out


def iou(poly_a, poly_b):
    # Both polygons are clipped to image bounds; convex polygon intersection.
    def signed_area(poly):
        return sum(poly[i][0]*poly[(i+1)%len(poly)][1]
                   - poly[(i+1)%len(poly)][0]*poly[i][1]
                   for i in range(len(poly))) * 0.5

    subject = list(poly_a)
    clip = list(poly_b)
    if signed_area(clip) < 0:
        clip.reverse()
    for i in range(len(clip)):
        a, b = clip[i], clip[(i+1)%len(clip)]
        def inside(p):
            return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= -1e-8
        def intersect(p, q):
            dx1, dy1 = q[0]-p[0], q[1]-p[1]
            dx2, dy2 = b[0]-a[0], b[1]-a[1]
            den = dx1*dy2 - dy1*dx2
            if abs(den) < 1e-12:
                return q
            t = ((a[0]-p[0])*dy2 - (a[1]-p[1])*dx2) / den
            return (p[0]+t*dx1, p[1]+t*dy1)
        subject = clip_poly_edge(subject, inside, intersect)
        if not subject:
            return 0.0
    inter = polygon_area(subject)
    union = polygon_area(poly_a) + polygon_area(poly_b) - inter
    return inter / union if union > 0 else 0.0


def clip_poly_edge(points, inside, intersect):
    if not points:
        return []
    out=[]
    prev=points[-1]
    prev_in=inside(prev)
    for cur in points:
        cur_in=inside(cur)
        if cur_in:
            if not prev_in: out.append(intersect(prev,cur))
            out.append(cur)
        elif prev_in:
            out.append(intersect(prev,cur))
        prev,prev_in=cur,cur_in
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset-dir",type=Path,default=DEFAULT_DATASET)
    ap.add_argument("--manifest",type=Path,default=None)
    ap.add_argument("--ground-truth",type=Path,default=DEFAULT_GT)
    ap.add_argument("--report",type=Path,default=DEFAULT_REPORT)
    ap.add_argument("--output-dir",type=Path,default=None)
    ap.add_argument("--documents",nargs="*",default=None)
    args=ap.parse_args()

    manifest=args.manifest or args.dataset_dir/"documents_test.jsonl"
    out=args.output_dir or args.dataset_dir/"scanner_geometry_audit"/"visibility_audit"
    out.mkdir(parents=True,exist_ok=True)
    manifest_rows=load_jsonl(manifest)
    gt_rows=load_jsonl(args.ground_truth)
    report_rows=load_report(args.report)
    ids=args.documents or sorted(set(manifest_rows)&set(gt_rows)&set(report_rows))
    json_rows=[]; csv_rows=[]
    n_clipped_sides=0; n_visible_sides=0; n_partial_sides=0
    contact, axes=plt.subplots(len(ids),2,figsize=(13,4.4*len(ids)),squeeze=False)

    for idx,doc_id in enumerate(ids):
        if doc_id not in manifest_rows or doc_id not in gt_rows or doc_id not in report_rows:
            raise SystemExit(f"{doc_id}: missing manifest, GT, or report record")
        m=manifest_rows[doc_id]; gt=gt_rows[doc_id]; detrow=report_rows[doc_id]
        w=int(gt["image_width"]); h=int(gt["image_height"])
        angle=float(gt["rotation_deg"])
        physical=[
            rotate_point(0,0,w,h,angle),
            rotate_point(w-1,0,w,h,angle),
            rotate_point(w-1,h-1,w,h,angle),
            rotate_point(0,h-1,w,h,angle),
        ]
        visible=clip_polygon(physical,w,h)
        # Compare independently reconstructed visible polygon with stored GT.
        stored=[(float(p[0]),float(p[1])) for p in gt["visible_ground_truth_polygon"]]
        reconstructed_vs_stored_iou=iou(visible, stored)
        det_diagnostic=detection_points(detrow)
        report_w=int(detrow.get("image_width", w))
        report_h=int(detrow.get("image_height", h))
        # Detection corners are expressed in the diagnostic image coordinate
        # system; map pixel centers back to the source image coordinate system.
        sx=(w-1)/max(1, report_w-1)
        sy=(h-1)/max(1, report_h-1)
        det=[(x*sx, y*sy) for x,y in det_diagnostic]
        det_clipped=clip_polygon(det,w,h)
        visible_iou=iou(det_clipped,visible)
        stored_gt_iou=iou(det_clipped,stored)

        side_records=[]
        for side_idx,a in enumerate(physical):
            b=physical[(side_idx+1)%4]
            full_len=math.dist(a,b)
            clipped=clip_segment(a,b,w,h)
            if clipped is None:
                visible_len=0.0; fraction=0.0; status="outside"
                seg_a=seg_b=None
            else:
                seg_a,seg_b,u0,u1=clipped
                visible_len=math.dist(seg_a,seg_b)
                fraction=max(0.0,min(1.0,u1-u0))
                if fraction >= 0.999999:
                    status="visible"
                    n_visible_sides+=1
                elif fraction <= 1e-8:
                    status="outside"
                else:
                    status="partially_clipped"
                    n_partial_sides+=1
                    n_clipped_sides+=1
            side_records.append({
                "side_index":side_idx,"physical_start":list(a),"physical_end":list(b),
                "visible_segment_start":list(seg_a) if seg_a else None,
                "visible_segment_end":list(seg_b) if seg_b else None,
                "physical_length_px":full_len,"visible_length_px":visible_len,
                "visible_fraction":fraction,"visibility_status":status,
            })
            csv_rows.append({
                "document_id":doc_id,"side_index":side_idx,
                "visibility_status":status,"physical_length_px":round(full_len,4),
                "visible_length_px":round(visible_len,4),
                "visible_fraction":round(fraction,6),
                "rotation_deg":angle,
            })

        record={
            "document_id":doc_id,"image":gt["image"],"image_width":w,
            "image_height":h,"rotation_deg":angle,
            "physical_document_polygon":[list(p) for p in physical],
            "visible_document_polygon":[list(p) for p in visible],
            "stored_visible_polygon":[list(p) for p in stored],
            "physical_sides":side_records,
            "initial_detection_polygon_source_coordinates":[list(p) for p in det],
            "initial_detection_polygon_diagnostic_coordinates":[list(p) for p in det_diagnostic],
            "diagnostic_image_width":report_w,"diagnostic_image_height":report_h,
            "initial_detection_iou_vs_visible_polygon":visible_iou,
            "initial_detection_iou_vs_stored_visible_polygon":stored_gt_iou,
            "visible_polygon_vertex_count":len(visible),
            "reconstructed_visible_polygon_iou_vs_stored_gt":reconstructed_vs_stored_iou,
            "physical_sides_partially_clipped":sum(s["visibility_status"]=="partially_clipped" for s in side_records),
            "physical_sides_fully_visible":sum(s["visibility_status"]=="visible" for s in side_records),
            "physical_sides_outside":sum(s["visibility_status"]=="outside" for s in side_records),
            "note":"Physical polygon is the un-clipped rotated page rectangle. Visible polygon is its intersection with the image. Clipped portions are not observable physical edges.",
        }
        json_rows.append(record)

        image_path=args.dataset_dir/gt["image"]
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        image=Image.open(image_path).convert("RGB")
        if image.size!=(w,h):
            raise SystemExit(f"{doc_id}: manifest dimensions {(w,h)} != image {image.size}")
        for ax, title in ((axes[idx,0],"Physical page (purple), visible intersection (green)"),
                          (axes[idx,1],"Visible polygon (green), detection (red)")):
            ax.imshow(image)
            ax.set_title(f"{doc_id} — {title}",fontsize=9)
            ax.set_xlim(0,w-1); ax.set_ylim(h-1,0); ax.set_aspect("equal")
        def draw(ax,poly,color,label,ls="-",lw=2):
            p=np.asarray(poly); p=np.vstack([p,p[0]])
            ax.plot(p[:,0],p[:,1],color=color,linestyle=ls,lw=lw,label=label)
        draw(axes[idx,0],physical,"#c084fc","physical page","--",2)
        draw(axes[idx,0],visible,"#00e676","visible intersection","-",2)
        draw(axes[idx,1],visible,"#00e676","visible intersection","-",2)
        draw(axes[idx,1],det,"#ff5252","initial detection","-",2)
        axes[idx,0].legend(fontsize=7,loc="lower right")
        axes[idx,1].legend(fontsize=7,loc="lower right")
        print(f"{doc_id}: sides visible={record['physical_sides_fully_visible']}, "
              f"partial={record['physical_sides_partially_clipped']}, "
              f"outside={record['physical_sides_outside']}, "
              f"IoU={visible_iou:.4%}")

    json_path=out/"ground_truth_visibility_audit.jsonl"
    json_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in json_rows),encoding="utf-8")
    csv_path=out/"ground_truth_visibility_audit.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    fig_path=out/"ground_truth_visibility_contact_sheet.png"
    contact.tight_layout();contact.savefig(fig_path,dpi=150);plt.close(contact)

    mean_iou=float(np.mean([r["initial_detection_iou_vs_visible_polygon"] for r in json_rows]))
    summary={
        "documents":len(json_rows),
        "mean_detection_iou_vs_visible_polygon":mean_iou,
        "total_physical_sides":4*len(json_rows),
        "fully_visible_sides":sum(r["physical_sides_fully_visible"] for r in json_rows),
        "partially_clipped_sides":sum(r["physical_sides_partially_clipped"] for r in json_rows),
        "outside_sides":sum(r["physical_sides_outside"] for r in json_rows),
        "warning":"IoU against the visible polygon still measures visible-area overlap; it does not by itself assess physical-edge localization on clipped sides.",
        "files":[json_path.name,csv_path.name,fig_path.name],
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"\nDocuments: {len(json_rows)}")
    print(f"Mean IoU vs visible polygon: {mean_iou:.4%}")
    print(f"Saved: {json_path}\nSaved: {csv_path}\nSaved: {fig_path}\nSaved: {out/'summary.json'}")


if __name__=="__main__":
    main()
