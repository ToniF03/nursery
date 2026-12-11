from __future__ import annotations
import json, random
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from ml.ocr.config.charset import BLANK_ID, CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode

SEED, BATCH_SIZE, LR, STEPS, HEIGHT = 42, 8, 0.0005, 10, 64
DATA = Path("ml/ocr/dataset/v3_3_2/rendered")
LABELS = DATA / "train.jsonl"
SELECTION = Path("ml/ocr/results/v3_3_2/generalization_32/selection.json")
OUT = Path("ml/ocr/results/v3_3_2/generalization_32/diagnostics_first_10.json")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def grad_norm(module):
    return sum(float(p.grad.detach().float().pow(2).sum()) for p in module.parameters()
               if p.grad is not None) ** 0.5

def snapshot(module):
    return {n: p.detach().clone() for n,p in module.named_parameters()}

def delta_norm(module, old):
    return sum(float((p.detach()-old[n].to(p.device)).float().pow(2).sum())
               for n,p in module.named_parameters()) ** 0.5

def output_stats(log_probs, widths):
    probs = log_probs.detach().float().exp()
    ids = log_probs.detach().argmax(2)
    lengths = CRNN.output_lengths(widths)
    valid = torch.cat([probs[:int(length), i] for i,length in enumerate(lengths)])
    predicted = torch.cat([ids[:int(length), i] for i,length in enumerate(lengths)])
    counts = Counter(predicted.tolist())
    mean_probs = valid.mean(0)
    top = torch.topk(mean_probs, min(10, mean_probs.numel()))
    return {
        "blank_probability_mean": float(valid[:, BLANK_ID].mean()),
        "blank_argmax_ratio": float((predicted == BLANK_ID).float().mean()),
        "argmax_class_counts": [{"class_id": int(k), "count": int(v)}
                                for k,v in counts.most_common(10)],
        "mean_probability_top_classes": [
            {"class_id": int(k),
             "character": "<blank>" if int(k)==BLANK_ID else CHARACTERS[int(k)-1],
             "mean_probability": float(v)}
            for v,k in zip(top.values, top.indices)],
        "log_probs_mean": float(log_probs.detach().mean()),
        "log_probs_std": float(log_probs.detach().std(unbiased=False)),
    }

def padding_test(model, dataset, indices, device):
    items = [(i, dataset[i]) for i in indices]
    items.sort(key=lambda x: x[1]["width"])
    chosen = [items[0], items[-1]]
    batch = collate_ocr_batch([x[1] for x in chosen])
    model.eval()
    result = []
    with torch.inference_mode():
        batch_lp = model(batch["images"].to(device), batch["widths"])
        lengths = model.output_lengths(batch["widths"])
        for pos,(idx,sample) in enumerate(chosen):
            single = model(sample["image"].unsqueeze(0).to(device),
                           torch.tensor([sample["width"]]))
            n = int(lengths[pos])
            a, b = single[:n,0], batch_lp[:n,pos]
            result.append({
                "dataset_index": idx, "image_width": sample["width"],
                "batch_padded_width": int(batch["images"].shape[-1]),
                "mean_abs_log_prob_difference": float((a-b).abs().mean()),
                "max_abs_log_prob_difference": float((a-b).abs().max()),
                "argmax_disagreement_ratio": float((a.argmax(1)!=b.argmax(1)).float().mean())
            })
    return result

def main():
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with SELECTION.open(encoding="utf-8") as f: selection = json.load(f)
    if selection.get("dataset_version") != "v3_3_2": raise ValueError("Wrong dataset version")
    indices = [int(s["dataset_index"]) for s in selection["train_samples"]]
    dataset = OCRDataset(LABELS, DATA, image_height=HEIGHT)
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate_ocr_batch, num_workers=0)
    # Match train_generalization.py's model initialization and initial eval RNG order.
    seed_all(SEED)
    model = CRNN(num_classes=NUM_CLASSES).to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.eval()
    with torch.inference_mode():
        initial_loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False,
                                    collate_fn=collate_ocr_batch, num_workers=0)
        for batch in initial_loader:
            model(batch["images"].to(device), batch["widths"])
    iterator = iter(loader)
    modules = {"cnn": model.cnn, "projection": model.projection,
               "lstm": model.lstm, "classifier": model.classifier}
    records = []
    for step in range(1, STEPS+1):
        try: batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        model.train()
        images, targets = batch["images"].to(device), batch["targets"].to(device)
        widths, target_lengths = batch["widths"], batch["target_lengths"]
        optimizer.zero_grad(set_to_none=True)
        lp = model(images, widths)
        loss = criterion(lp, targets, widths, target_lengths)
        old = {name: snapshot(module) for name,module in modules.items()}
        loss.backward()
        grads = {name: grad_norm(module) for name,module in modules.items()}
        total_grad = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        optimizer.step()
        deltas = {name: delta_norm(module, old[name]) for name,module in modules.items()}
        model.eval()
        with torch.inference_mode():
            updated = model(images, widths)
            stats = output_stats(updated, widths)
            predictions = ctc_greedy_decode(updated, model.output_lengths(widths))
        record = {
            "step": step, "loss_before_update": float(loss),
            "total_gradient_norm_before_clipping": total_grad,
            "module_gradient_norms": grads, "module_parameter_delta_l2": deltas,
            "batch_widths": widths.tolist(), "target_lengths": target_lengths.tolist(),
            "targets": batch["texts"], "predictions_after_update": predictions,
            "output_diagnostics_after_update": stats
        }
        records.append(record)
        print(f"Step {step:02d}: loss={float(loss):.4f}, "
              f"blank P={stats['blank_probability_mean']:.4f}, "
              f"blank argmax={stats['blank_argmax_ratio']:.1%}, grad={total_grad:.4f}")
    pad = padding_test(model, dataset, indices, device)
    output = {"experiment":"first_10_updates_diagnostics","seed":SEED,
              "learning_rate":LR,"batch_size":BATCH_SIZE,"device":str(device),
              "steps":records,"padding_comparison_after_step_10":pad}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"\nSaved: {OUT}")

if __name__ == "__main__": main()
