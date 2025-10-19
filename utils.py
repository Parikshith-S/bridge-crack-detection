# utils.py
import torch
import numpy as np
import time
from sklearn.metrics import confusion_matrix

def compute_confusion_matrix(true_flat, pred_flat, num_classes):
    # both numpy arrays 1D
    return confusion_matrix(true_flat, pred_flat, labels=list(range(num_classes))).astype(np.int64)

def pixelwise_metrics_from_confmat(C):
    eps = 1e-8
    tp = np.diag(C).astype(np.float64)
    fn = C.sum(axis=1).astype(np.float64) - tp
    fp = C.sum(axis=0).astype(np.float64) - tp
    tn = C.sum().astype(np.float64) - (tp + fp + fn)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    mean_iou = np.mean(iou)
    return {
        'precision_per_class': precision,
        'recall_per_class': recall,
        'f1_per_class': f1,
        'acc_per_class': acc,
        'iou_per_class': iou,
        'mean_iou': mean_iou
    }

def evaluate_model(model, dataloader, device='cuda', num_classes=3):
    model.eval()
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for imgs, masks in dataloader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            out = model(imgs)
            if isinstance(out, dict) and 'out' in out:
                out = out['out']
            preds = torch.argmax(out, dim=1)
            p = preds.detach().cpu().numpy().ravel()
            t = masks.detach().cpu().numpy().ravel()
            conf += compute_confusion_matrix(t, p, num_classes)  # row:true col:pred
    metrics = pixelwise_metrics_from_confmat(conf)
    overall_acc = np.trace(conf) / (conf.sum() + 1e-8)
    metrics['overall_pixel_accuracy'] = overall_acc
    return metrics, conf

def model_num_params_millions(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

def measure_inference_time(model, dataloader, device='cuda', warmup=10):
    model.eval()
    total_time = 0.0
    total_images = 0
    with torch.no_grad():
        it = iter(dataloader)
        # warmup
        for i in range(warmup):
            try:
                imgs, _ = next(it)
            except StopIteration:
                break
            imgs = imgs.to(device)
            _ = model(imgs)
            if device.startswith('cuda'):
                torch.cuda.synchronize()
        # measurement
        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            t0 = time.time()
            _ = model(imgs)
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            t1 = time.time()
            batch_time = t1 - t0
            total_time += batch_time
            total_images += imgs.shape[0]
    sec_per_image = total_time / max(1, total_images)
    return sec_per_image
