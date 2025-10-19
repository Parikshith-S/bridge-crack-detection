# train.py
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from dataset import train_test_split, BridgeCrackDataset
from models import get_model
from utils import evaluate_model, model_num_params_millions, measure_inference_time
from transforms import CrackDataTransform
import time
import numpy as np
import random
    
# reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def default_transforms_train(img, mask):
    # img: tensor C,H,W in [0..1]; mask: tensor H,W
    # simple augmentations: random flips
    if torch.rand(1).item() < 0.5:
        img = img.flip(-1); mask = mask.flip(-1)
    if torch.rand(1).item() < 0.2:
        img = img.flip(-2); mask = mask.flip(-2)
    # normalize to mean=0.5 std=0.5
    img = (img - 0.5) / 0.5
    return img, mask

def default_transforms_eval(img, mask):
    img = (img - 0.5) / 0.5
    return img, mask

def train_one_model(model_name, train_txt, test_txt, save_dir, device, args):
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n=== Training {model_name} ===")
    model = get_model(model_name, num_classes=args.num_classes, device=device)
    print(f"Model params (M): {model_num_params_millions(model):.2f}")
    train_ds = BridgeCrackDataset(train_txt, transform=CrackDataTransform(train=True), resize=(256,256))
    test_ds  = BridgeCrackDataset(test_txt, transform=CrackDataTransform(train=False), resize=(256,256))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=4, pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    best_miou = -1.0
    best_ckpt = None
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        t0 = time.time()
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            out = model(imgs)
            if isinstance(out, dict) and 'out' in out:
                out = out['out']
            loss = criterion(out, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()
        epoch_loss = running_loss / len(train_loader.dataset)
        dur = time.time() - t0
        print(f"[{model_name}] Epoch {epoch+1}/{args.epochs} - loss: {epoch_loss:.4f} - time: {dur:.1f}s")
        # Evaluate on test set
        metrics, conf = evaluate_model(model, test_loader, device=device, num_classes=args.num_classes)
        miou = metrics['mean_iou']
        print(f"  Val Mean IoU: {miou:.4f}  Overall Acc: {metrics['overall_pixel_accuracy']:.4f}")
        if miou > best_miou:
            best_miou = miou
            ckpt_path = os.path.join(save_dir, f"{model_name}_best.pth")
            torch.save({'model_state': model.state_dict(), 'model_name': model_name}, ckpt_path)
            best_ckpt = ckpt_path
            print(f"  Saved best checkpoint -> {ckpt_path}")
    print(f"Finished training {model_name}. Best mIoU: {best_miou:.4f}. Checkpoint: {best_ckpt}")
    # final evaluation results and perf
    model.load_state_dict(torch.load(best_ckpt, map_location=device)['model_state'])
    metrics, conf = evaluate_model(model, test_loader, device=device, num_classes=args.num_classes)
    secs_img = measure_inference_time(model, DataLoader(test_ds, batch_size=1, shuffle=False), device=device)
    size_m = model_num_params_millions(model)
    result = {
        'model': model_name,
        'checkpoint': best_ckpt,
        'params_m': size_m,
        'seconds_per_image': secs_img,
        'mean_iou': metrics['mean_iou'],
        'overall_acc': metrics['overall_pixel_accuracy'],
        'precision_per_class': metrics['precision_per_class'].tolist(),
        'recall_per_class': metrics['recall_per_class'].tolist(),
        'f1_per_class': metrics['f1_per_class'].tolist(),
        'iou_per_class': metrics['iou_per_class'].tolist()
    }
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True, help='Root dataset folder (contains class folders)')
    parser.add_argument('--splits_out', type=str, default='./splits', help='Where to write train/test lists')
    parser.add_argument('--save_root', type=str, default='./checkpoints', help='Where to save model checkpoints')
    parser.add_argument('--models', nargs='+', default=['pcrnet', 'vggfcn', 'deeplab'], help='List of models to train sequentially')
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_step', type=int, default=10)
    parser.add_argument('--lr_gamma', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    # prepare split
    train_txt, test_txt = train_test_split(args.data_root, args.splits_out, test_ratio=0.1)
    device = args.device if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    all_results = []
    for m in args.models:
        save_dir = os.path.join(args.save_root, m)
        res = train_one_model(m, train_txt, test_txt, save_dir, device, args)
        all_results.append(res)

    # print summary table
    print("\n=== SUMMARY ===")
    print("model\tparams(M)\tsec/img\tmeanIoU\toverallAcc")
    for r in all_results:
        print(f"{r['model']}\t{r['params_m']:.2f}\t{r['seconds_per_image']:.4f}\t{r['mean_iou']:.4f}\t{r['overall_acc']:.4f}")

    # also save summary
    import json
    with open('training_summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("Saved training_summary.json")

if __name__ == '__main__':
    main()
