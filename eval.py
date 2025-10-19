# eval.py
import argparse
import torch
from torch.utils.data import DataLoader
from dataset import CrackDataset
from models import get_model
from utils import evaluate_model, model_num_params_millions, measure_inference_time
import json

def default_transforms_eval(img, mask):
    img = (img - 0.5) / 0.5
    return img, mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs_txt', required=True, help='test pairs txt created by dataset train_test_split')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    model = get_model(args.model, num_classes=args.num_classes, device=device)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck['model_state'])
    test_ds = CrackDataset(args.pairs_txt, transforms=default_transforms_eval, resize=(256,256))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    metrics, conf = evaluate_model(model, test_loader, device=device, num_classes=args.num_classes)
    secs_img = measure_inference_time(model, DataLoader(test_ds, batch_size=1, shuffle=False), device=device)
    size_m = model_num_params_millions(model)
    out = {
        'model': args.model,
        'params_m': size_m,
        'seconds_per_image': secs_img,
        'mean_iou': metrics['mean_iou'],
        'overall_acc': metrics['overall_pixel_accuracy'],
        'precision_per_class': metrics['precision_per_class'].tolist(),
        'recall_per_class': metrics['recall_per_class'].tolist(),
        'f1_per_class': metrics['f1_per_class'].tolist(),
        'iou_per_class': metrics['iou_per_class'].tolist(),
        'confusion_matrix': conf.tolist()
    }
    print(json.dumps(out, indent=2))
    # Optionally save
    with open(f"eval_{args.model}.json", 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved eval_{args.model}.json")

if __name__ == '__main__':
    main()
