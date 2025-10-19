# bridge-crack-detection
Structural Crack Detection from Benchmark Data

# Bridge Crack Segmentation (bridge_crack_seg)

Project to train and evaluate segmentation models (PCR-Net, VGG-FCN, DeepLabV3)
on the Bridge Crack Library dataset.

## Dataset layout (expected)
Root folder (example):
```bash
bridge_crack_seg/
├── dataset.py         # Dataset and split logic
├── models.py          # PCRNet, VGG-FCN, DeeplabV3 wrappers
├── utils.py           # metrics, model size, timing helpers
├── train.py           # training loop (single script, choose model via CLI)
├── eval.py            # load checkpoint(s) and compute metrics + timing
├── requirements.txt   # optional (packages to pip install)
└── README.md
```

## Testing
To run sequentially 
```bash 
python train.py --data_root "<Data-Folder>" --epochs 10 --batch_size 16
```

To run the models individually
```bash
models = ['pcrnet', 'vggfcn', 'deeplab']

python train.py --data_root "<Data-Folder>" --model <models> --epochs 5 --batch_size 16
```