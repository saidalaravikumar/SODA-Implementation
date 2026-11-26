"""Frozen ImageNet ResNet-50 features (160 px, L2 normalised) for Tiny-ImageNet, same pipeline as CIFAR.
Train: 500 images x 200 classes; test: the 10,000 labelled validation images."""
import paths as P
import os, sys, time, numpy as np, torch, torchvision
from PIL import Image
torch.set_num_threads(2)
ROOT = P.TIN
OUT = P.FEAT
m = torchvision.models.resnet50(); m.load_state_dict(torch.load(f'{P.DATA}/resnet50v2.pth'))
m.fc = torch.nn.Identity(); m.eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
wnids = [l.strip() for l in open(f'{ROOT}/wnids.txt')]; idx = {w: i for i, w in enumerate(wnids)}
train = [(f'{ROOT}/train/{w}/images/{f}', idx[w]) for w in wnids for f in sorted(os.listdir(f'{ROOT}/train/{w}/images'))]
val = [(f'{ROOT}/val/images/{l.split()[0]}', idx[l.split()[1]]) for l in open(f'{ROOT}/val/val_annotations.txt')]
for split, items in [('test', val), ('train', train)]:
    out, y = [], np.array([c for _, c in items]); t0 = time.time(); B = 100
    with torch.no_grad():
        for i in range(0, len(items), B):
            X = np.stack([np.array(Image.open(p).convert('RGB')) for p, _ in items[i:i + B]])
            x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.
            x = torch.nn.functional.interpolate(x, size=160, mode='bilinear', align_corners=False)
            out.append(m((x - mean) / std).numpy().astype(np.float32))
            if i % 10000 == 0: print(split, i, f'{time.time() - t0:.0f}s', flush=True)
    F = np.concatenate(out); F /= np.linalg.norm(F, axis=1, keepdims=True)
    np.savez_compressed(f'{OUT}/tin_resnet50_160_{split}.npz', F=F, y=y)
    print(split, F.shape, f'{time.time() - t0:.0f}s', flush=True)
