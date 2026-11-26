"""Extract frozen ImageNet ResNet features for CIFAR-10/100 (run once).
Features are L2 normalised so that ||f|| = 1 (used by the drift certificate)."""
import paths as P
import sys, io, time, numpy as np, torch, torchvision, pyarrow.parquet as pq
from PIL import Image
torch.set_num_threads(2)
arch, res, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]   # e.g. resnet18 128 c100
lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
DATA = P.DATA
if arch == 'resnet18':
    m = torchvision.models.resnet18(); m.load_state_dict(torch.load(f'{DATA}/resnet18.pth'))
else:
    m = torchvision.models.resnet50(); m.load_state_dict(torch.load(f'{DATA}/resnet50v2.pth'))
m.fc = torch.nn.Identity(); m.eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
lab = 'fine_label' if name == 'c100' else 'label'
for split in ['train', 'test']:
    t = pq.read_table(f'{DATA}/{name}_{split}.parquet').to_pydict()
    imgs, y = t['img'], np.array(t[lab])
    n = len(y) if lim is None else lim
    X = np.stack([np.array(Image.open(io.BytesIO(imgs[i]['bytes'])).convert('RGB')) for i in range(n)])
    out = []; t0 = time.time(); B = 100
    with torch.no_grad():
        for i in range(0, n, B):
            x = torch.from_numpy(X[i:i+B]).permute(0, 3, 1, 2).float() / 255.
            x = torch.nn.functional.interpolate(x, size=res, mode='bilinear', align_corners=False)
            out.append(m((x - mean) / std).numpy().astype(np.float32))
            if i % 5000 == 0: print(split, i, f'{time.time()-t0:.1f}s', flush=True)
    F = np.concatenate(out); F /= np.linalg.norm(F, axis=1, keepdims=True)
    print(split, F.shape, f'{time.time()-t0:.1f}s', flush=True)
    if lim is None: np.savez_compressed(f'{P.FEAT}/{name}_{arch}_{res}_{split}.npz', F=F, y=y[:n])
