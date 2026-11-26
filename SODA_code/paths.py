"""All locations used by the code. Set SODA_ROOT to move everything; default is this folder."""
import os
ROOT = os.path.abspath(os.environ.get('SODA_ROOT', os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')                 # CIFAR parquet files, Tiny-ImageNet, ResNet weights
FEAT = os.path.join(ROOT, 'features')             # frozen ResNet-50 features (.npz) and caches
RES = os.path.join(ROOT, 'results')               # one JSON per run, tables (.tex), summaries
FIGDATA = os.path.join(ROOT, 'figures', 'data')   # figure data (.json)
FIGOUT = os.path.join(ROOT, 'figures', 'pdf')     # rendered figures
PALETTE = os.path.join(ROOT, 'figures', 'palette.json')
TIN = os.path.join(DATA, 'tiny-imagenet-200')
for d in (DATA, FEAT, RES, FIGDATA, FIGOUT):
    os.makedirs(d, exist_ok=True)
