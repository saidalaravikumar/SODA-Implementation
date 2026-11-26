"""Downloads the datasets and the ImageNet ResNet-50 weights into data/ (about 0.6 GB).
CIFAR-10/100: Hugging Face parquet files (uoft-cs); Tiny-ImageNet: Stanford CS231n zip;
weights: torchvision ResNet50 IMAGENET1K_V2.  Usage: python download_data.py"""
import os, urllib.request, zipfile, torch, torchvision
import paths as P

HF = 'https://huggingface.co/datasets/uoft-cs/{repo}/resolve/main/{sub}/{split}-00000-of-00001.parquet'
for name, repo, sub in [('c100', 'cifar100', 'cifar100'), ('c10', 'cifar10', 'plain_text')]:
    for split in ['train', 'test']:
        out = f'{P.DATA}/{name}_{split}.parquet'
        if not os.path.exists(out):
            print('downloading', out); urllib.request.urlretrieve(HF.format(repo=repo, sub=sub, split=split), out)
if not os.path.isdir(P.TIN):
    z = f'{P.DATA}/tiny-imagenet-200.zip'
    if not os.path.exists(z):
        print('downloading Tiny-ImageNet (237 MB)'); urllib.request.urlretrieve('https://cs231n.stanford.edu/tiny-imagenet-200.zip', z)
    zipfile.ZipFile(z).extractall(P.DATA)
w = f'{P.DATA}/resnet50v2.pth'
if not os.path.exists(w):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    torch.save(m.state_dict(), w)
print('data ready in', P.DATA)
