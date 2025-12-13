# siestapp/stream/data_build.py
from typing import Iterator, Tuple
import torch
from torch.utils.data import Dataset
import torchvision as tv
import torchvision.transforms as T
import numpy as np

def build_cifar10(root: str = "./dataset", train: bool = True):
    if train:
        tfm = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465),
                        (0.2023, 0.1994, 0.2010)),
        ])
    else:
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465),
                        (0.2023, 0.1994, 0.2010)),
        ])
    ds = tv.datasets.CIFAR10(root, train=train, download=True, transform=tfm)
    return ds

def build_cifar100(root: str = "./dataset", train: bool = True):
    # CIFAR-100 常用 mean/std（比 CIFAR-10 略不同）
    mean = (0.5071, 0.4865, 0.4409)
    std  = (0.2673, 0.2564, 0.2762)

    if train:
        tfm = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    ds = tv.datasets.CIFAR100(root, train=train, download=True, transform=tfm)
    return ds

class StreamLoader:
    """
    将CIFAR10变为“流”。支持：
    - 顺序随机混合（默认）；
    - class-incremental风味（可选：先多给若干类，再逐渐引入新类）。
    """
    def __init__(self, ds: Dataset, batch_size: int = 32, shuffle: bool = True,
                 class_inc: bool = False, seed: int = 42):
        self.ds = ds
        self.batch = batch_size
        self.shuffle = shuffle
        self.class_inc = class_inc
        self.rng = np.random.RandomState(seed)

        # 预生成索引序列
        self.indices = np.arange(len(ds))
        if class_inc:
            # 简易class-incremental：每类5k样本，按类块顺序拼接
            labels = np.array(ds.targets) if hasattr(ds, "targets") else np.array([y for _, y in ds])
            order = []
            num_classes = int(labels.max()) + 1
            for cls in range(num_classes):
                idxs = np.where(labels == cls)[0]
                self.rng.shuffle(idxs)
                order.extend(idxs.tolist())
            self.indices = np.array(order)
        elif shuffle:
            self.rng.shuffle(self.indices)

        self.ptr = 0

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        return self

    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ptr >= len(self.indices):
            raise StopIteration
        end = min(self.ptr + self.batch, len(self.indices))
        batch_idx = self.indices[self.ptr:end]
        xs, ys = zip(*[self.ds[i] for i in batch_idx])
        self.ptr = end
        return torch.stack(xs, 0), torch.tensor(ys, dtype=torch.long)

    def finished(self) -> bool:
        return self.ptr >= len(self.indices)

    def progress(self) -> int:
        return self.ptr
