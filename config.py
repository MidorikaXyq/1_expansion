# siestapp/config.py
from dataclasses import dataclass

@dataclass
class Config:
    # stream
    data_root: str = "./dataset"
    batch_size: int = 64
    class_incremental: bool = False

    # model (小起步，方便“先小后扩”)
    c1: int = 24
    c2: int = 48
    c3: int = 96
    num_classes: int = 100

    # good cnn
    g1: int = 32
    g2: int = 48
    g3: int = 64
    g4: int = 96
    g5: int = 128
    g6: int = 160
    dropout: float = 0.1

    # train
    lr: float = 0.05
    weight_decay: float = 5e-4
    epochs_like_steps: int = 50000  # 用"步数"代替epoch，兼容流式
    replay_ratio: float = 1.0
    buffer_size: int = 2000
    use_derpp: bool = True

    # sleep
    min_sleep_steps: int = 10000
    sleep_every_steps: int = 5000
    expand_topk: int = 1
    expand_delta: int = 16
    ft_steps: int = 150
    accept_eps: float = 0.004  # +0.4% Acc
    accept_tau: float = 0.8
    # expansion master switch
    enable_expansion: bool = False  # 默认关闭

    # logging
    use_wandb: bool = False
