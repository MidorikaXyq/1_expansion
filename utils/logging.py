# siestapp/utils/logging.py
from typing import Dict, Any, Optional
from datetime import datetime

class Logger:
    def __init__(self, use_wandb: bool = False, project: str = "SIESTApp-CIFAR10",
                 config: Optional[Dict[str, Any]] = None):
        self.use_wandb = use_wandb
        self.run = None
        if use_wandb:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(project=project, config=config or {}, reinit=True)

    def _ts(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def info(self, msg: str):
        # 阶段性信息：直接打印到控制台
        print(f"[{self._ts()}] {msg}")
        if self.use_wandb:
            # 轻量地发一条文本日志
            self.wandb.log({"_log/info": msg})

    def section(self, title: str):
        line = "-" * max(30, len(title) + 6)
        print(f"\n{line}\n### {title}\n{line}")
        if self.use_wandb:
            self.wandb.log({"_log/section": title})

    def log(self, dic: Dict[str, Any], step: Optional[int] = None):
        """数值指标只写入 wandb，不在控制台刷进度。"""
        if self.use_wandb:
            self.wandb.log(dic, step=step)

    def watch(self, model):
        if self.use_wandb:
            self.wandb.watch(model, log="all", log_freq=1000)

    def finish(self):
        if self.use_wandb and self.run is not None:
            self.run.finish()
