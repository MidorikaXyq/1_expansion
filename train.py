# siestapp/train.py
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


from config import Config
from models.smallcnn import SmallCNN
from models.goodcnn import GoodCNN
from stream.data_build import build_cifar100, StreamLoader
from replay.buffer import ReplayBuffer
from awake.trainer import AwakeTrainer
from sleep.orchestrator import SleepOrchestrator
from utils.logging import Logger
from sleep.saturation import SaturationTracker

def build_val_loader(root="./dataset", batch_size=256):
    ds_test = build_cifar100(root=root, train=False)
    return DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--commit_with_acceptance", action="store_true",
                        help="Try expansion on clone and commit only if accepted.")
    parser.add_argument("--enable_expansion", action="store_true",
                        help="Enable expansion steps during Sleep.")
    args = parser.parse_args()

    cfg = Config()
    cfg.use_wandb = bool(args.use_wandb)
    cfg.enable_expansion = bool(args.enable_expansion)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    # stream
    ds = build_cifar100(root=cfg.data_root, train=True)
    print("DATASET =", type(ds), "num_classes =", len(getattr(ds, "classes", [])))
    stream = StreamLoader(ds, batch_size=cfg.batch_size, class_inc=cfg.class_incremental, shuffle=True)
    val_loader = build_val_loader(cfg.data_root, batch_size=256)

    # model
    # model = SmallCNN(c1=cfg.c1, c2=cfg.c2, c3=cfg.c3, num_classes=cfg.num_classes).to(device)
    model = GoodCNN(c1=cfg.g1, c2=cfg.g2, c3=cfg.g3, c4=cfg.g4, c5=cfg.g5, c6=cfg.g6, dropout=cfg.dropout, num_classes=cfg.num_classes).to(device)

    # opt
    opt = optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)

    # replay
    buffer = ReplayBuffer(capacity=cfg.buffer_size, num_classes=cfg.num_classes, device=device)

    tracker = SaturationTracker(ema=0.99)

    # trainer
    trainer = AwakeTrainer(model, opt, buffer, device=device,
                           use_derpp=cfg.use_derpp, alpha=0.5, beta=0.5,
                           tracker=tracker, track_g_new=True)

    # logger
    logger = Logger(use_wandb=cfg.use_wandb, project="SIESTApp-CIFAR100", config=vars(cfg))
    logger.watch(model)
    logger.info(f"EXPANSION ENABLED: {cfg.enable_expansion}")

    # sleep orchestrator（带 logger）
    sleeper = SleepOrchestrator(model, opt, buffer, device=device,
                                expand_topk=cfg.expand_topk, expand_delta=cfg.expand_delta,
                                ft_steps=cfg.ft_steps,
                                logger=logger,
                                commit_with_acceptance=bool(args.commit_with_acceptance),
                                enable_expansion=cfg.enable_expansion,
                                sleep_interval_steps=cfg.sleep_every_steps,
                                tracker=tracker,  # <<< 新增
                                sat_qI=0.7, sat_qG=0.7,
                                # --- NEW: expansion trigger ---
                                exp_trigger_enabled=cfg.exp_trigger_enabled,
                                exp_trigger_min_seen=cfg.exp_trigger_min_seen,
                                exp_trigger_min_buffer_len=cfg.exp_trigger_min_buffer_len,
                                exp_trigger_p_thr=cfg.exp_trigger_p_thr,
                                exp_trigger_f_thr=cfg.exp_trigger_f_thr,
                                exp_trigger_patience=cfg.exp_trigger_patience,
                                exp_trigger_cooldown_sleeps=cfg.exp_trigger_cooldown_sleeps,
                                exp_trigger_score_abs=cfg.exp_trigger_score_abs,
                                exp_trigger_score_z=cfg.exp_trigger_score_z,
                                exp_trigger_candidate_topm=cfg.exp_trigger_candidate_topm,
                                exp_trigger_allow_rank_only=cfg.exp_trigger_allow_rank_only,
                                enable_saturation=True
                                )  # <<< 新增（观测阈值）

    steps = 0
    sleep_id = 0

    # 这里以 “训练预算” 为总步数；如果你更想以数据集长度为总数，也可以设 total=len(stream.indices)
    pbar = tqdm(total=cfg.epochs_like_steps,
                desc="Online training",
                unit="sample")

    next_sleep_at = cfg.min_sleep_steps
    while not stream.finished() and steps < cfg.epochs_like_steps:
        try:
            x, y = next(stream)
        except StopIteration:
            break

        metrics = trainer.step(x, y, replay_ratio=cfg.replay_ratio)

        # 步数 + 进度条更新
        batch_sz = x.size(0)
        steps += batch_sz
        pbar.update(batch_sz)

        # 实时显示 loss / acc
        pbar.set_postfix({
            "loss": f"{metrics['loss']:.4f}",
            "acc": f"{metrics['acc']:.4f}",
        })

        if steps % 512 == 0:
            logger.log({
                "online/acc": metrics["acc"],
                "online/loss": metrics["loss"],
                "global/steps": steps
            }, step=steps)

        # 固定 sleep 节奏
        if steps >= next_sleep_at:
            next_sleep_at += cfg.sleep_every_steps
            sleep_id += 1
            logger.section(f"ENTER SLEEP #{sleep_id} @ seen={steps} samples")
            summary = sleeper.run(val_loader,
                                  accept_eps=cfg.accept_eps,
                                  accept_tau=cfg.accept_tau)
            logger.log({
                "sleep/id": sleep_id,
                "sleep/pre_acc": summary["pre_acc"],
                "sleep/post_acc": summary["post_acc"],
                "sleep/delta_acc": summary["delta_acc"],
                "sleep/delta_params": summary["delta_params"],
                "sleep/accepted": int(summary["accepted"]),
                "global/steps": steps
            }, step=steps)
            logger.section(f"EXIT SLEEP #{sleep_id}")

    pbar.close()

    # 期末验证
    from sleep.expansion import acceptance_test
    acc, params = acceptance_test(model, val_loader, device=device)
    logger.log({"final/acc": acc, "final/params": params}, step=steps)
    print(f"[FINAL] acc={acc:.4f}, params={params/1e6:.3f}M")
    logger.finish()

if __name__ == "__main__":
    main()
