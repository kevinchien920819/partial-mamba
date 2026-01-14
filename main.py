from types import SimpleNamespace
import torch 
import os 
import yaml
from src.model.model import MixBiMamba
from src.data_util.dataset import PartailspoofDataset, collate_fn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
import argparse
import wandb
import logging 
import datetime
import random
from src.util.logging import init_logger
import torch.nn.functional as F


def seg_loss(logits, seg_label_tensors, seg_key, fallback_label, class_weights, device):
    seg_label_tensor = seg_label_tensors.get(seg_key)
    if seg_label_tensor is None:
        return F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            fallback_label.unsqueeze(1).expand_as(logits[:, :, 0]).reshape(-1),
            weight=class_weights
        )
    seg_label_tensor = seg_label_tensor.to(device)
    t = min(logits.shape[1], seg_label_tensor.shape[1])
    return F.cross_entropy(
        logits[:, :t, :].reshape(-1, logits.shape[-1]),
        seg_label_tensor[:, :t].reshape(-1),
        ignore_index=-100,
        weight=class_weights
    )

def compute_eer(labels, scores):
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores)
    pos_total = np.sum(labels == 1)
    neg_total = np.sum(labels == 0)
    if pos_total == 0 or neg_total == 0:
        return 0.0
    order = np.argsort(-scores)
    labels_sorted = labels[order]
    tp = np.cumsum(labels_sorted == 1)
    fp = np.cumsum(labels_sorted == 0)
    tpr = tp / pos_total
    fpr = fp / neg_total
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return float((fnr[idx] + fpr[idx]) / 2.0)

def train_one_epoch(model, train_loader, optimizer, criterion, class_weights, device, logger):
    """
    Train for one epoch.
    
    Args:
        model: Model instance
        train_loader: DataLoader for training
        optimizer: Optimizer instance
        criterion: Loss function
        device: Device to train on
        logger: Logger instance
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    running_loss = 0.0
    num_batches = 0
    correct = 0
    total = 0
    
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc="Training", leave=True)
    for batch_idx, batch_data in pbar:
        # Unpack batch (collate_fn returns waveforms, lengths, labels, seg_label_tensors)
        waveforms, lengths, labels, seg_label_tensors = batch_data
        waveforms = waveforms.to(device)
        labels = labels.to(device)
        
        # Add channel dimension if needed: (B, T) -> (B, T, 1)
        if waveforms.ndim == 2:
            waveforms = waveforms.unsqueeze(-1)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(waveforms)  # dict with logits_80ms, logits_160ms, logits_320ms, logits_utt
        
        # Compute loss (combine multi-scale logits)
        # Use segment-level labels when available; otherwise fall back to utt labels

        loss_80ms = seg_loss(outputs['logits_80ms'], seg_label_tensors, 0.08, labels, class_weights, device)
        loss_160ms = seg_loss(outputs['logits_160ms'], seg_label_tensors, 0.16, labels, class_weights, device)
        loss_320ms = seg_loss(outputs['logits_320ms'], seg_label_tensors, 0.32, labels, class_weights, device)
        
        # Utterance-level loss
        loss_utt = criterion(outputs['logits_utt'], labels)
        
        # Combined loss with equal weighting
        loss = loss_80ms + loss_160ms + loss_320ms + loss_utt
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Accumulate loss
        running_loss += loss.item()
        num_batches += 1
        
        # # Log every N batches
        # if (batch_idx + 1) % 50 == 0:
        #     avg_loss = running_loss / num_batches
        #     logger.info(f"Batch [{batch_idx+1}/{len(train_loader)}], Loss: {avg_loss:.4f}")
    
    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss

def eval_one_epoch(model, eval_loader, criterion, class_weights, device, logger):
    """
    Evaluate for one epoch.
    """
    model.eval()
    running_loss = 0.0
    running_loss_80 = 0.0
    running_loss_160 = 0.0
    running_loss_320 = 0.0
    running_loss_utt = 0.0
    num_batches = 0
    all_labels = []
    all_scores = []
    seg_eer_data = {
        0.08: {"labels": [], "scores": []},
        0.16: {"labels": [], "scores": []},
        0.32: {"labels": [], "scores": []},
    }
    correct = 0
    total = 0
    seg_acc = {
        0.08: {"correct": 0, "total": 0},
        0.16: {"correct": 0, "total": 0},
        0.32: {"correct": 0, "total": 0},
    }

    with torch.no_grad():
        pbar = tqdm(enumerate(eval_loader), total=len(eval_loader), desc="Eval", leave=True)
        for batch_idx, batch_data in pbar:
            waveforms, lengths, labels, seg_label_tensors = batch_data
            waveforms = waveforms.to(device)
            labels = labels.to(device)

            if waveforms.ndim == 2:
                waveforms = waveforms.unsqueeze(-1)

            outputs = model(waveforms)

            loss_80ms = seg_loss(outputs['logits_80ms'], seg_label_tensors, 0.08, labels, class_weights, device)
            loss_160ms = seg_loss(outputs['logits_160ms'], seg_label_tensors, 0.16, labels, class_weights, device)
            loss_320ms = seg_loss(outputs['logits_320ms'], seg_label_tensors, 0.32, labels, class_weights, device)
            loss_utt = criterion(outputs['logits_utt'], labels)
            loss = loss_80ms + loss_160ms + loss_320ms + loss_utt

            running_loss += loss.item()
            running_loss_80 += loss_80ms.item()
            running_loss_160 += loss_160ms.item()
            running_loss_320 += loss_320ms.item()
            running_loss_utt += loss_utt.item()
            num_batches += 1

            preds = torch.argmax(outputs['logits_utt'], dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            probs = torch.softmax(outputs['logits_utt'], dim=1)[:, 1]
            all_labels.append(labels.detach().cpu().numpy())
            all_scores.append(probs.detach().cpu().numpy())

            for seg_key, logits_key in [
                (0.08, "logits_80ms"),
                (0.16, "logits_160ms"),
                (0.32, "logits_320ms"),
            ]:
                seg_labels = seg_label_tensors.get(seg_key)
                if seg_labels is None:
                    continue
                seg_logits = outputs[logits_key]
                t = min(seg_logits.shape[1], seg_labels.shape[1])
                seg_probs = torch.softmax(seg_logits[:, :t, :], dim=-1)[:, :, 1]
                seg_preds = torch.argmax(seg_logits[:, :t, :], dim=-1)
                seg_labels = seg_labels[:, :t].to(device)
                mask = seg_labels != -100
                if mask.any():
                    seg_eer_data[seg_key]["labels"].append(
                        seg_labels[mask].detach().cpu().numpy()
                    )
                    seg_eer_data[seg_key]["scores"].append(
                        seg_probs[mask].detach().cpu().numpy()
                    )
                    seg_acc[seg_key]["correct"] += (seg_preds[mask] == seg_labels[mask]).sum().item()
                    seg_acc[seg_key]["total"] += mask.sum().item()

    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    avg_loss_80 = running_loss_80 / num_batches if num_batches > 0 else 0.0
    avg_loss_160 = running_loss_160 / num_batches if num_batches > 0 else 0.0
    avg_loss_320 = running_loss_320 / num_batches if num_batches > 0 else 0.0
    avg_loss_utt = running_loss_utt / num_batches if num_batches > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    acc_80 = seg_acc[0.08]["correct"] / seg_acc[0.08]["total"] if seg_acc[0.08]["total"] > 0 else 0.0
    acc_160 = seg_acc[0.16]["correct"] / seg_acc[0.16]["total"] if seg_acc[0.16]["total"] > 0 else 0.0
    acc_320 = seg_acc[0.32]["correct"] / seg_acc[0.32]["total"] if seg_acc[0.32]["total"] > 0 else 0.0
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])
    all_scores = np.concatenate(all_scores) if all_scores else np.array([])
    eer = compute_eer(all_labels, all_scores) if all_labels.size > 0 else 0.0
    eer_80 = 0.0
    eer_160 = 0.0
    eer_320 = 0.0
    if seg_eer_data[0.08]["labels"]:
        eer_80 = compute_eer(
            np.concatenate(seg_eer_data[0.08]["labels"]),
            np.concatenate(seg_eer_data[0.08]["scores"]),
        )
    if seg_eer_data[0.16]["labels"]:
        eer_160 = compute_eer(
            np.concatenate(seg_eer_data[0.16]["labels"]),
            np.concatenate(seg_eer_data[0.16]["scores"]),
        )
    if seg_eer_data[0.32]["labels"]:
        eer_320 = compute_eer(
            np.concatenate(seg_eer_data[0.32]["labels"]),
            np.concatenate(seg_eer_data[0.32]["scores"]),
        )

    return {
        "loss": avg_loss,
        "loss_80ms": avg_loss_80,
        "loss_160ms": avg_loss_160,
        "loss_320ms": avg_loss_320,
        "loss_utt": avg_loss_utt,
        "accuracy": accuracy,
        "acc_80ms": acc_80,
        "acc_160ms": acc_160,
        "acc_320ms": acc_320,
        "eer": eer,
        "eer_80ms": eer_80,
        "eer_160ms": eer_160,
        "eer_320ms": eer_320,
    }

def args_to_dict(args: SimpleNamespace) -> dict:
    serialized = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            serialized[key] = str(value)
        elif isinstance(value, torch.device):
            serialized[key] = str(value)
        else:
            serialized[key] = value
    return serialized


def compute_class_weights(labels, num_classes=2):
    counts = np.bincount(labels, minlength=num_classes)
    total = counts.sum()
    safe_counts = np.maximum(counts, 1)
    weights = total / (num_classes * safe_counts)
    return torch.tensor(weights, dtype=torch.float)


def main(args: argparse.Namespace):
    """
    Main training loop.
    """
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create save directory with timestamp
    if hasattr(args, 'experiment_name') and args.experiment_name:
        save_dir = Path(args.save_dir) / args.experiment_name
    else:
        save_dir = Path(args.save_dir) / f"experiment_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save args for reproducibility
    args_path = save_dir / "args.yaml"
    with open(args_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(args_to_dict(args), f, sort_keys=False)

    # Setup logging
    log_file = save_dir / f"train_{timestamp}.log"
    logger = init_logger(log_file)
    
    logger.info(f"Save directory: {save_dir}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Batch size: {args.batch_size}, Epochs: {args.epochs}, LR: {args.lr}")
    logger.info(f"Seed: {args.seed}")

    # Seed for reproducibility
    if args.seed is not None:
        torch.manual_seed(args.seed)
    
    # Initialize WandB (optional)
    logger.info("Initializing WandB...")
    if hasattr(args, 'wandb_run_name') and args.wandb_run_name:
        wandb.init(project="partial-mamba", name=f'{args.wandb_run_name}_{timestamp}', config=vars(args))
 
    # Initialize model
    logger.info("Initializing model...")
    model = MixBiMamba(args).to(args.device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total model parameters: {total_params:,}")
    
    # Initialize dataset and dataloader
    logger.info("Loading dataset...")
    train_dataset = PartailspoofDataset(
        root_dir=args.data_dir,
        split='train',
        segment=args.segment,
        sample_rate=args.sample_rate,
        target_length_sec=args.target_length_sec,
        repeat_pad=args.repeat_pad,
        use_rawboost=args.use_rawboost,
        rawboost_algo=args.algo,
        args=args 
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )

    train_labels = [sample["utt_label"] for sample in train_dataset.samples]
    class_weights = compute_class_weights(train_labels, num_classes=args.num_classes).to(args.device)
    logger.info(f"Class counts: {np.bincount(train_labels, minlength=args.num_classes).tolist()}")
    logger.info(f"Class weights: {class_weights.detach().cpu().tolist()}")
    
    # Evaluation datasets/loaders (dev + eval splits)
    dev_dataset = PartailspoofDataset(
        root_dir=args.data_dir,
        split='dev',
        segment=args.segment,
        sample_rate=args.sample_rate,
        target_length_sec=args.target_length_sec,
        repeat_pad=args.repeat_pad,
        use_rawboost=False,
        rawboost_algo=0,
        args=args
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    eval_dataset = PartailspoofDataset(
        root_dir=args.data_dir,
        split='eval',
        segment=args.segment,
        sample_rate=args.sample_rate,
        target_length_sec=args.target_length_sec,
        repeat_pad=args.repeat_pad,
        use_rawboost=False,
        rawboost_algo=0,
        args=args
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Number of train batches per epoch: {len(train_loader)}")
    logger.info(f"Dev dataset size: {len(dev_dataset)}")
    logger.info(f"Number of dev batches per epoch: {len(dev_loader)}")
    logger.info(f"Eval dataset size: {len(eval_dataset)}")
    logger.info(f"Number of eval batches per epoch: {len(eval_loader)}")
    
    # Initialize optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas = (0.9, 0.999),
        weight_decay=args.weight_decay
    )
    
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.min_lr
    )
    
    # Loss function
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    
    logger.info("=" * 80)
    logger.info("Starting training...")
    logger.info("=" * 80)
    
    # Training loop
    best_dev_loss = float("inf")
    no_improve_epochs = 0
    for epoch in range(args.epochs):
        logger.info(f"Epoch [{epoch+1}/{args.epochs}]")
        
        # Train one epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, class_weights, args.device, logger)
        scheduler.step()
        
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        dev_metrics = None
        eval_metrics = None
        if (epoch + 1) % args.val_interval == 0 and args.val_eval:
            dev_metrics = eval_one_epoch(model, dev_loader, criterion, class_weights, args.device, logger)
            eval_metrics = eval_one_epoch(model, eval_loader, criterion, class_weights, args.device, logger)
            logger.info(
                "Dev Loss: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f}, utt {:.4f}) | "
                "Acc: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f}) | "
                "EER: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f})".format(
                    dev_metrics["loss"],
                    dev_metrics["loss_80ms"],
                    dev_metrics["loss_160ms"],
                    dev_metrics["loss_320ms"],
                    dev_metrics["loss_utt"],
                    dev_metrics["accuracy"],
                    dev_metrics["acc_80ms"],
                    dev_metrics["acc_160ms"],
                    dev_metrics["acc_320ms"],
                    dev_metrics["eer"],
                    dev_metrics["eer_80ms"],
                    dev_metrics["eer_160ms"],
                    dev_metrics["eer_320ms"],
                )
            )
            logger.info(
                "Eval Loss: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f}, utt {:.4f}) | "
                "Acc: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f}) | "
                "EER: {:.4f} (80ms {:.4f}, 160ms {:.4f}, 320ms {:.4f})".format(
                    eval_metrics["loss"],
                    eval_metrics["loss_80ms"],
                    eval_metrics["loss_160ms"],
                    eval_metrics["loss_320ms"],
                    eval_metrics["loss_utt"],
                    eval_metrics["accuracy"],
                    eval_metrics["acc_80ms"],
                    eval_metrics["acc_160ms"],
                    eval_metrics["acc_320ms"],
                    eval_metrics["eer"],
                    eval_metrics["eer_80ms"],
                    eval_metrics["eer_160ms"],
                    eval_metrics["eer_320ms"],
                )
            )
            if dev_metrics["loss"] < best_dev_loss:
                best_dev_loss = dev_metrics["loss"]
                no_improve_epochs = 0
                best_ckpt_path = save_dir / "checkpoint_best.pt"
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': train_loss,
                    'dev_loss': dev_metrics["loss"],
                    'eval_loss': eval_metrics["loss"],
                }, best_ckpt_path)
                logger.info(f"Saved best checkpoint to {best_ckpt_path}")
            else:
                no_improve_epochs += 1
                if args.early_stop > 0 and no_improve_epochs >= args.early_stop:
                    logger.info(
                        "Early stopping: no dev loss improvement for %d epochs.",
                        args.early_stop,
                    )
                    break

        # Log to WandB
        if hasattr(args, 'wandb_run_name') and args.wandb_run_name:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'learning_rate': scheduler.get_last_lr()[0],
                'dev_loss': dev_metrics["loss"] if dev_metrics else None,
                'dev_loss_80ms': dev_metrics["loss_80ms"] if dev_metrics else None,
                'dev_loss_160ms': dev_metrics["loss_160ms"] if dev_metrics else None,
                'dev_loss_320ms': dev_metrics["loss_320ms"] if dev_metrics else None,
                'dev_loss_utt': dev_metrics["loss_utt"] if dev_metrics else None,
                'dev_accuracy': dev_metrics["accuracy"] if dev_metrics else None,
                'dev_acc_80ms': dev_metrics["acc_80ms"] if dev_metrics else None,
                'dev_acc_160ms': dev_metrics["acc_160ms"] if dev_metrics else None,
                'dev_acc_320ms': dev_metrics["acc_320ms"] if dev_metrics else None,
                'dev_eer': dev_metrics["eer"] if dev_metrics else None,
                'dev_eer_80ms': dev_metrics["eer_80ms"] if dev_metrics else None,
                'dev_eer_160ms': dev_metrics["eer_160ms"] if dev_metrics else None,
                'dev_eer_320ms': dev_metrics["eer_320ms"] if dev_metrics else None,
                'eval_loss': eval_metrics["loss"] if eval_metrics else None,
                'eval_loss_80ms': eval_metrics["loss_80ms"] if eval_metrics else None,
                'eval_loss_160ms': eval_metrics["loss_160ms"] if eval_metrics else None,
                'eval_loss_320ms': eval_metrics["loss_320ms"] if eval_metrics else None,
                'eval_loss_utt': eval_metrics["loss_utt"] if eval_metrics else None,
                'eval_accuracy': eval_metrics["accuracy"] if eval_metrics else None,
                'eval_acc_80ms': eval_metrics["acc_80ms"] if eval_metrics else None,
                'eval_acc_160ms': eval_metrics["acc_160ms"] if eval_metrics else None,
                'eval_acc_320ms': eval_metrics["acc_320ms"] if eval_metrics else None,
                'eval_eer': eval_metrics["eer"] if eval_metrics else None,
                'eval_eer_80ms': eval_metrics["eer_80ms"] if eval_metrics else None,
                'eval_eer_160ms': eval_metrics["eer_160ms"] if eval_metrics else None,
                'eval_eer_320ms': eval_metrics["eer_320ms"] if eval_metrics else None,
            })
        
        # Save checkpoint every N epochs
        if (epoch + 1) % 10 == 0:
            ckpt_path = save_dir / f'checkpoint_epoch_{epoch+1}.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss
            }, ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")
    
    logger.info("=" * 80)
    logger.info(f"Training completed!")
    logger.info(f"Checkpoints saved to: {save_dir}")
    logger.info("=" * 80)
    
    
    # Close WandB
    if hasattr(args, 'wandb_run_name') and args.wandb_run_name:
        wandb.finish()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Partial-Mamba")
    parser.add_argument("--wandb_run_name", default=None, help="WandB run name.")

    parser.add_argument("--data_dir", default="datasets", help="Dataset root directory.")
    parser.add_argument(
        "--segment",
        nargs="+",
        type=float,
        default=[0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64],
        help="Segment lengths in seconds.",
    )
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--target_length_sec", type=float, default=5.0)
    parser.add_argument(
        "--repeat_pad",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ssl_ckpt", default="ckpt/w2v_large_lv_fsh_swbd_cv.pt")
    parser.add_argument("--ssl_out_dim", type=int, default=1024)
    parser.add_argument(
        "--freeze_ssl",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--min_lr", type=float, default=0.000001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument(
        "--val_eval",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--save_dir", default="./checkpoints")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--early_stop",
        type=int,
        default=10,
        help="Stop if dev loss does not improve for N validation epochs (0 disables).",
    )
    
    ##===================================================Mamba Config ======================================================================#
    
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--mamba_num_blocks", type=int, default=6)
    parser.add_argument("--mamba_d_head", type=int, default=64)
    parser.add_argument("--mamba_d_conv", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0)
    ##===================================================Mamba Config ======================================================================#



    
    ##===================================================Rawboost data augmentation ======================================================================#
    parser.add_argument(
        "--use_rawboost",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument('--algo', type=int, default=5, 
                    help='Rawboost algos discriptions. 0: No augmentation 1: LnL_convolutive_noise, 2: ISD_additive_noise, 3: SSI_additive_noise, 4: series algo (1+2+3), \
                          5: series algo (1+2), 6: series algo (1+3), 7: series algo(2+3), 8: parallel algo(1,2) .[default=0]')

    # LnL_convolutive_noise parameters 
    parser.add_argument('--nBands', type=int, default=5, 
                    help='number of notch filters.The higher the number of bands, the more aggresive the distortions is.[default=5]')
    parser.add_argument('--minF', type=int, default=20, 
                    help='minimum centre frequency [Hz] of notch filter.[default=20] ')
    parser.add_argument('--maxF', type=int, default=8000, 
                    help='maximum centre frequency [Hz] (<sr/2)  of notch filter.[default=8000]')
    parser.add_argument('--minBW', type=int, default=100, 
                    help='minimum width [Hz] of filter.[default=100] ')
    parser.add_argument('--maxBW', type=int, default=1000, 
                    help='maximum width [Hz] of filter.[default=1000] ')
    parser.add_argument('--minCoeff', type=int, default=10, 
                    help='minimum filter coefficients. More the filter coefficients more ideal the filter slope.[default=10]')
    parser.add_argument('--maxCoeff', type=int, default=100, 
                    help='maximum filter coefficients. More the filter coefficients more ideal the filter slope.[default=100]')
    parser.add_argument('--minG', type=int, default=0, 
                    help='minimum gain factor of linear component.[default=0]')
    parser.add_argument('--maxG', type=int, default=0, 
                    help='maximum gain factor of linear component.[default=0]')
    parser.add_argument('--minBiasLinNonLin', type=int, default=5, 
                    help=' minimum gain difference between linear and non-linear components.[default=5]')
    parser.add_argument('--maxBiasLinNonLin', type=int, default=20, 
                    help=' maximum gain difference between linear and non-linear components.[default=20]')
    parser.add_argument('--N_f', type=int, default=5, 
                    help='order of the (non-)linearity where N_f=1 refers only to linear components.[default=5]')

    # ISD_additive_noise parameters
    parser.add_argument('--P', type=int, default=10, 
                    help='Maximum number of uniformly distributed samples in [%].[defaul=10]')
    parser.add_argument('--g_sd', type=int, default=2, 
                    help='gain parameters > 0. [default=2]')

    # SSI_additive_noise parameters
    parser.add_argument('--SNRmin', type=int, default=10, 
                    help='Minimum SNR value for coloured additive noise.[defaul=10]')
    parser.add_argument('--SNRmax', type=int, default=40, 
                    help='Maximum SNR value for coloured additive noise.[defaul=40]')
    ##===================================================Rawboost data augmentation ======================================================================#
    args = parser.parse_args()
    main(args)
