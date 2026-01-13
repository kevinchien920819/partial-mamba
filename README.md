
## Training

```
source .venv/bin/activate
uv run main.py \
  --wandb_run_name Bi-Mamba_Partial_v1 \
  --data_dir datasets \
  --segment 0.08 0.16 0.32 \
  --sample_rate 16000 \
  --target_length_sec 5.0 \
  --repeat_pad \
  --ssl_ckpt ckpt/w2v_large_lv_fsh_swbd_cv.pt \
  --ssl_out_dim 1024 \
  --freeze_ssl \
  --epochs 100 \
  --batch_size 32 \
  --val_batch_size 256 \
  --lr 1e-5 \
  --min_lr 1e-6 \
  --weight_decay 1e-5 \
  --num_workers 8 \
  --val_interval 1 \
  --val_eval \
  --save_dir checkpoints \
  --seed 420 \
  --dropout 0.1 \ 
  --num_classes 2 \
  --use_rawboost \
  --algo 5 
```

```
source .venv/bin/activate
uv run main.py \
  --wandb_run_name Bi-Mamba_Partial_v1 \
  --data_dir datasets \
  --segment 0.08 0.16 0.32 \
  --sample_rate 16000 \
  --target_length_sec 5.0 \
  --repeat_pad \
  --ssl_ckpt ckpt/w2v_large_lv_fsh_swbd_cv.pt \
  --ssl_out_dim 1024 \
  --freeze_ssl \
  --epochs 100 \
  --batch_size 32 \
  --val_batch_size 256 \
  --lr 1e-3 \
  --min_lr 2e-6 \
  --weight_decay 5e-5 \
  --num_workers 8 \
  --val_interval 1 \
  --val_eval \
  --save_dir checkpoints \
  --seed 420 \
  --dropout 0.3 \
  --num_classes 2 \
  --use_rawboost \
  --algo 5 \
```