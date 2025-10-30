if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=336
model_name=PatchTST
random_seed=2021

# Define multi-scale patch sizes
multi_patch_sizes="24 48 168"

for pred_len in 96 192 336 720
do
    python -u run_longExp.py \
      --random_seed $random_seed \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path electricity.csv \
      --model_id electricity_$seq_len'_'$pred_len \
      --model $model_name \
      --data electricity \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 321 \
      --e_layers 3 \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --fc_dropout 0.2 \
      --head_dropout 0 \
      --patch_len 16 \
      --stride 8 \
      --l_patch_size $multi_patch_sizes \
      --des 'Exp' \
      --train_epochs 100 \
      --patience 3 \
      --itr 1 --batch_size 8 --learning_rate 0.0001 >logs/LongForecasting/$model_name'_electricity_'$seq_len'_'$pred_len.log
done