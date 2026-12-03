# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-meta-glimmer

## What changed and why

Adds a zero-sync chunked Triton `SoftcapLinearCE` kernel (`halo/kernels/softcap_linear_ce.py`) supporting fp32 `tanh` logit softcapping, logit scaling, vocabulary truncation, exact in-register `token_accuracy`, `bf16` autocast safety, 4x-SM persistent occupancy, and both LoRA and full-SFT gradients. Registers `muse_glimmer` and `muse_glimmer_text` in `LIGER_FAMILY_SPECS` with `flce_default=True`, `MuseGlimmerHeadTransform`, multimodal `MuseGlimmerForConditionalGeneration` LCE forward preserving `LigerMuseGlimmerCausalLMOutputWithPast`, and token-threshold hybrid RMSNorm (`MuseGlimmerRMSNorm` with weightless `with_scale=False` layers and `<= 2048` token batches fused via `F.rms_norm`, larger CUDA batches and centered `1 + w` norms routed to `LigerRMSNorm`). Optimizes plain-text offline tokenization (`halo/data/preprocessed/tokenization.py`) with single-pass Rust Rayon `encode_batch_fast`, PyArrow `string_view` casting, inline C++ filtering, and streaming disk-backed `ArrowWriter` output.

## Result

Headline `compare.py` end-to-end `tokens/s` is pending full multi-GPU/H200 run (`baseline: null`, `value: null`). Kernel and tokenization measurements matching `competition/submission.yaml`:

- L40S 48 GB (`V=202048, H=6656`, LoRA-SFT): `T=1024` `26.85 ms` (`2.06x` vs Eager `55.32 ms`, `4.82x` vs Liger `129.27 ms`, `loss_diff=1.91e-5`, `dH_max=1.19e-7`); `T=4096` `105.72 ms` (`2.16x` vs Eager `228.08 ms`, `1.36x` vs Liger `144.24 ms`, `5.07x` less HBM `18415 -> 3632 MiB`); `T=16384` `438.67 ms` / `4048 MiB` where Eager OOMs (`1.03x` vs Liger `450.34 ms`).
- Modal H100 (`V=202048, H=6656`, LoRA-SFT): `T=1024` `8.28 ms` (`1.72x` vs Eager `14.22 ms`, `3.76x` vs Liger `31.13 ms`); `T=4096` `35.54 ms` (`1.61x` vs Eager `57.26 ms`, `1.09x` vs Liger `38.58 ms`, `5.02x` less HBM `18463.2 -> 3679.3 MiB`).
- 16-vCPU Xeon uncached Rayon v2 tokenization (50k docs): `6.66 -> 1.33s` (`5.00x` vs Halo 12-proc default, `37.5k docs/s`, `14.73x` vs 1-proc, bit-exact).

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py --model_name_or_path=meta-models/Muse-Glimmer-30B --dataset=HuggingFaceH4/ultrachat_200k@train_sft --conversation_field=messages --use_liger_kernel=true --use_peft=true --lora_r=16 --lora_alpha=32 --lora_dropout=0.0 --lora_target_modules q_proj k_proj v_proj o_proj --learning_rate=1e-4 --gradient_checkpointing=true --gradient_checkpointing_kwargs='{"use_reentrant": false}' --max_length=4096 --train_on_completions_only=false --remove_unused_columns=false --per_device_train_batch_size=1 --per_device_eval_batch_size=1 --gradient_accumulation_steps=1 --max_steps=25 --train_sampling_strategy=sequential --average_tokens_across_devices=true --optim=adamw_torch_fused --lr_scheduler_type=constant --warmup_steps=0 --weight_decay=0.0 --max_grad_norm=1.0 --seed=42 --data_seed=42 --save_strategy=no --eval_strategy=no --output_dir=/tmp/halo-muse-glimmer-bench --overwrite_output_dir=true --logging_steps=1 --logging_first_step=true --report_to=none --dataloader_num_workers=2 --enable_efficiency_metrics=true
```

Requires 1 GPU (`H200` configured in `run.hardware`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers/Tokenizers, PyArrow, and `liger-kernel`.

## Limits

Full `compare.py` end-to-end 1k..32k H200 SFT sweep not yet run in this submission (`baseline: null`, `value: null`).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
