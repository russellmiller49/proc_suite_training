# Procedure Suite Phase 2 — User Guide

This guide lists the **commands you’ll actually run** for the Phase 2 (teacher → logits → student distillation) workflow on this machine.

---

## Conda quickstart

### Initialize conda (if `conda` isn’t available in a fresh shell)

```bash
source ~/miniconda3/etc/profile.d/conda.sh
```

### List envs / activate / deactivate

```bash
conda env list
conda activate medparse-py311
conda deactivate
```

---

## Repo setup (run once per conda env)

From the repo root, install the repo in editable mode so `import modules` works even when running `python scripts/...`.

```bash
cd /home/ubuntu/procedure_suite_phase2
conda activate medparse-py311
python -m pip install -e . --no-deps
```

---

## Teacher training (PM3 teacher)

### Train teacher (recommended: use the local model directory)

If you have the local model folder (recommended on this machine):

```bash
cd /home/ubuntu/procedure_suite_phase2
make teacher-train TEACHER_MODEL_NAME="/home/ubuntu/RoBERTa-large-PM-M3-Voc-hf" TEACHER_EPOCHS=3
```

If you want a different output dir:

```bash
cd /home/ubuntu/procedure_suite_phase2
make teacher-train TEACHER_MODEL_NAME="/home/ubuntu/RoBERTa-large-PM-M3-Voc-hf" TEACHER_EPOCHS=3 TEACHER_OUTPUT_DIR=data/models/registry_teacher_asl
```

### Evaluate teacher

```bash
cd /home/ubuntu/procedure_suite_phase2
make teacher-eval
```

---

## Generate teacher logits (for distillation)

### Generate logits using a specific teacher model dir

```bash
cd /home/ubuntu/procedure_suite_phase2
make teacher-logits TEACHER_OUTPUT_DIR=data/models/registry_teacher_asl TEACHER_LOGITS_OUT=data/ml_training/teacher_logits.npz
```

Defaults (if you don’t override):
- `TEACHER_OUTPUT_DIR=data/models/registry_teacher`
- `TEACHER_LOGITS_OUT=data/ml_training/teacher_logits.npz`

---

## Student distillation training (BiomedBERT script)

### Option A: Makefile target (recommended)

```bash
cd /home/ubuntu/procedure_suite_phase2
make student-distill \
  TEACHER_LOGITS_OUT=data/ml_training/teacher_logits.npz \
  STUDENT_DISTILL_OUTPUT_DIR=data/models/roberta_registry_final_10e
```

### Option B: Run the Python training script directly (fully explicit)

```bash
cd /home/ubuntu/procedure_suite_phase2
conda activate medparse-py311

python scripts/train_roberta.py \
  --train-csv data/ml_training/registry_train.csv \
  --val-csv data/ml_training/registry_val.csv \
  --test-csv data/ml_training/registry_test.csv \
  --output-dir data/models/roberta_registry_final_10e \
  --teacher-logits data/ml_training/teacher_logits.npz \
  --distill-alpha 0.5 \
  --distill-temp 2.0 \
  --loss asl \
  --dormant-mode auto \
  --epochs 10 \
  --save-steps 500
```

---

## Checkpointing + resume (student training)

### Enable periodic checkpoints

Use:

```bash
--save-steps 500
```

Checkpoints are written to:
- `data/models/<output-dir>/checkpoints/step-XXXXXXX/`

Each checkpoint includes:
- model + config (standard Transformers `save_pretrained` layout)
- `tokenizer/`
- `training_state.pt` (optimizer/scheduler/scaler + counters)

### Resume from a checkpoint

Add `--resume-from` pointing at a specific checkpoint directory:

```bash
python scripts/train_roberta.py \
  --train-csv data/ml_training/registry_train.csv \
  --val-csv data/ml_training/registry_val.csv \
  --test-csv data/ml_training/registry_test.csv \
  --output-dir data/models/roberta_registry_final_10e \
  --teacher-logits data/ml_training/teacher_logits.npz \
  --distill-alpha 0.5 \
  --distill-temp 2.0 \
  --loss asl \
  --dormant-mode auto \
  --epochs 10 \
  --save-steps 500 \
  --resume-from data/models/roberta_registry_final_10e/checkpoints/step-0000500
```

---

## Common errors (and fixes)

### `ModuleNotFoundError: No module named 'modules'`

Fix permanently (recommended):

```bash
cd /home/ubuntu/procedure_suite_phase2
conda activate medparse-py311
python -m pip install -e . --no-deps
```

Temporary fix (for one command):

```bash
PYTHONPATH=/home/ubuntu/procedure_suite_phase2 python scripts/<script_name>.py ...
```

### Hugging Face 401 / “not a valid model identifier”

You passed a model name that Transformers tried to download from the Hub. Use a **local path** instead:

```bash
TEACHER_MODEL_NAME="/home/ubuntu/RoBERTa-large-PM-M3-Voc-hf"
```

If you *intend* to download from the Hub, use a valid repo id (usually `org/model`) and authenticate (token) as needed.

