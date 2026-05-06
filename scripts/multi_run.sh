#!/bin/bash

# eval mind_drive results fine-tuned on bench2drive220 with ppo finetuner
echo "Evaluating mind_drive results fine-tuned on bench2drive220 with ppo finetuner..."
bash scripts/run_parallel_eval.sh \
  -e mind_drive \
  -c scenario \
  -f ppo \
  -p bench2drive220 \
  -s 0 \
  -S \
  -g 2,3,4,5,6,7
sleep 30

bash scripts/clean_all.sh
sleep 10

# eval mind_drive results fine-tuned on bench2drive220 with grpo finetuner
echo "Evaluating mind_drive results fine-tuned on bench2drive220 with grpo finetuner..."
bash scripts/run_parallel_eval.sh \
  -e mind_drive \
  -c scenario \
  -f grpo \
  -p bench2drive220 \
  -s 0 \
  -S \
  -g 2,3,4,5,6,7
sleep 30

bash scripts/clean_all.sh
sleep 10

# pretrained result in leadT12
echo "Evaluating pretrained result in leadT12..."
bash scripts/run_parallel_eval.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft \
  -E  \
  -p leadT12 \
  -s 0 \
  -S \
  -g 2,3,4,5,6,7