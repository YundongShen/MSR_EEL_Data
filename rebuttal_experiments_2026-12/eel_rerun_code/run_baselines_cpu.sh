#!/bin/bash
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="" HF_HOME=/tmp/claude-15655/-proj-test-extender-ICLR/c14e1f22-b846-45fd-ab75-2f5ab747dae9/scratchpad/hf_cache PYTHONPATH=/tmp/claude-15655/-proj-test-extender-ICLR/c14e1f22-b846-45fd-ab75-2f5ab747dae9/scratchpad/pylibs_bm25 TOKENIZERS_PARALLELISM=false
PY=/proj/test_extender/ICLR/EditBoundaryDetection/gpu_env312/bin/python; A="--instances /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_processed/instances_full_v1.jsonl --tier3 /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_cache/tier3_hunks.jsonl"
$PY baselines_bm25.py $A --output logs/baseline_bm25.json
$PY baselines_pretrained.py --model microsoft/codebert-base $A --output logs/baseline_codebert.json
$PY baselines_pretrained.py --model microsoft/graphcodebert-base $A --output logs/baseline_graphcodebert.json
$PY baselines_extra.py --mode codet5 $A --output logs/baseline_codet5.json
$PY baselines_extra.py --mode coderetriever --model microsoft/graphcodebert-base $A --output logs/baseline_pooler_graphcodebert.json
$PY baselines_extra.py --mode cross_encoder $A --output logs/baseline_cross_encoder.json
echo ALL_DONE
