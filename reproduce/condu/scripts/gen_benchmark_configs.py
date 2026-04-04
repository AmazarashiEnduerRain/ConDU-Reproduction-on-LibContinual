"""
Generate per-experiment YAML configs for ConDU reproduction.

Reads LibContinual/config/condu.yaml as the base template and produces:
  1. MTIL           (FT + LoRA)  eval_mode=mixed
  2. agnostic_MTIL  (FT + LoRA)  eval_mode=agnostic
  3. fewshot_MTIL   (FT + LoRA)  eval_mode=mixed
  4. ablation_expert_prototype   (FT only)
  5. ablation_no_rescaler        (FT only)
"""

import yaml
import copy
from pathlib import Path

LIBCONTINUAL_ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = LIBCONTINUAL_ROOT / 'config' / 'condu.yaml'
OUT_DIR = LIBCONTINUAL_ROOT / 'config'

# ---- Learning rates per benchmark ----
LR_FT       = [5e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 5e-5, 1e-5, 1e-5, 1e-5]
LR_FT_FS    = [5e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 5e-5, 1e-5, 1e-5]
LR_LORA     = [1e-3, 5e-4, 2e-3, 2e-3, 1.5e-4, 1e-5, 2e-3, 1e-3, 1.5e-4, 2e-3, 1.5e-3]
LR_LORA_FS  = [3e-3, 8e-4, 1.5e-3, 2e-3, 3e-4, 1e-5, 2e-3, 2.5e-3, 3e-4, 2e-3, 2e-3]

AGNOSTIC_KWARGS = {
    'agnostic_aggregation': 'confidence_weighted',
    'agnostic_weight_temperature': 0.3,
    'agnostic_pretrained_score': 0.0,
    'agnostic_dynamic_topk': True,
    'agnostic_keep_mass': {
        'default': 0.75,
        'Aircraft': 0.01,
        'CIFAR100': 0.03,
        'DTD': 0.01,
        'Flowers': 0.10,
        'Food': 0.18,
        'OxfordPet': 0.20,
        'StanfordCars': 0.15,
        'SUN397': 0.10,
    },
    'agnostic_min_keep': {
        'default': 2,
        'Aircraft': 1,
        'CIFAR100': 1,
        'DTD': 1,
        'Flowers': 1,
        'Food': 1,
        'OxfordPet': 1,
        'StanfordCars': 1,
        'SUN397': 1,
    },
    'agnostic_own_weight_floor': {
        'default': 0.0,
        'Aircraft': 0.98,
        'CIFAR100': 0.95,
        'DTD': 0.98,
        'Flowers': 0.88,
        'Food': 0.70,
        'OxfordPet': 0.75,
        'StanfordCars': 0.80,
        'SUN397': 0.88,
    },
    'agnostic_preserve_own_expert': True,
    'diagnose_seen_agnostic': True,
    'diagnose_reconstruction': True,
}

# ---- Experiment definitions ----
EXPERIMENTS = {
    # ===== 1. MTIL benchmark =====
    'MTIL_FT': {
        'max_iterations': 1000, 'task_learning_rates': LR_FT,
        'few_shot': 0, 'block_layer': None,
        'eval_mode': 'mixed',
        'original_impl': True,
    },
    'MTIL_LoRA': {
        'max_iterations': 1000, 'task_learning_rates': LR_LORA,
        'few_shot': 0, 'block_layer': 'ResidualAttentionBlock_MLP_LoRA',
        'eval_mode': 'mixed',
        'original_impl': True,
    },

    # ===== 2. Task-agnostic MTIL =====
    'agnostic_MTIL_FT': {
        'max_iterations': 1000, 'task_learning_rates': LR_FT,
        'few_shot': 0, 'block_layer': None,
        'eval_mode': 'agnostic',
        'original_impl': True,
        'classifier_overrides': AGNOSTIC_KWARGS,
    },
    'agnostic_MTIL_LoRA': {
        'max_iterations': 1000, 'task_learning_rates': LR_LORA,
        'few_shot': 0, 'block_layer': 'ResidualAttentionBlock_MLP_LoRA',
        'eval_mode': 'agnostic',
        'original_impl': True,
        'classifier_overrides': AGNOSTIC_KWARGS,
    },

    # ===== 3. Few-shot MTIL =====
    'fewshot_MTIL_FT': {
        'max_iterations': 500, 'task_learning_rates': LR_FT_FS,
        'few_shot': 5, 'block_layer': None,
        'eval_mode': 'mixed',
        'original_impl': True,
    },
    'fewshot_MTIL_LoRA': {
        'max_iterations': 500, 'task_learning_rates': LR_LORA_FS,
        'few_shot': 5, 'block_layer': 'ResidualAttentionBlock_MLP_LoRA',
        'eval_mode': 'mixed',
        'original_impl': True,
    },

    # ===== 4. Ablation: expert-space prototypes (FT only) =====
    'ablation_expert_proto_FT': {
        'max_iterations': 1000, 'task_learning_rates': LR_FT,
        'few_shot': 0, 'block_layer': None,
        'eval_mode': 'mixed',
        'expert_prototype': True,
        'original_impl': True,
    },

    # ===== 5. Ablation: no rescaler (FT only) =====
    'ablation_no_rescaler_FT': {
        'max_iterations': 1000, 'task_learning_rates': LR_FT,
        'few_shot': 0, 'block_layer': None,
        'eval_mode': 'mixed',
        'use_rescaler': False,
        'original_impl': True,
    },
}


def deep_update(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_update(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)


def main():
    with open(BASE_CONFIG, 'r', encoding='utf-8') as f:
        base = yaml.safe_load(f)

    for exp_name, params in EXPERIMENTS.items():
        cfg = copy.deepcopy(base)

        # Training parameters
        cfg['max_iterations'] = params['max_iterations']
        cfg['task_learning_rates'] = params['task_learning_rates']
        if 'batch_size' in params:
            cfg['batch_size'] = params['batch_size']

        # Classifier kwargs
        cfg['classifier']['kwargs']['few_shot'] = params['few_shot']
        cfg['classifier']['kwargs']['eval_mode'] = params['eval_mode']
        if 'classifier_overrides' in params:
            deep_update(cfg['classifier']['kwargs'], params['classifier_overrides'])

        # Ablation switches
        if 'expert_prototype' in params:
            cfg['classifier']['kwargs']['expert_prototype'] = params['expert_prototype']
        if 'use_rescaler' in params:
            cfg['classifier']['kwargs']['use_rescaler'] = params['use_rescaler']

        # Backbone: original OpenAI/ConDU layout + optional LoRA block
        cfg['backbone']['kwargs']['original_impl'] = params.get('original_impl', True)
        if params['block_layer']:
            cfg['backbone']['kwargs']['block_layer'] = params['block_layer']
        elif 'block_layer' in cfg.get('backbone', {}).get('kwargs', {}):
            del cfg['backbone']['kwargs']['block_layer']

        # Save path per experiment
        cfg['save_path'] = f'./log/condu_{exp_name}'

        out_path = OUT_DIR / f'condu_{exp_name}.yaml'
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(f'# Auto-generated config for experiment: {exp_name}\n')
            f.write(f'# Generated by scripts/gen_benchmark_configs.py\n\n')
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        print(f'  Generated: config/condu_{exp_name}.yaml')

    print(f'\nTotal: {len(EXPERIMENTS)} configs generated.')


if __name__ == '__main__':
    main()
