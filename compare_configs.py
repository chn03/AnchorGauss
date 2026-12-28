import yaml
import os
import glob

base_path = r'E:\3DGR-CT\SAGA-CT\configs\saga_chest_6.yaml'
ablation_dir = r'E:\3DGR-CT\SAGA-CT\configs\ablation\innovation_module_configs'
sections_to_check = ['train', 'loss', 'structure', 'ablation', 'gaussian_control', 'convergence_control', 'adaptive_densify', 'base_config']

def load_yaml(path):
    try:
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        return {}

base_cfg = load_yaml(base_path)

files = glob.glob(os.path.join(ablation_dir, '*.yaml'))

for fpath in sorted(files):
    fname = os.path.basename(fpath)
    cfg = load_yaml(fpath)
    if not cfg: continue
    
    diffs = {}
    duplicates = []
    
    for section in sections_to_check:
        if section in cfg:
            if section not in base_cfg:
                diffs[section] = cfg[section]
                continue
            
            if cfg[section] == base_cfg[section]:
                duplicates.append(section)
            elif isinstance(cfg[section], dict) and isinstance(base_cfg[section], dict):
                sect_diffs = {}
                for k, v in cfg[section].items():
                    if k not in base_cfg[section] or base_cfg[section][k] != v:
                        sect_diffs[k] = v
                if sect_diffs:
                    diffs[section] = sect_diffs
            else:
                diffs[section] = cfg[section]

    print(f"--- File: {fname} ---")
    if diffs:
        for sect, d in diffs.items():
            print(f"  [{sect}]: {d}")
    if duplicates:
        print(f"  Duplicates: {', '.join(duplicates)}")
