"""
检查数据形状和配置匹配
"""
import numpy as np
import yaml
import sys
import os


def check_data_shape(npz_path):
    """检查NPZ文件的形状"""
    try:
        data = np.load(npz_path)
        volume = data['data']
        print(f"  File: {os.path.basename(npz_path)}")
        print(f"  Shape: {volume.shape} [slices, height, width]")
        print(f"  Dtype: {volume.dtype}")
        print(f"  Value range: [{volume.min():.2f}, {volume.max():.2f}]")
        return volume.shape
    except Exception as e:
        print(f"  Error loading {npz_path}: {e}")
        return None


def check_config(config_path):
    """检查配置文件"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        img_path = config.get('img_path', '')
        img_size = config.get('img_size', [])
        
        print(f"  Config: {os.path.basename(config_path)}")
        print(f"  img_path: {img_path}")
        print(f"  img_size: {img_size}")
        
        return img_path, img_size
    except Exception as e:
        print(f"  Error loading config: {e}")
        return None, None


def main():
    print("=" * 60)
    print("Data Shape and Config Checker")
    print("=" * 60)
    
    # 检查配置文件
    configs = [
        'configs/foot.yaml',
        'configs/verse.yaml',
        'configs/gaussian.yaml',
    ]
    
    print("\nChecking configurations:")
    print("-" * 60)
    
    for config_path in configs:
        if os.path.exists(config_path):
            print(f"\n{config_path}:")
            img_path, img_size = check_config(config_path)
            
            if img_path and os.path.exists(img_path):
                print("\n  Data file:")
                data_shape = check_data_shape(img_path)
                
                if data_shape and img_size:
                    # 检查匹配
                    if isinstance(img_size, int):
                        target_shape = (img_size, img_size, img_size)
                    else:
                        target_shape = tuple(img_size)
                    
                    print(f"\n  Comparison:")
                    print(f"    Data shape:   {data_shape}")
                    print(f"    Target shape: {target_shape}")
                    
                    if data_shape[0] < target_shape[0]:
                        print(f"    ⚠ WARNING: Data has fewer slices ({data_shape[0]}) than target ({target_shape[0]})")
                        print(f"      → Will be resized/interpolated automatically")
                    elif data_shape[0] > target_shape[0]:
                        print(f"    ✓ OK: Data will be cropped from center")
                    else:
                        print(f"    ✓ OK: Slice count matches")
                    
                    if data_shape[1] != data_shape[2]:
                        print(f"    ⚠ Note: Non-square XY plane ({data_shape[1]}×{data_shape[2]})")
                        print(f"      → Will be padded to square")
            else:
                print(f"    ✗ Data file not found: {img_path}")
        else:
            print(f"\n{config_path}: Not found")
    
    # 推荐配置
    print("\n" + "=" * 60)
    print("Recommendations")
    print("=" * 60)
    
    print("\n1. For data with few slices (<64):")
    print("   - Adjust img_size[0] to match or be slightly larger")
    print("   - Example: For 35 slices, use img_size: [32, 256, 256] or [64, 256, 256]")
    
    print("\n2. For data with many slices (>100):")
    print("   - Use img_size: [80, 256, 256] or [128, 256, 256]")
    print("   - Data will be cropped from center")
    
    print("\n3. For non-square XY planes:")
    print("   - Code will automatically pad to square")
    print("   - No manual adjustment needed")
    
    print("\n4. Quick fix for shape mismatch:")
    print("   - Edit your config file's img_size to match data")
    print("   - Or let the code auto-resize (may affect quality)")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
