#!/usr/bin/env python3
import numpy as np
import scipy.io as sio
import os
from pathlib import Path
import argparse


def convert_mat_to_npz(mat_path, output_path, target_size=None):
    """
    将MATLAB .mat 文件中的体数据转换为npz格式，行为严格模仿 convert_nifti_to_npz.py:
    - 如果是3D数组，假设最后一维是切片维（H,W,Z）并转置为 (Z,H,W)
    - 转为 float32，保存为 key='data'
    """
    print(f"Loading MAT file: {mat_path}")
    mat = sio.loadmat(mat_path)

    # 选择最大的 ndarray 变量（跳过 matlab 私有键）
    candidates = [(k, v) for k, v in mat.items() if not k.startswith('__') and isinstance(v, np.ndarray)]
    if not candidates:
        raise ValueError("No ndarray variables found in .mat file.")
    key, volume = max(candidates, key=lambda kv: int(np.prod(kv[1].shape)))

    print(f"Original shape ({key}): {volume.shape}")
    print(f"Original dtype: {volume.dtype}")

    # Squeeze singleton dims
    volume = np.squeeze(volume)
    print(f"After squeeze: {volume.shape}")

    # 如果为3D，假设最后一维为切片维 -> 转置为 [slices, height, width]
    if volume.ndim == 3:
        volume = np.transpose(volume, (2, 0, 1))
        print(f"Transposed shape: {volume.shape}")
    elif volume.ndim == 2:
        # 单张2D，保持 (H, W)
        print("2D array detected; saving as (H, W).")
    else:
        raise ValueError(f"Unsupported ndim: {volume.ndim}")

    volume = volume.astype(np.float32)

    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # 保存为 npz
    np.savez(output_path, data=volume)
    print(f"Saved to: {output_path}")
    print(f"Final shape: {volume.shape}")

    # 验证保存
    verify_data = np.load(output_path)
    print(f"\nVerification:")
    print(f"Keys in npz file: {list(verify_data.keys())}")
    print(f"Data shape: {verify_data['data'].shape}")
    print(f"Data dtype: {verify_data['data'].dtype}")

    return volume.shape


def batch_convert(input_dir, output_dir, pattern="*.mat"):
    input_path = Path(input_dir)
    mat_files = list(input_path.rglob(pattern))
    print(f"Found {len(mat_files)} MAT files")

    os.makedirs(output_dir, exist_ok=True)
    for mat_file in mat_files:
        relative_path = mat_file.relative_to(input_path)
        output_name = str(relative_path).replace('.mat', '.npz')
        output_path = os.path.join(output_dir, output_name)
        print(f"\n{'='*60}")
        print(f"Processing: {mat_file.name}")
        try:
            convert_mat_to_npz(str(mat_file), output_path)
        except Exception as e:
            print(f"Error processing {mat_file}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert MAT CT data to NPZ format')
    parser.add_argument('--input', type=str, required=True,
                        help='Input MAT file or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output NPZ file or directory')
    parser.add_argument('--batch', action='store_true',
                        help='Batch convert all MAT files in input directory')
    args = parser.parse_args()

    if args.batch:
        batch_convert(args.input, args.output)
    else:
        convert_mat_to_npz(args.input, args.output)

    print("\nConversion completed!")


