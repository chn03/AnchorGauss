"""
将RAW格式的CT数据转换为NPZ格式
处理 foot_256x256x256_uint8.raw 文件
"""
import numpy as np
import os


def convert_raw_to_npz(raw_path, output_path, shape, dtype='uint8'):
    """
    将RAW格式的CT数据转换为npz格式
    
    Args:
        raw_path: 输入的.raw文件路径
        output_path: 输出的.npz文件路径
        shape: 数据形状 (depth, height, width) 或 (width, height, depth)
        dtype: 数据类型，如 'uint8', 'uint16', 'float32'
    """
    print("="*60)
    print("Converting RAW format to NPZ format")
    print("="*60)
    
    print(f"\n1. Loading RAW file: {raw_path}")
    print(f"   Expected shape: {shape}")
    print(f"   Data type: {dtype}")
    
    # 读取RAW文件
    volume = np.fromfile(raw_path, dtype=dtype)
    
    print(f"   Total elements: {volume.size}")
    expected_size = np.prod(shape)
    print(f"   Expected size: {expected_size}")
    
    if volume.size != expected_size:
        print(f"   WARNING: Size mismatch! {volume.size} != {expected_size}")
        print(f"   Attempting to reshape anyway...")
    
    # 重塑为3D数组
    print(f"\n2. Reshaping data...")
    try:
        # RAW文件通常按 C-order (row-major) 存储
        # 对于 foot_256x256x256，可能是 (256, 256, 256)
        volume = volume.reshape(shape)
        print(f"   Reshaped to: {volume.shape}")
    except ValueError as e:
        print(f"   ERROR: Cannot reshape - {e}")
        return None
    
    print(f"   Original dtype: {volume.dtype}")
    print(f"   Value range: [{volume.min()}, {volume.max()}]")
    print(f"   Mean: {volume.mean():.2f}, Std: {volume.std():.2f}")
    
    # 转换为float32
    print(f"\n3. Converting to float32...")
    volume = volume.astype(np.float32)
    
    # 如果是uint8，可能需要归一化或缩放
    # 对于CT数据，uint8通常需要映射回HU值
    # 这里保持原始值，让模型自己处理
    
    print(f"   Converted dtype: {volume.dtype}")
    
    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"   Created directory: {output_dir}")
    
    # 保存为npz格式
    print(f"\n4. Saving to NPZ format...")
    np.savez(output_path, data=volume)
    print(f"   Saved to: {output_path}")
    
    # 验证
    print(f"\n5. Verification:")
    verify_data = np.load(output_path)
    print(f"   Keys: {list(verify_data.keys())}")
    print(f"   Shape: {verify_data['data'].shape}")
    print(f"   Dtype: {verify_data['data'].dtype}")
    print(f"   Size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    
    print("\n" + "="*60)
    print("Conversion completed successfully!")
    print("="*60)
    
    return verify_data['data'].shape


def convert_foot_data():
    """
    专门转换 foot_256x256x256_uint8.raw 文件
    """
    # 输入文件路径
    input_file = r"e:\3DGR-CT\data\raw\foot_256x256x256_uint8.raw"
    
    # 输出文件路径
    output_file = r"e:\3DGR-CT\data\AAPM-chest(512)\foot_256_3d.npz"
    
    # 数据形状：从文件名可知是 256x256x256
    # 需要确定维度顺序，通常RAW文件是 (Z, Y, X) 或 (X, Y, Z)
    shape = (256, 256, 256)  # 假设是 (depth, height, width)
    
    # 数据类型
    dtype = 'uint8'
    
    print(f"\nProcessing foot CT data...")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    
    result_shape = convert_raw_to_npz(input_file, output_file, shape, dtype)
    
    if result_shape:
        print(f"\nFinal data shape: {result_shape}")
        print(f"\nYou can now update the config file:")
        print(f"  data: foot_256_3d")
        print(f"  img_path: ./data/AAPM-chest(512)/foot_256_3d.npz")
        print(f"  img_size:")
        print(f"  - 256")
        print(f"  - 256")
        print(f"  - 256")
    
    return result_shape


if __name__ == "__main__":
    try:
        convert_foot_data()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
