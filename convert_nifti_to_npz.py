import numpy as np
import os
from pathlib import Path
import argparse
import hashlib
import json


# All four example sources; ATLAS contributes three independent cases.
ILV_EXAMPLE_CASES = (
    ('amos', 'amos_5387'),
    ('atlas', 'BDMAP_00000465'),
    ('atlas', 'BDMAP_00001354'),
    ('atlas', 'BDMAP_00001874'),
    ('ribfrac', 'RibFrac47-image'),
    ('rsna2023', '1061_48417'),
)
ILV_RECIPE = dict(version='ilv_example_ras_128_v1', orientation='closest canonical RAS',
    source_shape_xyz=[256, 256, 256], target_shape_zyx=[128, 128, 128],
    resize='full-FOV nonoverlapping 2x2x2 float32 mean; no crop',
    layout='canonical XYZ transposed (2,1,0) to ZYX',
    intensity='float32 per-volume min-max after resize; no HU window',
    geometry='synthetic unified_ct_v2 0.128m cube; original physical extent is rescaled',
    projections='ignore ILV projections.npy; regenerate with unified_ct_v2 ODL/ASTRA')


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def ilv_case_info():
    return {f'{dataset}_{case}': dict(dataset=dataset, case=case,
            source_relative=f'{dataset}/{case}/volume.nii.gz')
            for dataset, case in ILV_EXAMPLE_CASES}


def ilv_canonical_volume(image):
    """Preserve the entire example FOV, with an explicit anatomical orientation."""
    import nibabel as nib
    canonical = nib.as_closest_canonical(image)
    xyz = canonical.get_fdata(dtype=np.float32)
    if xyz.shape != (256, 256, 256) or not np.isfinite(xyz).all():
        raise ValueError('ILV examples must be finite 256x256x256 scalar volumes')
    reduced = xyz.reshape(128, 2, 128, 2, 128, 2).mean(axis=(1, 3, 5), dtype=np.float32)
    lo, hi = float(reduced.min()), float(reduced.max())
    if hi <= lo:
        raise ValueError('Constant ILV volume')
    zyx = np.ascontiguousarray(((reduced - lo) / (hi - lo)).transpose(2, 1, 0))
    metadata = dict(source_shape_xyz=list(image.shape), source_affine=image.affine.tolist(),
        source_axcodes=list(nib.aff2axcodes(image.affine)),
        source_spacing=list(map(float, image.header.get_zooms())),
        canonical_affine=canonical.affine.tolist(), resized_range=[lo, hi])
    return zyx, metadata


def validate_ilv_example(output_dir):
    """Verify the complete six-case import without requiring NIfTI or GPU libraries."""
    output_dir = Path(output_dir).expanduser().resolve()
    record = json.loads((output_dir/'ilv_example_manifest.json').read_text(encoding='utf-8'))
    info = ilv_case_info()
    if record.get('recipe') != ILV_RECIPE or set(record.get('cases', {})) != set(info):
        raise ValueError('ILV import recipe or six-case roster changed')
    for key, case in record['cases'].items():
        if any(case.get(k) != v for k, v in info[key].items()):
            raise ValueError('ILV dataset/case identity changed: '+key)
        data, sidecar = output_dir/(key+'.npz'), output_dir/(key+'.json')
        meta = json.loads(sidecar.read_text(encoding='utf-8'))
        if (file_sha256(data) != case['npz_sha256'] or file_sha256(sidecar) != case['sidecar_sha256']
                or meta.get('recipe') != ILV_RECIPE or meta.get('npz_sha256') != case['npz_sha256']
                or meta.get('source_sha256') != case['source_sha256']
                or any(meta.get(k) != v for k, v in info[key].items())):
            raise ValueError('ILV imported data/provenance changed: '+key)
        with np.load(data, allow_pickle=False) as archive:
            volume = archive['data']
            if (volume.shape != (128, 128, 128) or volume.dtype != np.float32
                    or not np.isfinite(volume).all() or volume.min() != 0 or volume.max() != 1):
                raise ValueError('Invalid ILV canonical NPZ: '+key)
    return record


def prepare_ilv_example(input_dir, output_dir):
    """Convert once, resume partial imports, and never replace existing evidence."""
    import nibabel as nib
    input_dir, output_dir = Path(input_dir).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    info = ilv_case_info()
    sources = {key: input_dir/case['source_relative'] for key, case in info.items()}
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing ILV examples: '+', '.join(missing))
    hashes = {key: file_sha256(path) for key, path in sources.items()}
    if (output_dir/'ilv_example_manifest.json').exists():
        record = validate_ilv_example(output_dir)
        if any(hashes[k] != v['source_sha256'] for k, v in record['cases'].items()):
            raise ValueError('ILV source changed; choose a new output directory')
        print('Verified existing six-case ILV import: '+str(output_dir), flush=True)
        return record
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = {}
    for key, case in info.items():
        output, sidecar = output_dir/(key+'.npz'), output_dir/(key+'.json')
        if output.exists() or sidecar.exists():
            if not output.is_file() or not sidecar.is_file():
                raise ValueError('Incomplete ILV artifact; inspect before resuming: '+key)
            meta = json.loads(sidecar.read_text(encoding='utf-8'))
            if (meta.get('recipe') != ILV_RECIPE or meta.get('source_sha256') != hashes[key]
                    or meta.get('npz_sha256') != file_sha256(output)
                    or any(meta.get(k) != v for k, v in case.items())):
                raise ValueError('Existing ILV artifact differs; choose a new output directory: '+key)
        else:
            volume, geometry = ilv_canonical_volume(nib.load(sources[key]))
            # The NPZ and its metadata are written through temporary files.
            temporary = output.with_suffix('.pending.npz')
            np.savez_compressed(temporary, data=volume)
            os.replace(temporary, output)
            meta = dict(case, recipe=ILV_RECIPE, source_sha256=hashes[key],
                npz_sha256=file_sha256(output), nibabel_version=nib.__version__, **geometry)
            temporary = sidecar.with_suffix('.pending.json')
            temporary.write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
            os.replace(temporary, sidecar)
        cases[key] = dict(case, source_sha256=hashes[key], npz_sha256=meta['npz_sha256'],
                          sidecar_sha256=file_sha256(sidecar))
        print('Prepared '+key+' -> '+str(output), flush=True)
    record = dict(recipe=ILV_RECIPE, cases=cases)
    pending = output_dir/'ilv_example_manifest.pending.json'
    pending.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    os.replace(pending, output_dir/'ilv_example_manifest.json')
    return validate_ilv_example(output_dir)


def convert_nifti_to_npz(nifti_path, output_path, target_size=None):
    """
    将NIfTI格式的CT数据转换为npz格式
    
    Args:
        nifti_path: 输入的.nii.gz文件路径
        output_path: 输出的.npz文件路径
        target_size: 目标尺寸 (可选), 例如 (160, 512, 512)
    """
    import nibabel as nib
    print(f"Loading NIfTI file: {nifti_path}")
    
    # 读取NIfTI文件
    nii_img = nib.load(nifti_path)
    volume = nii_img.get_fdata()
    
    print(f"Original shape: {volume.shape}")
    print(f"Original dtype: {volume.dtype}")
    print(f"Value range: [{volume.min():.2f}, {volume.max():.2f}]")
    
    # 确保数据格式为 [slices, height, width]
    # NIfTI通常是 [width, height, slices] 或 [height, width, slices]
    # 需要根据实际情况调整轴的顺序
    if volume.ndim == 3:
        # 假设最后一个维度是切片维度，将其移到第一个维度
        # 如果数据方向不对，可以调整transpose的参数
        volume = np.transpose(volume, (2, 0, 1))  # [slices, height, width]
        print(f"Transposed shape: {volume.shape}")
    
    # 转换为float32
    volume = volume.astype(np.float32)
    
    # 可选：归一化到合理范围
    # CT值通常在-1024到3071 HU之间
    # 可以根据需要进行窗位窗宽调整或归一化
    print(f"Mean: {volume.mean():.2f}, Std: {volume.std():.2f}")
    
    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # 保存为npz格式
    np.savez(output_path, data=volume)
    print(f"Saved to: {output_path}")
    print(f"Final shape: {volume.shape}")
    
    # 验证保存的文件
    verify_data = np.load(output_path)
    print(f"\nVerification:")
    print(f"Keys in npz file: {list(verify_data.keys())}")
    print(f"Data shape: {verify_data['data'].shape}")
    print(f"Data dtype: {verify_data['data'].dtype}")
    
    return volume.shape


def batch_convert(input_dir, output_dir, pattern="*.nii.gz"):
    """
    批量转换目录下的所有NIfTI文件
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        pattern: 文件匹配模式
    """
    input_path = Path(input_dir)
    nifti_files = list(input_path.rglob(pattern))
    
    print(f"Found {len(nifti_files)} NIfTI files")
    
    for nifti_file in nifti_files:
        # 生成输出文件名
        relative_path = nifti_file.relative_to(input_path)
        output_name = str(relative_path).replace('.nii.gz', '.npz').replace('.nii', '.npz')
        output_path = os.path.join(output_dir, output_name)
        
        print(f"\n{'='*60}")
        print(f"Processing: {nifti_file.name}")
        
        try:
            convert_nifti_to_npz(str(nifti_file), output_path)
        except Exception as e:
            print(f"Error processing {nifti_file}: {e}")
            continue


def batch_convert_brain_ct(input_dir, output_dir):
    """
    批量转换brain文件夹中所有子文件夹里的ct.nii.gz文件
    
    Args:
        input_dir: brain文件夹路径，例如 e:\3DGR-CT\data\raw\brain
        output_dir: 输出目录，例如 e:\3DGR-CT\data\brain_npz
    """
    input_path = Path(input_dir)
    
    # 查找所有ct.nii.gz文件
    ct_files = list(input_path.glob("*/ct.nii.gz"))
    
    print("="*60)
    print(f"Brain CT Batch Conversion")
    print("="*60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Found {len(ct_files)} ct.nii.gz files")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    success_count = 0
    failed_files = []
    
    for idx, ct_file in enumerate(ct_files, 1):
        # 获取子文件夹名称（如2BA001）
        folder_name = ct_file.parent.name
        
        # 生成输出文件名
        output_filename = f"{folder_name}_ct.npz"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"\n[{idx}/{len(ct_files)}] Processing: {folder_name}/ct.nii.gz")
        print(f"Output: {output_filename}")
        
        try:
            convert_nifti_to_npz(str(ct_file), output_path)
            success_count += 1
            print(f"✓ Success")
        except Exception as e:
            print(f"✗ Error: {e}")
            failed_files.append((folder_name, str(e)))
            continue
    
    # 打印总结
    print("\n" + "="*60)
    print("Conversion Summary")
    print("="*60)
    print(f"Total files: {len(ct_files)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {len(failed_files)}")
    
    if failed_files:
        print("\nFailed files:")
        for folder, error in failed_files:
            print(f"  - {folder}: {error}")
    
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert NIfTI CT data to NPZ format')
    parser.add_argument('--input', type=str, required=True, 
                        help='Input NIfTI file or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output NPZ file or directory')
    parser.add_argument('--batch', action='store_true',
                        help='Batch convert all files in input directory')
    parser.add_argument('--brain', action='store_true',
                        help='Batch convert all ct.nii.gz files in brain subdirectories')
    parser.add_argument('--ilv-example', action='store_true',
                        help='Import all six ILV example cases as canonical RAS/ZYX 128-cube data')
    
    args = parser.parse_args()
    
    if args.ilv_example and (args.brain or args.batch):
        parser.error('--ilv-example cannot be combined with --brain or --batch')
    if args.ilv_example:
        prepare_ilv_example(args.input, args.output)
    elif args.brain:
        batch_convert_brain_ct(args.input, args.output)
    elif args.batch:
        batch_convert(args.input, args.output)
    else:
        convert_nifti_to_npz(args.input, args.output)
    
    print("\nConversion completed!")
