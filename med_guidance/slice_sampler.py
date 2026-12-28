import json
from pathlib import Path

import numpy as np
from PIL import Image


def extract_slice(volume, axis, index):
    return {"axial": lambda: volume[index, :, :],
            "coronal": lambda: volume[:, index, :],
            "sagittal": lambda: volume[:, :, index]}[axis]()


def _scaled(array, low, high, epsilon):
    return np.clip((array - low) / max(float(high - low), epsilon), 0, 1)


def _volume_channels(array, config):
    """Return display channels derived only from the frozen reconstruction.

    The relative mode deliberately avoids HU terminology: the strict abdomen
    volume has no verified inverse transform from normalized values to HU.
    """
    wide_low, wide_high = np.percentile(array, config.normalization_percentiles).tolist()
    wide = _scaled(array, wide_low, wide_high, config.epsilon)
    info = dict(method="volume_percentile", percentiles=list(config.normalization_percentiles),
                lower=float(wide_low), upper=float(wide_high),
                denominator=max(float(wide_high - wide_low), config.epsilon))
    if config.semantic_input_mode == 'legacy_grayscale':
        return np.repeat(wide[..., None], 3, axis=-1), info

    foreground = array[wide > config.relative_foreground_threshold]
    if foreground.size < 2:
        foreground = array.reshape(-1)
    soft_low, soft_high = np.percentile(foreground, config.relative_soft_percentiles).tolist()
    dense_low, dense_high = np.percentile(foreground, config.relative_dense_percentiles).tolist()
    channels = np.stack((wide,
        _scaled(array, soft_low, soft_high, config.epsilon),
        _scaled(array, dense_low, dense_high, config.epsilon)), axis=-1)
    info = dict(method="reconstruction_relative_multicontrast", hu_calibrated=False,
        channel_order=['wide', 'mid_attenuation', 'high_attenuation'],
        foreground_threshold=float(config.relative_foreground_threshold),
        wide=dict(percentiles=list(config.normalization_percentiles), lower=float(wide_low), upper=float(wide_high)),
        mid_attenuation=dict(percentiles=list(config.relative_soft_percentiles),
                             lower=float(soft_low), upper=float(soft_high)),
        high_attenuation=dict(percentiles=list(config.relative_dense_percentiles),
                              lower=float(dense_low), upper=float(dense_high)))
    return channels, info


def _render_plane(channels, axis, index, config):
    plane = extract_slice(channels, axis, index)
    height, width = plane.shape[:2]
    image = Image.fromarray(np.round(plane * 255).astype(np.uint8), mode='RGB')
    if config.semantic_input_mode == 'relative_multicontrast':
        # MedGemma's processor performs the final 896x896 resize. Keeping the
        # native slice avoids an unnecessary 128->448->896 interpolation.
        transform = dict(crop_box=[0, 0, height, width], resized_shape=[height, width],
                         padding=[0, 0, 0, 0])
        return image, [height, width], transform

    target_h, target_w = config.model_input_size
    scale = min(target_h / height, target_w / width)
    resized_h, resized_w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (target_h - resized_h) // 2, (target_w - resized_w) // 2
    image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h))
    canvas.paste(image, (left, top))
    transform = dict(crop_box=[0, 0, height, width], resized_shape=[resized_h, resized_w],
                     padding=[top, left, target_h-resized_h-top, target_w-resized_w-left])
    return canvas, [target_h, target_w], transform


def sample_slices(volume, case_name, view_num, config, directory=None):
    array = volume.detach().cpu().numpy() if hasattr(volume, 'detach') else np.asarray(volume)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("Expected a finite z,y,x reconstruction volume")
    channels, normalization = _volume_channels(array, config)
    full_range = full_range_info = None
    if config.tissue_query_mode == 'single_patch' and config.single_patch_display == 'full_range':
        lo,hi = float(array.min()),float(array.max())
        full_range = _scaled(array,lo,hi,config.epsilon)
        full_range_info = dict(method='frozen_reconstruction_min_max',lower=lo,upper=hi,
                               hu_calibrated=False,upper_percentile_clipping=False)
    records = []
    destination = Path(directory) if directory is not None else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
    axes = (('axial', 0),) if config.semantic_axis_mode == 'axial_context' else (
        ('axial', 0), ('coronal', 1), ('sagittal', 2))
    image_cache = {}

    def image_for(axis, index):
        key = axis, int(index)
        if key not in image_cache:
            image, input_shape, transform = _render_plane(channels, axis, index, config)
            image_cache[key] = image, input_shape, transform
            if destination:
                image.save(destination / f'{axis}_{index:04d}.png')
        return image_cache[key]

    for axis, dim in axes:
        indices = list(range(config.slice_stride, array.shape[dim], config.slice_stride))
        if not indices:
            indices = [array.shape[dim] // 2]
        for index in indices:
            image, input_shape, transform = image_for(axis, index)
            height, width = extract_slice(array, axis, index).shape
            if config.semantic_axis_mode == 'axial_context':
                radius = config.semantic_context_radius
                context_indices = list(range(max(0, index-radius), min(array.shape[dim], index+radius+1)))
            else:
                context_indices = [index]
            context_images = [image_for(axis, other)[0] for other in context_indices]
            stem = f"{axis}_{index:04d}"
            meta = dict(case_name=str(case_name), view_num=int(view_num), axis=axis, slice_index=index,
                volume_shape=list(array.shape), original_slice_shape=[height, width],
                model_input_shape=input_shape, normalization=normalization, transform=transform,
                semantic_input_mode=config.semantic_input_mode,
                context_indices=context_indices, center_context_position=context_indices.index(index),
                coordinate_convention="pixel_edges", image_file=f"{stem}.png",
                context_image_files=[f'{axis}_{other:04d}.png' for other in context_indices])
            if config.semantic_task == 'tissue_grid':
                meta.update(semantic_task='tissue_grid', tissue_grid_size=config.tissue_grid_size,
                            tissue_grid_convention='row_major_top_left_zero_based; native_slice_pixel_edges')
                if destination:
                    from .tissue_prior import grid_image
                    meta['grid_key_image_file'] = f'{stem}_grid.png'
                    grid_image(image, config.tissue_grid_size).save(destination / meta['grid_key_image_file'])
            if destination:
                (destination / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            record = dict(image=image,context_images=context_images,metadata=meta)
            if full_range is not None:
                plane = extract_slice(full_range,axis,index)
                display_image = Image.fromarray(np.round(plane*255).astype(np.uint8)).convert('RGB')
                record['single_patch_display_image'] = display_image
                meta['single_patch_display_normalization'] = full_range_info
                meta['single_patch_display_file'] = f'{stem}_full_range.png'
                if destination:
                    display_image.save(destination / meta['single_patch_display_file'])
                    (destination / f"{stem}.json").write_text(json.dumps(meta,indent=2),encoding='utf-8')
            records.append(record)
    return records
