"""Calibrate archived frozen TV features to the actual v2 training objective."""
import copy
import math

from ct_protocol import protocol_record, voxel_projection_scale


def calibrate_voxel_bundle(source, source_sha256, image_size):
    """MSE(s*p, s*y) has s**2 times the raw ray-MSE gradient.

    Preserve float features/weights; change the reference data-gradient units and
    every TV coefficient together. Existing historical bundles remain untouched.
    """
    if source['metadata'].get('projection_loss_normalization') is not None:
        raise ValueError('Expected a raw ray-MSE bundle; refuse double calibration')
    scale = float(voxel_projection_scale(image_size))
    factor = scale**2
    norm = float(source['metadata']['data_gradient_norm'])
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('Need a positive finite reference data-gradient norm')
    result = dict(source, metadata=copy.deepcopy(source['metadata']),
                  coefficients={key: value*factor for key, value in source['coefficients'].items()})
    result['metadata'].update(raw_bundle_sha256=source_sha256,
        raw_data_gradient_norm=norm, data_gradient_norm=norm*factor,
        raw_observed_projection_mse=source['metadata']['observed_projection_mse'],
        observed_projection_mse=source['metadata']['observed_projection_mse']*factor,
        projection_loss_normalization='voxel', projection_scale=scale,
        projection_gradient_scale=factor, acquisition_protocol=protocol_record(),
        gradient_match_scope='common_fixed_reference_full_resolution_voxel_scaled_MSE_before_ramp')
    return result
