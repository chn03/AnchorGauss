import torch
import numpy as np
from gs_utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from gs_utils.general_utils import strip_symmetric, build_scaling_rotation, build_rotation
import time
import torch.nn.functional as F

import sys

from gs_utils.Compute_intensity import compute_intensity
from models.gaussian_budget import limit_candidates_to_budget


class GaussianModel:
    # The copied training/ablation entry points require statistics AND hooks.
    # This is an interface version, not a checkpoint/model-weight version.
    GUIDANCE_API_VERSION = 1

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)

            return actual_covariance

        self._scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.intensity_activation = torch.sigmoid
        self.inverse_intensity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize
    

    def __init__(self, max_gaussians=None):
        # Opt-in current 3DGR budget; None preserves historical experiment code.
        self.max_gaussians = None if max_gaussians is None else int(max_gaussians)
        if self.max_gaussians is not None and self.max_gaussians <= 0:
            raise ValueError('max_gaussians must be positive')
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._intensity = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self._grid_sample_compat_warned = False
        self.last_density_stats = None  # populated by a completed density event
        self.setup_functions()

    def capture(self):
        return (
            self._xyz,
            self._scaling,
            self._rotation,
            self._intensity,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        if self.max_gaussians is not None and len(model_args[0]) > self.max_gaussians:
            raise ValueError('Checkpoint Gaussian count exceeds the hard limit')
        (
        self._xyz, 
        self._scaling,
        self._rotation,
        self._intensity,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self._scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_intensity(self):
        return self.intensity_activation(self._intensity)
    
    @property
    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self.get_rotation)

    @property
    def get_inv_covariance(self, scaling_modifier=1):
        scaling = self.get_scaling
        rotation = self.get_rotation
        scaling_inv_squared = 1.0 / (scaling * scaling_modifier) ** 2
        S_inv_squared = torch.diag_embed(scaling_inv_squared)
        R = build_rotation(rotation)
        R_transpose = R.transpose(1, 2)
        covariance_inv = torch.matmul(R, torch.matmul(S_inv_squared, R_transpose))
        return covariance_inv

    def create_from_fbp(self, fbp_image, air_threshold=0.05, ini_intensity=0.04, ini_sigma=0.01, spatial_lr_scale=1, num_samples=150000, 
                                start = 0.15,
                                ):
        if self.max_gaussians is not None and int(num_samples) > self.max_gaussians:
            raise ValueError('Initial Gaussian count exceeds the hard limit')
        self.spatial_lr_scale = spatial_lr_scale
        bs, D, H, W, _ = fbp_image.shape 
        start = int(start * D * H * W)

        fbp_image[fbp_image < air_threshold] = 0
        fbp_image = fbp_image.permute(0, 4, 1, 2, 3) # [bs, 1, z, x, y]
        # [bs, 1, z, x, y]
        grad_x = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 1:-1, 1:-1, 2:])
        grad_y = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 1:-1, 2:, 1:-1])
        grad_z = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 2:, 1:-1, 1:-1])
  
        grad_x_padded = F.pad(grad_x, (1, 1, 1, 1, 1, 1), "constant", 0)
        grad_y_padded = F.pad(grad_y, (1, 1, 1, 1, 1, 1), "constant", 0)
        grad_z_padded = F.pad(grad_z, (1, 1, 1, 1, 1, 1), "constant", 0)

        grad_norm = torch.sqrt(grad_x_padded ** 2 + grad_y_padded ** 2 + grad_z_padded ** 2)
        grad_norm = grad_norm.reshape(-1)

        _, indices = torch.topk(grad_norm, start + num_samples)
        indices = indices[start:]
        coords = torch.stack(torch.meshgrid(torch.arange(D), torch.arange(H), torch.arange(W)), dim=-1).reshape(-1, 3).cuda()

        sampled_coords = coords[indices]

        grid = torch.zeros((D, H, W), dtype=torch.int32, device="cuda")
        # Increase the count in the grid at the location of each sampled point
        indices_3d = sampled_coords.long()
        grid[indices_3d[:, 0], indices_3d[:, 1], indices_3d[:, 2]] += 1
        # Apply a 3D convolution to count neighbours
        kernel_size = 5  # Define the size of the neighbourhood
        padding = kernel_size // 2
        conv_kernel = torch.ones((1, 1, kernel_size, kernel_size, kernel_size), device="cuda", dtype=torch.float32)
        # Ensure inputs are contiguous and floats
        grid_input = grid.unsqueeze(0).unsqueeze(0).float().contiguous()
        conv_kernel = conv_kernel.contiguous()
        try:
            neighbours_count = F.conv3d(grid_input, conv_kernel, padding=padding).squeeze()
        except RuntimeError as e:
            # Fall back to CPU convolution if CUDA/cuDNN can't find a suitable engine
            print(f"Warning: conv3d on CUDA failed ({e}), falling back to CPU conv3d (slower).")
            grid_cpu = grid_input.cpu()
            kernel_cpu = conv_kernel.cpu()
            neighbours_count = F.conv3d(grid_cpu, kernel_cpu, padding=padding).squeeze().to(grid.device)
        # Retrieve the number of neighbours for each sampled point
        num_neighbours = neighbours_count[indices_3d[:, 0], indices_3d[:, 1], indices_3d[:, 2]]
        # Adjust scaling based on the number of neighbours
        scaling = ini_sigma / num_neighbours.float()
    
        fbp_image[fbp_image<air_threshold] = 0
        intensities = ini_intensity * fbp_image.reshape(-1)[indices] + 0.001
     
        sampled_coords = sampled_coords.float()

        sampled_coords = sampled_coords / torch.tensor([D, H, W], dtype=torch.float, device="cuda")

        intensities = inverse_sigmoid(intensities).unsqueeze(1)
        scaling = torch.log(scaling).unsqueeze(1).repeat(1, 3)
        rotation = torch.zeros((num_samples, 4), device="cuda")
        rotation[:, 0] = 1

        self._xyz = nn.Parameter(sampled_coords.requires_grad_(True))
        self._intensity = nn.Parameter(intensities.requires_grad_(True))
        self._scaling = nn.Parameter(scaling.requires_grad_(True))
        self._rotation = nn.Parameter(rotation.requires_grad_(True))
    
    
    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._intensity], 'lr': training_args.intensity_lr, "name": "intensity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)


    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        l.append('intensity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l


    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._intensity = optimizable_tensors["intensity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        guidance = getattr(self, "guidance_manager", None)
        if guidance is not None:
            guidance.on_prune(valid_points_mask)



    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_intensities, new_scaling, new_rotation):
        if self.max_gaussians is not None and len(self.get_xyz) + len(new_xyz) > self.max_gaussians:
            raise RuntimeError('Gaussian hard limit exceeded during densification')
        d = {"xyz": new_xyz,
        "intensity": new_intensities,
        "scaling": new_scaling,
        "rotation": new_rotation
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._intensity = optimizable_tensors["intensity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        guidance = getattr(self, "guidance_manager", None)
        if guidance is not None:
            guidance.on_append(new_xyz)


    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        if N < 2:
            raise ValueError('Split factor N must be at least 2')
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device=self._xyz.device)
        padded_grad[:grads.shape[0]] = grads.reshape(-1)
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        guidance = getattr(self, "guidance_manager", None)
        if guidance is not None:
            selected_pts_mask = guidance.filter_densify_candidates(selected_pts_mask, cost=N-1)
        elif self.max_gaussians is not None:
            selected_pts_mask = limit_candidates_to_budget(
                selected_pts_mask, padded_grad, self.max_gaussians - n_init_points,
                growth_per_candidate=N-1)
        if self.max_gaussians is not None and not selected_pts_mask.any():
            return

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device=self._xyz.device)
        samples = torch.normal(mean=means, std=stds)
        new_xyz = samples + self.get_xyz[selected_pts_mask].repeat(N, 1)

        new_intensities = self._intensity[selected_pts_mask].repeat(N,1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)

        if self.max_gaussians is not None or (guidance is not None and guidance.strict_budget):
            # Keep even temporary model row counts within the hard cap.
            self.prune_points(selected_pts_mask)
            self.densification_postfix(new_xyz, new_intensities, new_scaling, new_rotation)
        else:
            self.densification_postfix(new_xyz, new_intensities, new_scaling, new_rotation)
            prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self._xyz.device, dtype=bool)))
            self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)

        guidance = getattr(self, "guidance_manager", None)
        if guidance is not None:
            selected_pts_mask = guidance.filter_densify_candidates(selected_pts_mask)
        elif self.max_gaussians is not None:
            selected_pts_mask = limit_candidates_to_budget(
                selected_pts_mask, torch.norm(grads, dim=-1), self.max_gaussians - len(self.get_xyz))
        if self.max_gaussians is not None and not selected_pts_mask.any():
            return

        new_xyz = self._xyz[selected_pts_mask]
        
        original_intensity = self.intensity_activation(self._intensity[selected_pts_mask]) / 2
        original_intensity = self.inverse_intensity_activation(original_intensity)
        new_intensity = original_intensity 
        self._intensity[selected_pts_mask] = original_intensity 

        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_intensity, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_intensity, sigma_extent):
        grads = torch.norm(self._xyz.grad, dim=-1, keepdim=True)

        guidance = getattr(self, "guidance_manager", None)
        if guidance is not None:
            guidance.begin_densification(grads, max_grad)

        operations = getattr(self, 'density_operations', {})
        count_before = len(self.get_xyz)
        if operations.get('clone', True):
            self.densify_and_clone(grads, max_grad, sigma_extent)
        count_after_clone = len(self.get_xyz)
        if operations.get('split', True):
            self.densify_and_split(grads, max_grad, sigma_extent)
        count_after_split = len(self.get_xyz)
    
        prune_mask = (
                    (self.get_intensity < min_intensity).reshape(-1)
                    | (torch.min(self.get_scaling, dim=1).values < 0.003)
                )
        
        print("Pruning {} points".format(prune_mask.sum()))
        if operations.get('prune', True):
            self.prune_points(prune_mask)
        self.last_density_stats = dict(
            count_before=count_before, clone_added=count_after_clone-count_before,
            split_parents=count_after_split-count_after_clone,
            pruned=count_after_split-len(self.get_xyz), count_after=len(self.get_xyz),
            operations={name: operations.get(name, True) for name in ('clone', 'split', 'prune')})

        if guidance is not None:
            guidance.end_densification()

        torch.cuda.empty_cache()

    
    def _normalize_scaling_scale(self, scaling_scale):
        if scaling_scale is None:
            return None
        if torch.is_tensor(scaling_scale):
            s = scaling_scale.to(device=self._scaling.device, dtype=self._scaling.dtype)
        else:
            s = torch.tensor(scaling_scale, device=self._scaling.device, dtype=self._scaling.dtype)

        if s.ndim > 0:
            # Current Gaussian field is shared across the batch; use a stable scalar gate.
            s = s.mean()

        return torch.clamp(s, min=1.0e-4, max=10.0)

    def _resolve_grid_sample_scaling_scale(self, scaling_scale, extra_args, extra_kwargs):
        # Accept legacy/variant call styles and keep a single compatible scalar gate.
        if len(extra_args) > 1:
            raise TypeError("grid_sample accepts at most one extra positional argument for scaling_scale")

        if len(extra_args) == 1:
            if scaling_scale is None:
                scaling_scale = extra_args[0]
            elif not self._grid_sample_compat_warned:
                print("[Compat] grid_sample received both named and positional scaling values; using named scaling_scale.")
                self._grid_sample_compat_warned = True

        if "scaling_modifier" in extra_kwargs:
            legacy_scale = extra_kwargs.pop("scaling_modifier")
            if scaling_scale is None:
                scaling_scale = legacy_scale
            elif not self._grid_sample_compat_warned:
                print("[Compat] grid_sample received both scaling_scale and scaling_modifier; using scaling_scale.")
                self._grid_sample_compat_warned = True

        if extra_kwargs and not self._grid_sample_compat_warned:
            ignored = ", ".join(sorted(extra_kwargs.keys()))
            print(f"[Compat] grid_sample ignored unsupported kwargs: {ignored}")
            self._grid_sample_compat_warned = True

        return scaling_scale

    def grid_sample(self, grid, scaling_scale=None, *args, **kwargs):
        # grid: [batchsize, z, x, y, 3]
        scaling_scale = self._resolve_grid_sample_scaling_scale(scaling_scale, args, kwargs)
        grid_shape = grid.shape
        #intensity_grid = torch.empty(grid_shape, device="cuda")
        # expand dimensions for broadcasting
        grid_expanded = grid.unsqueeze(-2)  # [batchsize, z, x, y, 1, 3]
        effective_scaling = self.get_scaling
        effective_inv_cov = self.get_inv_covariance

        scaling_gate = self._normalize_scaling_scale(scaling_scale)
        if scaling_gate is not None:
            effective_scaling = effective_scaling * scaling_gate
            effective_inv_cov = effective_inv_cov / (scaling_gate * scaling_gate)

        intensity_grid = self.compute_intensity(
            self._xyz,
            grid_expanded,
            self.get_intensity,
            effective_inv_cov,
            effective_scaling,
        )
  
        return intensity_grid

    def compute_intensity(self, gaussian_centers, grid_point, intensity, inv_covariance, scaling):
        # grid_point: [1, z, x, y, 1, 3]
        z, x, y = grid_point.shape[1:4]
        # Initialize intensity_grid outside the loop
        intensity_grid = torch.zeros(1, z, x, y, 1, device='cuda', requires_grad=True)

        intensity_grid = compute_intensity(
            gaussian_centers.contiguous(),
            grid_point.contiguous(),
            intensity.contiguous(),
            inv_covariance.contiguous(),
            scaling.contiguous(),
            intensity_grid.contiguous(),
        )
        
        return intensity_grid
