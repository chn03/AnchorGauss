import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def display_arr_stats(arr):
    shape, vmin, vmax, vmean, vstd = arr.shape, np.min(arr), np.max(arr), np.mean(arr), np.std(arr)
    print('shape:{} | min:{:.3f} | max:{:.3f} | mean:{:.3f} | std:{:.3f}'.format(shape, vmin, vmax, vmean, vstd))


def display_tensor_stats(tensor):
    shape, vmin, vmax, vmean, vstd = tensor.shape, tensor.min(), tensor.max(), torch.mean(tensor), torch.std(tensor)
    print('shape:{} | min:{:.3f} | max:{:.3f} | mean:{:.3f} | std:{:.3f}'.format(shape, vmin, vmax, vmean, vstd))


def create_grid(h, w):
    grid_y, grid_x = torch.meshgrid(torch.linspace(0, 1, steps=h),
                                    torch.linspace(0, 1, steps=w),
                                    indexing='ij')
    grid = torch.stack([grid_y, grid_x], dim=-1)
    return grid


def create_grid_3d(c, h, w):
    grid_z, grid_y, grid_x = torch.meshgrid(torch.linspace(0, 1, steps=c),
                                            torch.linspace(0, 1, steps=h),
                                            torch.linspace(0, 1, steps=w),
                                            indexing='ij')
    grid = torch.stack([grid_z, grid_y, grid_x], dim=-1)
    return grid


class ImageDataset_3D(Dataset):

    def __init__(self, img_path, img_dim):
        '''
        img_dim: new image size [z, h, w]
        '''
        self.img_dim = (img_dim, img_dim, img_dim) if type(img_dim) == int else tuple(img_dim)
        image = np.load(img_path)['data']  # [C, H, W]

        # Crop slices in z dim
        center_idx = int(image.shape[0] / 2)
        num_slice = int(self.img_dim[0] / 2)
        
        # 确保不会超出边界
        start_idx = max(0, center_idx - num_slice)
        end_idx = min(image.shape[0], center_idx + num_slice)
        
        # 如果原始切片数少于目标，使用所有切片
        if image.shape[0] < self.img_dim[0]:
            print(f"Warning: Original slices ({image.shape[0]}) < target slices ({self.img_dim[0]})")
            print(f"Using all available slices and will pad/resize in Z dimension")
            image_cropped = image
        else:
            image_cropped = image[start_idx:end_idx, :, :]
        
        im_size = image_cropped.shape
        print(f"After crop: {image_cropped.shape}, center_idx: {center_idx}, num_slice: {num_slice}")
        
        # 如果Z维度不足，需要插值到目标大小
        if image_cropped.shape[0] != self.img_dim[0]:
            print(f"Resizing Z dimension from {image_cropped.shape[0]} to {self.img_dim[0]}")
            image_cropped = torch.tensor(image_cropped, dtype=torch.float32).permute(1, 2, 0)[None, None, ...]  # [B, C, H, W, D]
            image_cropped = F.interpolate(image_cropped, size=(self.img_dim[1], self.img_dim[2], self.img_dim[0]), 
                                         mode='trilinear', align_corners=False)
            image_cropped = image_cropped[0, 0].permute(2, 0, 1).numpy()  # [D, H, W]
            im_size = image_cropped.shape
        
        image = image_cropped

        # Complete 3D input image as a squared x-y image
        if not(im_size[1] == im_size[2]):
            # 填充到正方形：选择较大的维度作为目标
            max_dim = max(im_size[1], im_size[2])
            
            # 在高度方向填充（如果需要）
            if im_size[1] < max_dim:
                pad_h = (max_dim - im_size[1]) // 2
                pad_h_top = pad_h
                pad_h_bottom = max_dim - im_size[1] - pad_h
                h_padding_top = np.zeros([im_size[0], pad_h_top, im_size[2]])
                h_padding_bottom = np.zeros([im_size[0], pad_h_bottom, im_size[2]])
                image = np.concatenate([h_padding_top, image, h_padding_bottom], axis=1)
            
            # 在宽度方向填充（如果需要）
            if im_size[2] < max_dim:
                pad_w = (max_dim - im_size[2]) // 2
                pad_w_left = pad_w
                pad_w_right = max_dim - im_size[2] - pad_w
                w_padding_left = np.zeros([im_size[0], image.shape[1], pad_w_left])
                w_padding_right = np.zeros([im_size[0], image.shape[1], pad_w_right])
                image = np.concatenate([w_padding_left, image, w_padding_right], axis=2)
            
            print(f"Padded to square: {im_size[1]}×{im_size[2]} -> {image.shape[1]}×{image.shape[2]}")

        # Resize image in x-y plane
        image = torch.tensor(image, dtype=torch.float32)[None, ...]  # [B, C, H, W]
        image = F.interpolate(image, size=(self.img_dim[1], self.img_dim[2]), mode='bilinear', align_corners=False)

        # Scaling normalization - 归一化到[0, 1]范围，防止数值爆炸
        img_min = torch.min(image)
        img_max = torch.max(image)
        if img_max > img_min:
            image = (image - img_min) / (img_max - img_min)  # [B, C, H, W], [0, 1]
            print(f"Normalized: min={img_min:.2f}, max={img_max:.2f} -> [0, 1]")
        else:
            print(f"Warning: Constant image (min=max={img_min:.2f}), skipping normalization")
        
        self.img = image.permute(1, 2, 3, 0)  # [C, H, W, 1]
        display_tensor_stats(self.img)

    def __getitem__(self, idx):
        grid = create_grid_3d(*self.img_dim)
        return grid, self.img

    def __len__(self):
        return 1



class ImageDataset_2D(Dataset):

    def __init__(self, img_path, img_dim, img_slice):
        '''
        img_dim: new image size [h, w]
        '''
        # Normalize img_dim to a 2-tuple (height, width).
        if type(img_dim) == int:
            self.img_dim = (img_dim, img_dim)
        else:
            img_dim_t = tuple(img_dim)
            if len(img_dim_t) == 2:
                self.img_dim = img_dim_t
            elif len(img_dim_t) == 3:
                # If a 3D img_size is passed (Z, H, W), use the last two dims for 2D dataset
                self.img_dim = (img_dim_t[1], img_dim_t[2])
                print(f"Warning: received 3D img_dim for 2D dataset, using HxW = {self.img_dim}")
            else:
                raise ValueError(f"Unsupported img_dim length for 2D dataset: {len(img_dim_t)}")
        image = np.load(img_path)['data']

        # Normalize input dims: allow .npz to contain shapes like [Z,H,W], [1,Z,H,W], [Z,H,W,1], etc.
        # Squeeze singleton dimensions first.
        image = np.squeeze(image)

        # If still 3D, select a slice. If 2D, use directly.
        if image.ndim == 3:
            # If img_slice is None, use the central slice
            if img_slice is None:
                img_slice = int(image.shape[0] // 2)
            image = image[img_slice, :, :]  # Choose one slice as 2D CT image
        elif image.ndim == 2:
            # already a single 2D image, ignore img_slice
            pass
        else:
            # Try to reduce higher-dim arrays (e.g., [1,Z,H,W] or [Z,H,W,1]) to 2D by squeezing and
            # selecting the first element along extra leading axes.
            image = np.asarray(image)
            image = np.squeeze(image)
            # If still higher-dim, iteratively take the first slice along the leading axis until 2D.
            while image.ndim > 2:
                image = image[0]
            if image.ndim != 2:
                raise ValueError(f"Unsupported array dimensionality for 2D dataset after reduction: {image.ndim} dims (expected 2).")

        imsize = image.shape

        # Complete as a squared image
        if not(imsize[0] == imsize[1]):
            max_dim = max(imsize[0], imsize[1])
            
            # 在高度方向填充（如果需要）
            if imsize[0] < max_dim:
                pad_h = (max_dim - imsize[0]) // 2
                pad_h_top = pad_h
                pad_h_bottom = max_dim - imsize[0] - pad_h
                h_padding_top = np.zeros([pad_h_top, imsize[1]])
                h_padding_bottom = np.zeros([pad_h_bottom, imsize[1]])
                image = np.concatenate([h_padding_top, image, h_padding_bottom], axis=0)
            
            # 在宽度方向填充（如果需要）
            if imsize[1] < max_dim:
                pad_w = (max_dim - imsize[1]) // 2
                pad_w_left = pad_w
                pad_w_right = max_dim - imsize[1] - pad_w
                w_padding_left = np.zeros([image.shape[0], pad_w_left])
                w_padding_right = np.zeros([image.shape[0], pad_w_right])
                image = np.concatenate([w_padding_left, image, w_padding_right], axis=1)
            
            print(f"Padded 2D to square: {imsize[0]}×{imsize[1]} -> {image.shape[0]}×{image.shape[1]}")

        # Interpolate image to predefined size
        image = cv2.resize(image, self.img_dim[::-1], interpolation=cv2.INTER_LINEAR) 

        # Scaling normalization - 归一化到[0, 1]范围
        img_min = np.min(image)
        img_max = np.max(image)
        if img_max > img_min:
            image = (image - img_min) / (img_max - img_min)
            print(f"Normalized 2D: min={img_min:.2f}, max={img_max:.2f} -> [0, 1]")
        else:
            print(f"Warning: Constant 2D image (min=max={img_min:.2f})")
        
        self.img = torch.tensor(image, dtype=torch.float32)[:, :, None]
        display_tensor_stats(self.img)

        
    def __getitem__(self, idx):
        grid = create_grid(*self.img_dim)
        return grid, self.img

    def __len__(self):
        return 1


class ImageDataset(Dataset):

    def __init__(self, img_path, img_dim):
        self.img_dim = (img_dim, img_dim) if type(img_dim) == int else img_dim

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  
        h, w = image.shape
        left_w = int((w - h) / 2)

        image = image[:, left_w:left_w + h]
        image = cv2.resize(image, self.img_dim, interpolation=cv2.INTER_LINEAR)
        self.img = image

    def __getitem__(self, idx):
        image = self.img / 255
        grid = create_grid(*self.img_dim[::-1])

        return grid, torch.tensor(image, dtype=torch.float32)[:, :, None]

    def __len__(self):
        return 1


