import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ..coordinate_mapper import bbox_to_slice
from ..slice_sampler import extract_slice


def draw_snapshot(directory, slices_per_axis=2, seed=2026, slice_radius=1.5, display_width=256):
    directory = Path(directory)
    volume = np.load(directory / 'intermediate_volume.npy', allow_pickle=False)
    semantic = np.load(directory / 'semantic_volume.npy', allow_pickle=False)
    records = json.loads((directory / 'medgemma_raw.json').read_text(encoding='utf-8'))
    position_path = directory / 'gaussian_positions_sample.npy'
    positions = np.load(position_path, allow_pickle=False) * (np.array(volume.shape)-1) if position_path.exists() else np.empty((0,3))
    rng = np.random.default_rng(seed)
    output = directory / 'debug'
    output.mkdir(exist_ok=True)
    files = []
    for axis_index, axis in enumerate(('axial', 'coronal', 'sagittal')):
        candidates = [record for record in records if record['metadata']['axis'] == axis]
        indices = rng.choice(len(candidates), min(slices_per_axis, len(candidates)), replace=False)
        for index in indices:
            record = candidates[index]
            meta = record['metadata']
            plane = extract_slice(volume, axis, meta['slice_index'])
            norm = meta['normalization']
            gray = np.clip((plane-norm['lower']) / norm['denominator'], 0, 1)
            base = np.repeat((gray[..., None]*255).astype(np.uint8), 3, -1)
            box_panel = Image.fromarray(base)
            painter = ImageDraw.Draw(box_panel)
            for roi in record['rois']:
                try:
                    y0,x0,y1,x1 = bbox_to_slice(roi['bbox_2d'], meta)
                except ValueError:
                    continue
                painter.rectangle((x0,y0,x1,y1), outline=(255,220,0), width=1)
            heat = extract_slice(semantic, axis, meta['slice_index'])[..., None]
            overlay = np.clip(base*(1-0.65*heat) + np.array([255,40,10])*0.65*heat, 0, 255).astype(np.uint8)
            points_panel = Image.fromarray(overlay.copy())
            painter = ImageDraw.Draw(points_panel)
            visible = positions[np.abs(positions[:, axis_index]-meta['slice_index']) <= slice_radius]
            row_col_axes = [(1,2),(0,2),(0,1)][axis_index]
            for point in visible:
                row,col = point[list(row_col_axes)]
                painter.ellipse((col-1,row-1,col+1,row+1), fill=(0,255,230))
            native_width,native_height = box_panel.size
            width,height = display_width, round(native_height * display_width / native_width)
            panel = Image.new('RGB', (width*3, height+20), 'white')
            draw = ImageDraw.Draw(panel)
            for column,(image,label) in enumerate(((box_panel,'ROI'),(Image.fromarray(overlay),'Semantic'),(points_panel,'Gaussians'))):
                panel.paste(image.resize((width,height), Image.Resampling.NEAREST), (column*width,20))
                draw.text((column*width+2,2), label, fill='black')
            path = output / f"{axis}_{meta['slice_index']:04d}.png"
            panel.save(path)
            files.append(str(path))
    return files


def draw_recycle(event, output_path, panel_size=256):
    before = np.asarray(event.get('before_zyx', []), dtype=float).reshape(-1,3)
    after = np.asarray(event.get('after_zyx', []), dtype=float).reshape(-1,3)
    image = Image.new('RGB', (panel_size*2, panel_size*3), 'white')
    draw = ImageDraw.Draw(image)
    for row,(axes,label) in enumerate((((1,2),'axial y,x'),((0,2),'coronal z,x'),((0,1),'sagittal z,y'))):
        for column,(points,title,color) in enumerate(((before,'before',(210,70,40)),(after,'after',(0,100,190)))):
            ox,oy = column*panel_size,row*panel_size
            draw.text((ox+5,oy+5), f'{title}: {label}', fill='black')
            for point in points:
                y,x = np.clip(point[list(axes)],0,1) * (panel_size-30)
                draw.ellipse((ox+x+10,oy+y+25,ox+x+12,oy+y+27), fill=color)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot-dir', type=Path)
    parser.add_argument('--guidance-log', type=Path)
    parser.add_argument('--output', type=Path, default=Path('debug_recycle'))
    args = parser.parse_args()
    if args.snapshot_dir:
        print('\n'.join(draw_snapshot(args.snapshot_dir)))
    if args.guidance_log:
        for line in args.guidance_log.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            if event.get('event') == 'recycle' and event.get('actual_recycled_count', 0):
                draw_recycle(event, args.output / f"recycle_{event['iteration']:06d}.png")


if __name__ == '__main__':
    main()
