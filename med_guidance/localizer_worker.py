"""Optional subprocess entry point for a separate existing MedGemma environment."""
import argparse
import json
from pathlib import Path
from PIL import Image
from .guidance_config import GuidanceConfig
from .medgemma_localizer import MedGemmaLocalizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--response', required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    config = GuidanceConfig.from_dict(request['config'])
    records = []
    for item in request['slices']:
        images = []
        for path in item.get('context_paths', [item['path']]):
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        center = int(item['metadata'].get('center_context_position', 0))
        record = dict(image=images[center],context_images=images,metadata=item['metadata'])
        if item.get('single_patch_display_path'):
            with Image.open(item['single_patch_display_path']) as image:
                record['single_patch_display_image'] = image.convert('RGB')
        records.append(record)
    results = MedGemmaLocalizer(config).infer_slices(records)
    Path(args.response).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    if not any(item['status'] == 'ok' for item in results):
        raise SystemExit('No slice produced valid JSON; inspect response errors')


if __name__ == '__main__':
    main()
