import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _mentions(node, name):
    return any(isinstance(item, ast.Name) and item.id == name for item in ast.walk(node))


def test_all_training_image_writes_are_guarded_by_save_result_images():
    source = (ROOT / 'train_ct_recon.py').read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    image_writes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        direct_writer = isinstance(node.func, ast.Name) and node.func.id in {
            'save_image_3d', 'save_image_3d_comparison'
        }
        panel_writer = (isinstance(node.func, ast.Attribute) and node.func.attr == 'save'
                        and _mentions(node, 'image_directory'))
        if direct_writer or panel_writer:
            image_writes.append(node)

    assert len(image_writes) == 9
    for call in image_writes:
        ancestor = parents.get(call)
        while ancestor is not None and not (
                isinstance(ancestor, ast.If)
                and _mentions(ancestor.test, 'save_result_images')):
            ancestor = parents.get(ancestor)
        assert ancestor is not None, f'unguarded image write at line {call.lineno}'


def test_image_switch_defaults_to_historical_enabled_behavior():
    source = (ROOT / 'train_ct_recon.py').read_text(encoding='utf-8-sig')
    assert "config.get('save_result_images', True)" in source
