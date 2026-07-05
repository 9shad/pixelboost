"""Patch basicsr + gfpgan to fix import issues with PyPI packages."""
import os, sys, glob

SITE = None
for p in sys.path:
    if p.endswith('site-packages') and os.path.isdir(p):
        SITE = p
        break
if not SITE:
    print("ERROR: site-packages not found")
    sys.exit(1)

def remove_auto_scan(filepath):
    """Remove auto-scan sections that try to import all modules in a directory."""
    with open(filepath) as f:
        lines = f.readlines()
    new_lines = []
    skip = False
    bracket = 0
    for line in lines:
        stripped = line.strip()
        if skip:
            if stripped.startswith('_') and ('=[' in stripped or 'importlib' in stripped):
                continue
            if 'automatically scan' in stripped.lower() or 'auto scan' in stripped.lower():
                continue
        if 'automatically scan' in stripped.lower():
            skip = True
            continue
        if skip and (stripped.startswith('_') or stripped.startswith('# auto')):
            continue
        skip = False
        new_lines.append(line)
    with open(filepath, 'w') as f:
        f.writelines(new_lines)

def remove_module_scan(filepath):
    """Remove the auto-scan import block from __init__.py files."""
    with open(filepath) as f:
        content = f.read()
    # Remove blocks that start with '# automatically scan' and end with a list comprehension
    import re
    # Pattern: comment + variable = [...] for ... in scandir(...) + _modules = [importlib...]
    content = re.sub(
        r"# automatically scan and import .*?\n"
        r".*?folder = osp\.dirname\(osp\.abspath\(__file__\)\)\n"
        r".*?_filenames = \[.*?for v in scandir\(.*?\) if v\.endswith\(.*?\)\]\n"
        r".*?_modules = \[importlib\.import_module\(.*?\) for .*? in .*?_filenames\]\n?",
        "", content, flags=re.DOTALL
    )
    # Simpler: remove lines containing 'automatically scan' through the matching ']' block
    lines = content.split('\n')
    result = []
    i = 0
    while i < len(lines):
        if 'automatically scan' in lines[i].lower():
            # Skip until we pass the _modules assignment
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('_') and '[' not in lines[i]:
                i += 1
            # Skip the _filenames line
            if i < len(lines):
                i += 1
            # Skip the _modules line  
            if i < len(lines):
                i += 1
            continue
        result.append(lines[i])
        i += 1
    with open(filepath, 'w') as f:
        f.write('\n'.join(result))

# List of __init__.py files to patch
init_files = [
    # basicsr subpackages
    os.path.join(SITE, 'basicsr', 'archs', '__init__.py'),
    os.path.join(SITE, 'basicsr', 'data', '__init__.py'),
    os.path.join(SITE, 'basicsr', 'models', '__init__.py'),
    os.path.join(SITE, 'basicsr', 'losses', '__init__.py'),
    # gfpgan subpackages
    os.path.join(SITE, 'gfpgan', 'archs', '__init__.py'),
    os.path.join(SITE, 'gfpgan', 'data', '__init__.py'),
    os.path.join(SITE, 'gfpgan', 'models', '__init__.py'),
    # realesrgan subpackages
    os.path.join(SITE, 'realesrgan', 'archs', '__init__.py'),
    os.path.join(SITE, 'realesrgan', 'data', '__init__.py'),
    os.path.join(SITE, 'realesrgan', 'models', '__init__.py'),
]

for f in init_files:
    if os.path.exists(f):
        remove_module_scan(f)
        print(f"  Patched: {f}")
    else:
        print(f"  Skipped (not found): {f}")

# Patch gfpgan/__init__.py to not auto-import archs/data/models (they're lazy-loaded)
gfpgan_init = os.path.join(SITE, 'gfpgan', '__init__.py')
if os.path.exists(gfpgan_init):
    with open(gfpgan_init) as f:
        content = f.read()
    content = content.replace('from .archs import *', '')
    content = content.replace('from .data import *', '')
    content = content.replace('from .models import *', '')
    with open(gfpgan_init, 'w') as f:
        f.write(content)
    print(f"  Patched: {gfpgan_init}")

# Patch realesrgan/__init__.py to not auto-import archs/data/models
realesrgan_init = os.path.join(SITE, 'realesrgan', '__init__.py')
if os.path.exists(realesrgan_init):
    with open(realesrgan_init) as f:
        content = f.read()
    content = content.replace('from .archs import *', '')
    content = content.replace('from .data import *', '')
    content = content.replace('from .models import *', '')
    with open(realesrgan_init, 'w') as f:
        f.write(content)
    print(f"  Patched: {realesrgan_init}")

# Patch basicsr/__init__.py to not auto-import
basicsr_init = os.path.join(SITE, 'basicsr', '__init__.py')
if os.path.exists(basicsr_init):
    with open(basicsr_init) as f:
        content = f.read()
    # Replace blanket imports with minimal ones
    content = """# Minimal init — submodules are imported directly when needed
from .utils import *
from .utils.registry import ARCH_REGISTRY
from .version import __gitsha__, __version__
"""
    with open(basicsr_init, 'w') as f:
        f.write(content)
    print(f"  Patched: {basicsr_init}")

# Copy missing files from patches
patch_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'patches', 'basicsr')
if os.path.exists(patch_dir):
    for root, dirs, files in os.walk(patch_dir):
        for fn in files:
            src = os.path.join(root, fn)
            rel = os.path.relpath(src, patch_dir)
            dst = os.path.join(SITE, 'basicsr', rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(src, 'rb') as f:
                data = f.read()
            with open(dst, 'wb') as f:
                f.write(data)
            print(f"  Copied: {rel}")

# Overwrite utils/__init__.py with minimal version (avoids needing DiffJPEG, USMSharp, yaml_load from GitHub)
basicsr_utils_init = os.path.join(SITE, 'basicsr', 'utils', '__init__.py')
with open(basicsr_utils_init, 'w') as f:
    f.write("""from .color_util import bgr2ycbcr, rgb2ycbcr, rgb2ycbcr_pt, ycbcr2bgr, ycbcr2rgb
from .file_client import FileClient
from .img_util import crop_border, imfrombytes, img2tensor, imwrite, tensor2img
from .logger import get_env_info, get_root_logger
from .misc import get_time_str, make_exp_dirs, scandir, set_random_seed
from .registry import ARCH_REGISTRY, DATASET_REGISTRY, LOSS_REGISTRY, METRIC_REGISTRY, MODEL_REGISTRY
""")
print(f"  Overwrote: {basicsr_utils_init} (minimal version)")

# Fix functional_tensor import in degradations.py
degrad = os.path.join(SITE, 'basicsr', 'data', 'degradations.py')
if os.path.exists(degrad):
    with open(degrad) as f:
        content = f.read()
    content = content.replace(
        'from torchvision.transforms.functional_tensor import rgb_to_grayscale',
        'from torchvision.transforms.functional import rgb_to_grayscale'
    )
    with open(degrad, 'w') as f:
        f.write(content)
    print(f"  Patched: degradations.py (functional_tensor fix)")

print("\nPatch complete!")
