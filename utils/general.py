# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""General utils."""

import contextlib
import glob
import inspect
import logging
import math
import os
import platform
import re
import shutil
import signal
import threading
import time
import urllib
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from subprocess import check_output
from typing import Optional
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import torchvision
import yaml
from ultralytics.utils.checks import check_requirements

from utils import TryExcept, emojis

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
RANK = int(os.getenv("RANK", -1))

# Settings
NUM_THREADS = min(8, max(1, os.cpu_count() - 1))  # number of YOLOv5 multiprocessing threads
DATASETS_DIR = Path(os.getenv("YOLOv5_DATASETS_DIR", ROOT.parent / "datasets"))  # global datasets directory
AUTOINSTALL = str(os.getenv("YOLOv5_AUTOINSTALL", True)).lower() == "true"  # global auto-install mode
VERBOSE = str(os.getenv("YOLOv5_VERBOSE", True)).lower() == "true"  # global verbose mode
TQDM_BAR_FORMAT = "{l_bar}{bar:10}{r_bar}"  # tqdm bar format
FONT = "Arial.ttf"  # https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf

torch.set_printoptions(linewidth=320, precision=5, profile="long")
np.set_printoptions(linewidth=320, formatter={"float_kind": "{:11.5g}".format})  # format short g, %precision=5
pd.options.display.max_columns = 10
cv2.setNumThreads(0)  # prevent OpenCV from multithreading (incompatible with PyTorch DataLoader)
os.environ["NUMEXPR_MAX_THREADS"] = str(NUM_THREADS)  # NumExpr max threads
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)  # OpenMP max threads (PyTorch and SciPy)


def is_kaggle():
    """Check if the current environment is Kaggle."""
    return os.environ.get("PWD") == "/kaggle/working"


def is_colab():
    """Check if the current environment is Google Colab."""
    return "google.colab" in sys.modules


def is_jupyter():
    """Check if the current environment is a Jupyter notebook."""
    try:
        from IPython import get_ipython

        return "IPKernelApp" in get_ipython().config
    except Exception:
        return False


def is_writeable(dir, test=False):
    """Check if a directory is writeable."""
    if test:
        file = Path(dir) / "tmp.txt"
        try:
            with open(file, "w"):
                pass
            file.unlink()
            return True
        except OSError:
            LOGGER.warning(f"WARNING ⚠️ directory not writeable: {dir}")
            return False
    return True


def is_ascii(s=""):
    """Check if string is composed of ASCII characters only."""
    return len(s.encode().decode("ascii", "ignore")) == len(s)


def emojis(str=""):
    """Return platform-dependent emoji-safe version of string."""
    return str.encode().decode("ascii", "ignore") if platform.system() == "Windows" else str


def yaml_save(file="data.yaml", data={}):
    """Save data to YAML file."""
    file = Path(file)
    if not file.parent.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", errors="ignore", encoding="utf-8") as f:
        yaml.safe_dump({k: str(v) if isinstance(v, Path) else v for k, v in data.items()}, f, sort_keys=False, allow_unicode=True)


def yaml_load(file="data.yaml"):
    """Load YAML file."""
    with open(file, errors="ignore", encoding="utf-8") as f:
        return yaml.safe_load(f)


def yaml_print(yaml_file: Optional[str] = None, yaml_dict: Optional[dict] = None):
    """Print YAML file or dict in a human-readable format."""
    import pprint

    if yaml_file is not None:
        yaml_dict = yaml_load(yaml_file)
    LOGGER.info(pprint.pformat(yaml_dict, indent=4))


def check_version(current="0.0.0", minimum="0.0.0", name="version ", pinned=False, hard=False, verbose=False):
    """Check version vs minimum required version."""
    current, minimum = (Path(x).stem for x in (current, minimum))
    result = (current.split(".") >= minimum.split("."))  # True if current >= minimum
    if not result and verbose:
        LOGGER.warning(f"WARNING ⚠️ {name}{current} is required, {name}{minimum} is required by YOLOv5")
    if hard and not result:
        import pkg_resources as pkg

        raise AssertionError(f"{name}{minimum} is required by YOLOv5, but {name}{pkg.get_distribution(name).version} is currently installed")
    return result


def check_yaml(file, suffix=(".yaml", ".yml")):
    """Search/download YAML file and check its existence, returning path or raising error."""
    if isinstance(file, str) and file.endswith(suffix):
        return file
    else:
        raise TypeError(f"ERROR: {file} must be *.yaml or *.yml")


def check_file(file, suffix=""):
    """Search/download file (if necessary) and check its existence, returning path or raising error."""
    file = str(file).strip()
    if not (file.startswith("http://") or file.startswith("https://")) and not Path(file).exists():
        files = glob.glob(str(ROOT / "**" / file), recursive=True) or glob.glob(str(ROOT.parent / "**" / file), recursive=True)
        if not files:
            raise FileNotFoundError(f"{file} not found")
        if len(files) > 1:
            raise FileNotFoundError(f"Multiple files matching {file} found: {files}")
        file = files[0]
    if file.startswith("http://") or file.startswith("https://"):
        file = torch.hub.download_url_to_file(file, Path(file).name)
    if suffix and not file.endswith(suffix):
        raise TypeError(f"file={file} must have {suffix} suffix")
    return file


def check_suffix(file="yolov5s.pt", suffix=".pt"):
    """Check if file(s) have correct suffix."""
    if isinstance(file, str):
        file = [file]
    for f in file:
        if Path(f).suffix.lower() not in suffix:
            import pkg_resources as pkg

            raise TypeError(f"file={f} does not have acceptable suffix, must be {suffix}")


def check_requirements(requirements=ROOT / "requirements.txt", exclude=(), install=True, cmds=()):
    """Check if installed dependencies meet requirements.

    Args:
        requirements (Union[Path, str]): Path to requirements.txt file or single requirement string.
        exclude (tuple): Packages to exclude from check.
        install (bool): Install missing packages.
        cmds (tuple): Additional commands to pass to pip install.
    """
    prefix = colorstr("red", "bold", "requirements:")
    if isinstance(requirements, (str, Path)):
        file = Path(requirements)
        assert file.exists(), f"{prefix} {file.resolve()} not found"
        with open(file) as f:
            requirements = [f"{x.name}{x.specifier}" for x in pkg.parse_requirements(f) if x.name not in exclude]
    else:
        requirements = [x for x in requirements if x.split()[0].split("[")[0] not in exclude]

    n = 0
    for r in requirements:
        try:
            pkg.require(r)
        except (pkg.VersionConflict, pkg.DistributionNotFound):
            if install:
                LOGGER.info(f"{prefix} Installing {r} and dependencies from {file}...")
                s = " ".join(cmds) if cmds else ""
                os.system(f'pip install --no-cache-dir "{r}" {s}')
                n += 1
            else:
                raise ImportError(f"{prefix} {r} not found and is required by YOLOv5")

    if n:
        LOGGER.info(f"{prefix} {n} package{'s' * (n > 1)} updated per {file.resolve()}\n")
    return True


def check_git_status(repo="ultralytics/yolov5", branch="master"):
    """Check if git repo is up to date with remote repo."""
    cwd = Path(__file__).resolve().parent.parent
    s = "git stash" if is_ascii() else ""
    try:
        assert platform.system() != "Windows", "skipping git check (not supported on Windows)"
        assert check_git_info(), "is not a git repository"
        n = int(check_output("git rev-list HEAD..origin/master --count", shell=True))
        if n > 0:
            s = f"⚠️ WARNING: code is out of date by {n} commit{'s' * (n > 1)}. " \
                f"Use 'git pull' to update or 'git clone https://github.com/{repo}' to download latest."
            LOGGER.warning(s)
        return not n
    except Exception as e:
        LOGGER.warning(f"⚠️ git check failure: {e}")
        return False


def check_git_info():
    """Check if git is installed and current directory is a git repository."""
    try:
        check_output("git --version", shell=True)
        check_output("git status", shell=True)
        return True
    except Exception:
        return False


def print_args(args: Optional[dict] = None, show_file=True, show_func=False):
    """Print function arguments (optional args dict)."""
    x = inspect.currentframe().f_back  # previous frame
    file, _, func, _, _ = inspect.getframeinfo(x)
    if args is None:  # get args automatically
        args, _, _, frm = inspect.getargvalues(x)
        args = {k: v for k, v in frm.items() if k in args}
    try:
        file = Path(file).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        file = Path(file).stem
    s = (f"{file}: ") if show_file else "" + (f"{func}: ") if show_func else ""
    LOGGER.info(colorstr(s) + ", ".join(f"{k}={v}" for k, v in args.items()))


def init_seeds(seed=0, deterministic=False):
    """Initialize random number generator (RNG) seeds.

    Args:
        seed (int): Seed value.
        deterministic (bool): Whether to set deterministic algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for Multi-GPU, exception safe

    # torch.backends.cudnn.benchmark = True  # set True to speed up constant image size training
    if deterministic:
        if check_version(torch.__version__, "1.12.0"):
            torch.use_deterministic_algorithms(True, warn_only=True)  # warn if deterministic is not possible
            torch.backends.cudnn.benchmark = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        else:
            LOGGER.warning("WARNING ⚠️ deterministic=True requires torch>=1.12.0")


def strip_optimizer(f="best.pt", s=""):
    """Strip optimizer from checkpoint to reduce size (train -> val/inference).

    Args:
        f (str): Input checkpoint file path.
        s (str): Output checkpoint file path (optional).

    Returns:
        (dict): Stripped checkpoint dictionary.
    """
    x = torch.load(f, map_location=torch.device("cpu"))
    if x.get("ema"):
        x["model"] = x["ema"]
    for k in "optimizer", "best_fitness", "ema", "updates":
        x[k] = None
    x["epoch"] = -1
    x["model"].half()  # to FP16
    for p in x["model"].parameters():
        p.requires_grad = False
    torch.save(x, s or f)
    mb = os.path.getsize(s or f) / 1e6  # file size
    LOGGER.info(f"Optimizer stripped from {f},{(' saved as %s,' % s) if s else ''} {mb:.1f}MB")
    return x


def intersect_dicts(da, db, exclude=()):
    """Intersect two dictionaries, excluding keys containing 'exclude' strings.

    Args:
        da (dict): Dictionary to intersect.
        db (dict): Dictionary to intersect with.
        exclude (tuple): Keys containing these strings will be excluded.

    Returns:
        (dict): Intersected dictionary.
    """
    return {k: v for k, v in da.items() if k in db and not any(x in k for x in exclude) and v.shape == db[k].shape}


def make_divisible(x, divisor):
    """Returns nearest x divisible by divisor."""
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor


def file_size(path):
    """Return file/dir size (MB)."""
    mb = 1 << 20  # bytes to MiB (1024 ** 2)
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / mb
    elif path.is_dir():
        return sum(f.stat().st_size for f in path.glob("**/*") if f.is_file()) / mb
    else:
        return 0.0


def get_latest_run(search_dir="runs/train"):
    """Return path to most recent 'last.pt' in /runs/train, i.e. last saved training run."""
    last_list = glob.glob(f"{search_dir}/**/last*.pt", recursive=True)
    return max(last_list, key=os.path.getctime) if last_list else ""


def user_config_dir(dir="Ultralytics", env_var="YOLOV5_CONFIG_DIR"):
    """Return path to user configuration directory.

    Priority: env_var -> ~/.config/Ultralytics
    """
    env = os.getenv(env_var)
    if env:
        path = Path(env)  # i.e. /home/user/.config/Ultralytics
    else:
        path = Path.home() / ".config" / dir  # i.e. /home/user/.config/Ultralytics
    path.mkdir(parents=True, exist_ok=True)  # make directory
    return path


def colorstr(*input):
    """Colors a string using ANSI escape codes.

    Args:
        *input: Color arguments and string to colorize.

    Usage:
        colorstr('blue', 'hello world')
        colorstr('blue', 'bold', 'hello world')
    """
    # Colors a string https://en.wikipedia.org/wiki/ANSI_escape_code
    *args, string = input if len(input) > 1 else ("blue", "bold", input[0])
    colors = {
        "black": "\033[30m",  # basic colors
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "white": "\033[37m",
        "bright_black": "\033[90m",  # bright colors
        "bright_red": "\033[91m",
        "bright_green": "\033[92m",
        "bright_yellow": "\033[93m",
        "bright_blue": "\033[94m",
        "bright_magenta": "\033[95m",
        "bright_cyan": "\033[96m",
        "bright_white": "\033[97m",
        "end": "\033[0m",  # misc
        "bold": "\033[1m",
        "underline": "\033[4m",
    }
    return "".join(colors[x] for x in args) + f"{string}" + colors["end"]


def labels_to_class_weights(labels, nc=80):
    """Compute class weights (inversely proportional to class counts) from labels tensor.

    Args:
        labels (torch.Tensor): Labels tensor of shape [N, 5] (image_index, class, x, y, w, h).
        nc (int): Number of classes.

    Returns:
        (torch.Tensor): Class weights of shape [nc].
    """
    if labels[0] is None:  # no labels loaded
        return torch.Tensor()

    labels = np.concatenate(labels, 0)
    i = labels[:, 0].astype(int)
    assert 0 <= i.min() and i.max() < nc, f"labels classes must be 0<=classes<nc, but got {i.min()} to {i.max()} with nc={nc}"
    x = np.bincount(i, minlength=nc)
    x = x.max() / (x + 1e-6)  # weight inversely proportional to count
    x = x / x.sum() * nc  # normalize sum to nc
    return torch.from_numpy(x).float()


def labels_to_image_weights(labels, nc=80, class_weights=np.ones(80)):
    """Compute image weights based on class weights.

    Args:
        labels (list): List of labels, each of shape [N, 5].
        nc (int): Number of classes.
        class_weights (np.ndarray): Class weights.

    Returns:
        (np.ndarray): Image weights.
    """
    n = len(labels)
    class_counts = np.array([np.bincount(x[:, 0].astype(int), minlength=nc) for x in labels])
    image_weights = (class_weights.reshape(1, nc) * class_counts).sum(1)
    return image_weights


def xyxy2xywh(x):
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray or torch.Tensor): Input boxes.

    Returns:
        (np.ndarray or torch.Tensor): Converted boxes.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray or torch.Tensor): Input boxes.

    Returns:
        (np.ndarray or torch.Tensor): Converted boxes.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def xywhn2xyxy(x, w=640, h=640, padw=0, padh=0):
    """Convert nx4 boxes from [x, y, w, h] normalized to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray or torch.Tensor): Input boxes (normalized).
        w (int): Image width.
        h (int): Image height.
        padw (int): Padding width.
        padh (int): Padding height.

    Returns:
        (np.ndarray or torch.Tensor): Converted boxes.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = w * (x[..., 0] - x[..., 2] / 2) + padw  # top left x
    y[..., 1] = h * (x[..., 1] - x[..., 3] / 2) + padh  # top left y
    y[..., 2] = w * (x[..., 0] + x[..., 2] / 2) + padw  # bottom right x
    y[..., 3] = h * (x[..., 1] + x[..., 3] / 2) + padh  # bottom right y
    return y


def xyxy2xywhn(x, w=640, h=640, clip=False, eps=0.0):
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] normalized where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray or torch.Tensor): Input boxes.
        w (int): Image width.
        h (int): Image height.
        clip (bool): Whether to clip boxes to image boundaries.
        eps (float): Epsilon value for clipping.

    Returns:
        (np.ndarray or torch.Tensor): Converted boxes (normalized).
    """
    if clip:
        clip_coords(x, (h, w), eps=eps)  # warning: inplace clip
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = ((x[..., 0] + x[..., 2]) / 2) / w  # x center
    y[..., 1] = ((x[..., 1] + x[..., 3]) / 2) / h  # y center
    y[..., 2] = (x[..., 2] - x[..., 0]) / w  # width
    y[..., 3] = (x[..., 3] - x[..., 1]) / h  # height
    return y


def xyn2xy(x, w=640, h=640, padw=0, padh=0):
    """Convert normalized segments into pixel segments, shape (n,2).

    Args:
        x (np.ndarray or torch.Tensor): Input segments (normalized).
        w (int): Image width.
        h (int): Image height.
        padw (int): Padding width.
        padh (int): Padding height.

    Returns:
        (np.ndarray or torch.Tensor): Converted segments (pixels).
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = w * x[..., 0] + padw  # top left x
    y[..., 1] = h * x[..., 1] + padh  # top left y
    return y


def segment2box(segment, width=640, height=640):
    """Convert 1 segment label to 1 box label, applying inside-image constraint, i.e. (xy1, xy2, ...) to (xyxy).

    Args:
        segment (np.ndarray): Input segment.
        width (int): Image width.
        height (int): Image height.

    Returns:
        (np.ndarray): Converted box.
    """
    x, y = segment.T  # segment xy
    inside = (x >= 0) & (y >= 0) & (x <= width) & (y <= height)
    x, y = x[inside], y[inside]
    return np.array([x.min(), y.min(), x.max(), y.max()], dtype=np.float32) if any(x) else np.zeros(4, dtype=np.float32)


def segments2boxes(segments):
    """Convert segment labels to box labels, i.e. (cls, xy1, xy2, ...) to (cls, xywh).

    Args:
        segments (list): List of segments.

    Returns:
        (np.ndarray): Converted boxes.
    """
    boxes = []
    for s in segments:
        x, y = s.T  # segment xy
        boxes.append([x.min(), y.min(), x.max(), y.max()])  # cls, xyxy
    return xyxy2xywh(np.array(boxes))  # cls, xywh


def resample_segments(segments, n=1000):
    """Resample a segment to n points (normalized).

    Args:
        segments (list): List of segments.
        n (int): Number of points to resample to.

    Returns:
        (list): Resampled segments.
    """
    for i, s in enumerate(segments):
        s = np.concatenate((s, s[0:1, :]), axis=0)
        x = np.linspace(0, len(s) - 1, n)
        xp = np.arange(len(s))
        segments[i] = np.concatenate([np.interp(x, xp, s[:, i]) for i in range(2)]).reshape(2, -1).T  # segment xy
    return segments


def clip_coords(boxes, shape, eps=0.0):
    """Clip bounding boxes to image bounds (in-place).

    Args:
        boxes (torch.Tensor or np.ndarray): Boxes to clip.
        shape (tuple): Image shape (height, width).
        eps (float): Epsilon value for clipping.
    """
    if isinstance(boxes, torch.Tensor):
        boxes[:, 0].clamp_(min=eps, max=shape[1] - eps)  # x1
        boxes[:, 1].clamp_(min=eps, max=shape[0] - eps)  # y1
        boxes[:, 2].clamp_(min=eps, max=shape[1] - eps)  # x2
        boxes[:, 3].clamp_(min=eps, max=shape[0] - eps)  # y2
    else:  # np.array
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(eps, shape[1] - eps)  # x1, x2
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(eps, shape[0] - eps)  # y1, y2


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """Rescale coords (xyxy) from img1_shape to img0_shape.

    Args:
        img1_shape (tuple): Shape of image coords were calculated on (height, width).
        coords (torch.Tensor or np.ndarray): Coords to rescale.
        img0_shape (tuple): Shape of image to rescale to (height, width).
        ratio_pad (tuple): Optional (ratio, pad) from letterbox.

    Returns:
        (torch.Tensor or np.ndarray): Rescaled coords.
    """
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def convert_coco_json(json_dir="coco/annotations/", use_segments=False, cls91to80=False):
    """Convert COCO JSON format to YOLO format labels.

    Args:
        json_dir (str): Directory containing COCO JSON files.
        use_segments (bool): Whether to use segmentation masks.
        cls91to80 (bool): Whether to convert 91-class to 80-class.
    """
    save_dir = make_dirs()  # output directory
    coco80 = coco91_to_coco80_class()

    # Import json
    for json_file in sorted(Path(json_dir).resolve().glob("*.json")):
        fn = Path(save_dir) / "labels" / json_file.stem.replace("instances_", "")  # folder name
        fn.mkdir(parents=True, exist_ok=True)
        with open(json_file) as f:
            data = json.load(f)

        # Create image dict
        images = {"%g" % x["id"]: x for x in data["images"]}
        # Create image-annotations dict
        imgToAnns = defaultdict(list)
        for ann in data["annotations"]:
            imgToAnns[ann["image_id"]].append(ann)

        # Write labels file
        for img_id, anns in tqdm(imgToAnns.items(), desc=f"Annotations {json_file}"):
            img = images["%g" % img_id]
            h, w, f = img["height"], img["width"], img["file_name"]

            bboxes = []
            segments = []
            for ann in anns:
                if ann["iscrowd"]:
                    continue
                # The COCO box format is [top left x, top left y, width, height]
                box = np.array(ann["bbox"], dtype=np.float64)
                box[:2] += box[2:] / 2  # xy top-left corner to center
                box[[0, 2]] /= w  # normalize x
                box[[1, 3]] /= h  # normalize y
                if box[2] <= 0 or box[3] <= 0:  # if w <= 0 and h <= 0
                    continue

                cls = coco80[ann["category_id"] - 1] if cls91to80 else ann["category_id"] - 1  # class
                box = [cls] + box.tolist()
                if box not in bboxes:
                    bboxes.append(box)
                # Segments
                if use_segments:
                    if len(ann["segmentation"]) > 1:
                        s = merge_multi_segment(ann["segmentation"])
                        s = (np.concatenate(s, axis=0) / np.array([w, h])).reshape(-1).tolist()
                    else:
                        s = [j for i in ann["segmentation"] for j in i]  # all segments concatenated
                        s = (np.array(s).reshape(-1, 2) / np.array([w, h])).reshape(-1).tolist()
                    s = [cls] + s
                    if s not in segments:
                        segments.append(s)

            # Write
            with open((fn / f).with_suffix(".txt"), "a") as file:
                for i in range(len(bboxes)):
                    line = *(segments[i] if use_segments else bboxes[i]),  # cls, box or segments
                    file.write(("%g " * len(line)).rstrip() % line + "\n")


def coco91_to_coco80_class():
    """Convert 91-class COCO to 80-class COCO (used in YOLO).

    Returns:
        (list): Mapping from 91-class to 80-class.
    """
    return [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, None, 24, 25, None,
        None, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, None, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
        51, 52, 53, 54, 55, 56, 57, 58, 59, None, 60, None, None, 61, None, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
        None, 73, 74, 75, 76, 77, 78, 79, None
    ]


def coco80_to_coco91_class():
    """Convert 80-class COCO to 91-class COCO (used in YOLO).

    Returns:
        (list): Mapping from 80-class to 91-class.
    """
    return [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
        35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90
    ]


def merge_multi_segment(segments):
    """Merge multi segments to one list.

    Find the coordinates with min distance between each segment,
    then connect these coordinates with one thin line to merge all
    segments into one.

    Args:
        segments (list): List of segments.

    Returns:
        (list): Merged segments.
    """
    s = []
    segments = [np.array(i).reshape(-1, 2) for i in segments]
    idx_list = [[] for _ in range(len(segments))]

    # record the indexes with min distance between each segment
    for i in range(1, len(segments)):
        idx1, idx2 = min_index(segments[i - 1], segments[i])
        idx_list[i - 1].append(idx1)
        idx_list[i].append(idx2)

    # use two round to connect all the segments
    for k in range(2):
        # forward connection
        if k == 0:
            for i, idx in enumerate(idx_list):
                # middle segments have two indexes
                # reverse the index of middle segments
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]
                    segments[i] = segments[i][::-1, :]

                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                # deal with the first segment and the last one
                if i in [0, len(idx_list) - 1]:
                    s.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]
                    s.append(segments[i][idx[0]:idx[1] + 1])

        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in [0, len(idx_list) - 1]:
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    s.append(segments[i][nidx:])
    return s


def min_index(arr1, arr2):
    """Find a pair of indexes with the shortest distance.

    Args:
        arr1 (np.ndarray): First array.
        arr2 (np.ndarray): Second array.

    Returns:
        (tuple): Indexes with shortest distance.
    """
    dis = ((arr1[:, None, :] - arr2[None, :, :]) ** 2).sum(-1)
    return np.unravel_index(np.argmin(dis, axis=None), dis.shape)


def increment_path(path, exist_ok=False, sep="", mkdir=False):
    """Increment file/directory path, i.e. runs/exp --> runs/exp{sep}2, runs/exp{sep}3, ... etc.

    Args:
        path (str or Path): Path to increment.
        exist_ok (bool): Whether to return the path without incrementing.
        sep (str): Separator to use between path and number.
        mkdir (bool): Whether to create the directory.

    Returns:
        (Path): Incremented path.
    """
    path = Path(path)  # os-agnostic
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")

        # Method 1
        for n in range(2, 9999):
            p = f"{path}{sep}{n}{suffix}"  # increment path
            if not os.path.exists(p):  #
                break
        path = Path(p)

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)  # make directory

    return path


def set_logging(name=None, verbose=VERBOSE):
    """Sets up logging with appropriate levels and formatters.

    Args:
        name (str): Logger name.
        verbose (bool): Whether to set logging level to INFO.
    """
    # Sets level and returns logger
    rank = int(os.getenv("RANK", -1))  # rank in world for Multi-GPU trainings
    level = logging.INFO if verbose and rank in {-1, 0} else logging.WARNING
    log = logging.getLogger(name)
    log.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.setLevel(level)
    log.addHandler(handler)


# Initialize logging
set_logging()  # run before defining LOGGER
LOGGER = logging.getLogger("yolov5")  # define globally (used in train.py, val.py, detect.py, etc.)


class TryExcept(contextlib.ContextDecorator):
    """YOLOv5 TryExcept class.

    Usage:
        @TryExcept()
        def func():
            pass
    """

    def __init__(self, msg=""):
        """Initialize TryExcept context manager."""
        self.msg = msg

    def __enter__(self):
        """Enter context manager."""
        pass

    def __exit__(self, exc_type, value, traceback):
        """Exit context manager."""
        if value:
            print(emojis(f"{self.msg}{value}"))
        return True


def threaded(func):
    """Multi-threads a function.

    Usage:
        @threaded
        def func():
            pass
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        """Wrapper function for threaded decorator."""
        threading.Thread(target=func, args=args, kwargs=kwargs).start()

    return wrapper


def build_lr_scheduler(optimizer, lrf, num_epochs, warmup=False, warmup_epochs=0, warmup_bias_lr=0.0, warmup_momentum=0.0, cos_lr=False):
    """Build learning rate scheduler.

    Args:
        optimizer: PyTorch optimizer.
        lrf (float): Final learning rate factor.
        num_epochs (int): Number of epochs.
        warmup (bool): Whether to use warmup.
        warmup_epochs (int): Number of warmup epochs.
        warmup_bias_lr (float): Warmup bias learning rate.
        warmup_momentum (float): Warmup momentum.
        cos_lr (bool): Whether to use cosine annealing.

    Returns:
        (torch.optim.lr_scheduler): Learning rate scheduler.
    """
    if cos_lr:
        # Cosine LR scheduler
        lf = lambda x: ((1 + math.cos(x * math.pi / num_epochs)) / 2) * (1 - lrf) + lrf  # cosine
    else:
        # Linear LR scheduler
        lf = lambda x: (1 - x / num_epochs) * (1 - lrf) + lrf  # linear
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    return scheduler


def one_cycle(y1=0.0, y2=1.0, steps=100):
    """Returns a lambda function for the one-cycle lr scheduler.

    Args:
        y1 (float): Initial value.
        y2 (float): Final value.
        steps (int): Number of steps.

    Returns:
        (function): Lambda function for one-cycle scheduling.
    """
    # lambda function for sinusoidal ramp from y1 to y2
    return lambda x: ((1 - math.cos(x * math.pi / steps)) / 2) * (y2 - y1) + y1


def nms(boxes, scores, iou_threshold):
    """Non-maximum suppression.

    Args:
        boxes (np.ndarray): Bounding boxes.
        scores (np.ndarray): Confidence scores.
        iou_threshold (float): IoU threshold.

    Returns:
        (np.ndarray): Indices of boxes to keep.
    """
    return torch.ops.torchvision.nms(boxes, scores, iou_threshold)


def box_iou(box1, box2):
    """Return intersection-over-union (Jaccard index) of boxes.

    Args:
        box1 (torch.Tensor): First set of boxes.
        box2 (torch.Tensor): Second set of boxes.

    Returns:
        (torch.Tensor): IoU matrix.
    """
    # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
    """
    Return intersection-over-union (Jaccard index) of boxes.
    Both sets of boxes are expected to be in (x1, y1, x2, y2) format.
    Arguments:
        box1 (Tensor[N, 4])
        box2 (Tensor[M, 4])
    Returns:
        iou (Tensor[N, M]): the NxM matrix containing the pairwise
            IoU values for every element in boxes1 and boxes2
    """

    def box_area(box):
        """Return area of box."""
        # box = 4xn
        return (box[2] - box[0]) * (box[3] - box[1])

    area1 = box_area(box1.T)
    area2 = box_area(box2.T)

    # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
    inter = (torch.min(box1[:, None, 2:], box2[:, 2:]) - torch.max(box1[:, None, :2], box2[:, :2])).clamp(0).prod(2)
    return inter / (area1[:, None] + area2 - inter)  # iou = inter / (area1 + area2 - inter)


def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300,
    nm=0,  # number of masks
):
    """Run Non-Maximum Suppression (NMS) on inference results to reject overlapping detections.

    Args:
        prediction (torch.Tensor): Model predictions.
        conf_thres (float): Confidence threshold.
        iou_thres (float): IoU threshold.
        classes (list): Filter by class.
        agnostic (bool): Class-agnostic NMS.
        multi_label (bool): Allow multi-label per box.
        labels (list): Labels for auto-labelling.
        max_det (int): Maximum number of detections.
        nm (int): Number of masks.

    Returns:
        (list): List of detections per image.
    """
    # Checks
    assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * prediction.shape[0]  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nm == 0  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * prediction.shape[0]
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[x[..., 4] > conf_thres]  # confidence

        # Cat apriori labels if autolabelling
        if labels and len(labels[xi]):
            lb = labels[xi]
            v = torch.zeros((len(lb), self.nc + 5 + nm), device=x.device)
            v[:, :4] = lb[:, 1:5]  # box
            v[:, 4] = 1.0  # conf
            v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
            x = torch.cat((x, v), 0)

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])
        mask = x[:, 6:6 + nm]  # zero columns if no masks

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:5 + self.nc] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float(), mask[i]), 1)
        else:  # best class only
            conf, j = x[:, 5:5 + self.nc].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        # Apply finite constraint
        # if not torch.isfinite(x).all():
        #     x = x[torch.isfinite(x).all(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        elif n > max_nms:  # excess boxes
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        if i.shape[0] > max_det:  # limit detections
            i = i[:max_det]
        if merge and (1 < n < 3e3):  # Merge NMS (boxes merged using weighted mean)
            # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
            iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
            weights = iou * scores[None]  # box weights
            x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
            if redundant:
                i = i[iou.sum(1) > 1]  # require redundancy

        output[xi] = x[i]
        if (time.time() - t) > time_limit:
            LOGGER.warning(f"WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return output


def strip_optimizer(f="best.pt", s=""):
    """Strip optimizer from checkpoint to reduce size (train -> val/inference).

    Args:
        f (str): Input checkpoint file path.
        s (str): Output checkpoint file path (optional).

    Returns:
        (dict): Stripped checkpoint dictionary.
    """
    x = torch.load(f, map_location=torch.device("cpu"))
    if x.get("ema"):
        x["model"] = x["ema"]
    for k in "optimizer", "best_fitness", "ema", "updates":
        x[k] = None
    x["epoch"] = -1
    x["model"].half()  # to FP16
    for p in x["model"].parameters():
        p.requires_grad = False
    torch.save(x, s or f)
    mb = os.path.getsize(s or f) / 1e6  # file size
    LOGGER.info(f"Optimizer stripped from {f},{(' saved as %s,' % s) if s else ''} {mb:.1f}MB")
    return x


def intersect_dicts(da, db, exclude=()):
    """Intersect two dictionaries, excluding keys containing 'exclude' strings.

    Args:
        da (dict): Dictionary to intersect.
        db (dict): Dictionary to intersect with.
        exclude (tuple): Keys containing these strings will be excluded.

    Returns:
        (dict): Intersected dictionary.
    """
    return {k: v for k, v in da.items() if k in db and not any(x in k for x in exclude) and v.shape == db[k].shape}


def save_one_box(xyxy, im, file="image.jpg", gain=1.02, pad=10, square=False, BGR=False, save=True):
    """Save image crop as file.

    Args:
        xyxy (torch.Tensor or np.ndarray): Bounding box coordinates.
        im (np.ndarray): Input image.
        file (str): Output file path.
        gain (float): Gain factor for box expansion.
        pad (int): Padding for box expansion.
        square (bool): Whether to make square crops.
        BGR (bool): Whether image is in BGR format.
        save (bool): Whether to save the crop.

    Returns:
        (np.ndarray): Cropped image.
    """
    # Save image crop as {file} with crop size multiple {gain} and {pad} pixels.
    # Save a second, square-padded crop if {square} is True.
    xyxy = torch.tensor(xyxy).view(-1, 4)
    b = xyxy2xywh(xyxy)  # boxes
    if square:
        b[:, 2:] = b[:, 2:].max(1)[0].unsqueeze(1)  # attempt rectangle to square
    b[:, 2:] = b[:, 2:] * gain + pad  # box wh * gain + pad
    xyxy = xywh2xyxy(b).long()
    clip_coords(xyxy, im.shape)
    crop = im[int(xyxy[0, 1]):int(xyxy[0, 3]), int(xyxy[0, 0]):int(xyxy[0, 2]), ::(1 if BGR else -1)]
    if save:
        file.parent.mkdir(parents=True, exist_ok=True)  # make directory
        cv2.imwrite(str(increment_path(file).with_suffix(".jpg")), crop)
    return crop


def crop_mask(masks, boxes):
    """Crop masks with bounding boxes.

    Args:
        masks (torch.Tensor): Masks to crop.
        boxes (torch.Tensor): Bounding boxes.

    Returns:
        (torch.Tensor): Cropped masks.
    """
    n, h, w = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # x1 shape(n,1,1)
    r = torch.arange(w, device=masks.device)[None, None, :]  # rows shape(1,1,w)
    c = torch.arange(h, device=masks.device)[None, :, None]  # cols shape(1,h,1)

    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))


def process_mask(protos, masks_in, bboxes, shape, upsample=False):
    """Crop and resize masks to desired shape.

    Args:
        protos (torch.Tensor): Prototype masks.
        masks_in (torch.Tensor): Input masks.
        bboxes (torch.Tensor): Bounding boxes.
        shape (tuple): Desired shape (height, width).
        upsample (bool): Whether to upsample.

    Returns:
        (torch.Tensor): Processed masks.
    """
    c, mh, mw = protos.shape  # CHW
    ih, iw = shape
    masks = (masks_in @ protos.float().view(c, -1)).sigmoid().view(-1, mh, mw)  # CHW

    downsampled_bboxes = bboxes.clone()
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    downsampled_bboxes[:, 1] *= mh / ih
    downsampled_bboxes[:, 3] *= mh / ih

    masks = crop_mask(masks, downsampled_bboxes)  # CHW
    if upsample:
        masks = F.interpolate(masks[None], shape, mode="bilinear", align_corners=False)[0]  # CHW
    return masks.gt_(0.5)


def scale_image(im1_shape, masks, im0_shape, ratio_pad=None):
    """Rescale masks from im1_shape to im0_shape.

    Args:
        im1_shape (tuple): Shape of image masks were calculated on (height, width).
        masks (torch.Tensor): Masks to rescale.
        im0_shape (tuple): Shape of image to rescale to (height, width).
        ratio_pad (tuple): Optional (ratio, pad) from letterbox.

    Returns:
        (torch.Tensor): Rescaled masks.
    """
    if ratio_pad is None:  # calculate from im0_shape
        gain = min(im1_shape[0] / im0_shape[0], im1_shape[1] / im0_shape[1])  # gain  = old / new
        pad = (im1_shape[1] - im0_shape[1] * gain) / 2, (im1_shape[0] - im0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    nl, nh, nw = masks.shape
    # Remove padding
    masks = masks[:, int(pad[1]):int(im1_shape[0] - pad[1]), int(pad[0]):int(im1_shape[1] - pad[0])]

    # Resize
    masks = F.interpolate(masks[None], im0_shape[:2], mode="bilinear", align_corners=False)[0]
    return masks


def make_divisible(x, divisor):
    """Returns nearest x divisible by divisor."""
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor


def check_img_size(imgsz, s=32, floor=0):
    """Verify image size is a multiple of stride s in each dimension."""
    if isinstance(imgsz, int):  # integer i.e. img_size=640
        new_size = max(make_divisible(imgsz, int(s)), floor)
    else:  # list i.e. img_size=[640, 480]
        imgsz = list(imgsz)  # convert to list if tuple
        new_size = [max(make_divisible(x, int(s)), floor) for x in imgsz]
    if new_size != imgsz:
        LOGGER.warning(f"WARNING ⚠️ --img-size {imgsz} must be multiple of max stride {s}, updating to {new_size}")
    return new_size


def xyxy2xywh(x):
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def clip_boxes(boxes, shape):
    """Clip boxes (xyxy) to image bounds (in-place)."""
    boxes[:, 0].clamp_(0, shape[1])  # x1
    boxes[:, 1].clamp_(0, shape[0])  # y1
    boxes[:, 2].clamp_(0, shape[1])  # x2
    boxes[:, 3].clamp_(0, shape[0])  # y2


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    """Rescale boxes (xyxy) from img1_shape to img0_shape."""
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    boxes[:, [0, 2]] -= pad[0]  # x padding
    boxes[:, [1, 3]] -= pad[1]  # y padding
    boxes[:, :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes
