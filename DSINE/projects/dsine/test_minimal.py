import argparse
import os
from pathlib import Path
import sys
import glob
import time
import numpy as np

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import sys

from tqdm import tqdm
#sys.path.append('../../')
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, repo_root)
print("Repo root:", repo_root)
import utils.utils as utils
import projects.dsine.config as config
from utils.projection import intrins_from_fov, intrins_from_txt

if __name__ == '__main__':
    device = torch.device('cuda')
     # args
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='./samples/img/')
    parser.add_argument('--intrinsic_dir', type=str, default='./samples/intrinsics/')
    # Allow an extra positional arg (experiment config) already consumed by config.get_args
    io_args, remaining_argv = parser.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining_argv
    args = config.get_args(test=True)
    assert os.path.exists(args.ckpt_path)

    if args.NNET_architecture == 'v00':
        from models.dsine.v00 import DSINE_v00 as DSINE
    elif args.NNET_architecture == 'v01':
        from models.dsine.v01 import DSINE_v01 as DSINE
    elif args.NNET_architecture == 'v02':
        from models.dsine.v02 import DSINE_v02 as DSINE
    elif args.NNET_architecture == 'v02_kappa':
        from models.dsine.v02_kappa import DSINE_v02_kappa as DSINE
    else:
        raise Exception('invalid arch')

    model = DSINE(args).to(device)
    model = utils.load_checkpoint(args.ckpt_path, model)
    model.eval()

    img_paths = glob.glob(io_args.input_dir + '/*.png')
    img_paths.sort()
    total_images = len(img_paths)
    print(f"input dir: {io_args.input_dir}, found {total_images} images.")
    os.makedirs( io_args.input_dir + "/normal_dsine/", exist_ok=True)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    with torch.no_grad(), torch.cuda.amp.autocast():
        total_times = []
        fwd_times = []
        for img_path in tqdm(img_paths, desc="DSINE inference", unit="img", total=total_images, mininterval=0.1, unit_scale=True):
            print(img_path)

            # per image total timer
            t_total0 = time.perf_counter()

            ext = os.path.splitext(img_path)[1]
            img = Image.open(img_path).convert('RGB')
            img = np.array(img).astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

            # pad input
            _, _, orig_H, orig_W = img.shape
            lrtb = utils.get_padding(orig_H, orig_W)
            img = F.pad(img, lrtb, mode="constant", value=0.0)
            img = normalize(img)

            # get intrinsics
            img_p = Path(img_path)
            intrins_path = Path(io_args.intrinsic_dir) / f"{img_p.stem}.txt"
            if intrins_path.exists():
                intrins = intrins_from_txt(str(intrins_path), device=device).unsqueeze(0)
            else:
                intrins = intrins_from_fov(new_fov=60.0, H=orig_H, W=orig_W, device=device).unsqueeze(0)
            intrins[:, 0, 2] += lrtb[0]
            intrins[:, 1, 2] += lrtb[2]

            torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()
            pred_norm = model(img, intrins=intrins)[-1]
            torch.cuda.synchronize()
            fwd_times.append(time.perf_counter() - t_fwd0)
            pred_norm = pred_norm[:, :, lrtb[2]:lrtb[2]+orig_H, lrtb[0]:lrtb[0]+orig_W]

            # save to output folder
            output_dir = Path(io_args.input_dir).parent / "normal_dsine"
            os.makedirs(output_dir, exist_ok=True)
            target_path = output_dir / f"{img_p.stem}.png"

            pred_norm = pred_norm.detach().cpu().permute(0, 2, 3, 1).numpy()
            pred_norm = (((pred_norm + 1) * 0.5) * 255).astype(np.uint8)
            im = Image.fromarray(pred_norm[0, ...])
            im.save(target_path)

            total_times.append(time.perf_counter() - t_total0)
            tqdm.write(f"{img_p.name}: forward {fwd_times[-1]*1e3:.1f} ms, total {total_times[-1]*1e3:.1f} ms")

    if len(fwd_times) > 0:
        mean_fwd_ms = np.mean(fwd_times) * 1e3
        mean_total_ms = np.mean(total_times) * 1e3
        print(f"DSINE inference done: {len(img_paths)} images | mean forward {mean_fwd_ms:.1f} ms | mean total {mean_total_ms:.1f} ms")
