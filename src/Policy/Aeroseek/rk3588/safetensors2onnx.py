import re
import torch

from Aeroseek.model.nw_resnet_model import Aeroseek, load_model
from Aeroseek.model.utils import utils


def get_data_str(path_name):
    match = re.search(r"(\d{8})_(\d{6})", path_name)
    if match:
        date_str, time_str = match.groups(0)
        return f"{date_str}_{time_str}"
    else:
        return None
    
# load config
all_args = utils.load_config("results/20250913_203857/all_args.json")
all_args.ckpt_path = "results/20250913_203857/checkpoint-60420/model.safetensors"
date_str = get_data_str(all_args.ckpt_path)

# Load model
model = load_model(all_args)
model.eval()
print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
# prepare inputs
depth = torch.randn(1, 1, all_args.img_height, all_args.img_width).to(all_args.device)
obs_s = torch.randn(1, all_args.input_state_dim).to(all_args.device)

# convert to onnx model
output_path = f"src/Policy/Aeroseek/ckpts/{date_str}.onnx"
torch.onnx.export(
    model,
    (depth, obs_s),
    output_path,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["depth", "obs_s"],
    output_names=["output"]
)

import onnx
onnx_model = onnx.load(output_path)
onnx.checker.check_model(onnx_model)

