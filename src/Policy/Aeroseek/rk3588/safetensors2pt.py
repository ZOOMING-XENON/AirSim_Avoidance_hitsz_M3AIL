import torch

from Aeroseek.model.vit_model import Aeroseek, load_model
from Aeroseek.model.utils import utils

# load config
all_args = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
all_args.ckpt_path = "results/20250809_214643/checkpoint-29300/model.safetensors"

# Load model
model = load_model(all_args)
model.eval()

# prepare inputs
depth = torch.randn(1, 1, all_args.img_height, all_args.img_width).to(all_args.device)
obs_s = torch.randn(1, all_args.input_state_dim).to(all_args.device)

# convert to onnx model
output_path = "src/Policy/Aeroseek/ckpts/Aeroseek.onnx"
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

