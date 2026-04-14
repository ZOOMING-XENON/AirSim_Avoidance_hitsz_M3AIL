import os
import json
import time
import torch
import argparse
import datetime
import matplotlib
import numpy as np
import torch.nn as nn
from ruamel.yaml import YAML
from types import SimpleNamespace
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from scipy.spatial.transform import Rotation as R

import wandb

# from accelerate import Accelerator
from transformers import TrainingArguments, Trainer

import Aeroseek.model.utils.utils as utils
from Aeroseek.model.dataset import Aeroseek_Dataset
from Aeroseek.model.resnet_model import Aeroseek, load_model

# from Aeroseek.model.resnet_model import load_model, Aeroseek
from Aeroseek.model.traj_optimizer import TrajOptimizer


class AeroseekTrainer(Trainer):
    def __init__(self, config, **kwargs):
        """
        Custom Trainer for Aeroseek model with specialized loss functions and logging.
        """
        super().__init__(**kwargs)
        # self.accelerator = Accelerator()
        utils.save_all_args(config, self.args.output_dir)
        # Initialize the camera params
        self.config = config
        self.uav_param = utils.UAVParam(self.config)
        # Initialize gradient optimizer
        self.traj_optimizer = TrajOptimizer(self.config)
        # Initialize metrics tracking
        self.image_logging_step = 0
        self.use_wandb = False
        self.use_tensorboard = False
        self.tb_writer = None
        self._init_loggers(self.args)

        self.target_dtype = torch.float32
        if self.args.fp16:
            self.target_dtype = torch.float16
        elif self.args.bf16:
            self.target_dtype = torch.bfloat16

    def _init_loggers(self, args):
        """Initialize loggers based on report_to argument"""
        # if not self.accelerator.is_main_process:
        #     return
        if "wandb" in args.report_to:
            self.use_wandb = True
            wandb.init(project="Aeroseek", name=args.run_name)

        if "tensorboard" in args.report_to:
            self.use_tensorboard = True
            log_dir = os.path.join(args.output_dir, "tensorboard")
            os.makedirs(log_dir, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=log_dir)

    def log_metrics(self, metrics, step=None):
        """Log metrics to enabled logging platforms"""
        # if not self.accelerator.is_main_process:
        #     return
        if self.use_wandb:
            wandb.log(metrics, step=step)

        if self.use_tensorboard and self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, global_step=step)

    def log_images(self, tag, images, step=None):
        """Log images to enabled logging platforms"""
        # if not self.accelerator.is_main_process:
        #     return
        if self.use_wandb:
            wandb.log({tag: wandb.Image(images)}, step=step)

        if self.use_tensorboard and self.tb_writer is not None:
            self.tb_writer.add_image(tag, images, global_step=step)

    def tensor_to_numpy(self, data: torch.Tensor):
        return data.detach().cpu().to(torch.float32).numpy()

    def prepare_traj_optimizer_inputs(self, inputs):
        cur_pos = inputs["pos"].repeat_interleave(
            self.config.traj_num, dim=0
        )  # world frame [tensor]
        cur_quats = self.tensor_to_numpy(
            inputs["quat"].repeat_interleave(self.config.traj_num, dim=0)
        )  # numpy
        cur_vel_acc_goal = inputs["obs"].repeat_interleave(
            self.config.traj_num, dim=0
        )  # body frame [tensor]
        cur_map_ids = inputs["map_id"].repeat_interleave(self.config.traj_num, dim=0)

        cur_vel_w = utils.rotate(cur_quats, cur_vel_acc_goal[:, 0:3])
        cur_acc_w = utils.rotate(cur_quats, cur_vel_acc_goal[:, 3:6])
        cur_states = torch.cat((cur_pos, cur_vel_w, cur_acc_w), dim=-1)
        cur_goals_w = utils.transform(
            cur_quats, cur_pos, cur_vel_acc_goal[:, 6:9] * self.uav_param.goal_length
        )
        return cur_states, cur_quats, cur_goals_w, cur_map_ids

    def compute_loss(
        self, model: Aeroseek, inputs, return_outputs=False, num_items_in_batch=None
    ):
        """
        Compute custom loss for Aeroseek model.
        """
        # prepare the inputs
        for k, v in inputs.items():
            inputs[k] = v.to(self.target_dtype)
        # prepare the traj optimizer param
        cur_states, cur_quats, cur_goals_w, cur_map_ids = (
            self.prepare_traj_optimizer_inputs(inputs)
        )
        # model forward pass
        inputs["obs"] = self.uav_param.normalize_obs(inputs["obs"])
        outputs = model(**inputs)
        outputs, length, length_cost = model.pred_to_endstate(
            outputs, self.uav_param
        )  # [batch_size * traj_num, [xp yp zp xv yv zv xa ya za loss]] body frame
        end_states = outputs[:, 0:9]
        loss_preds = outputs[:, 9:10]
        # transform to world frame
        outputs_pw = utils.transform(cur_quats, cur_states[:, 0:3], end_states[:, 0:3])
        outputs_vw = utils.rotate(cur_quats, end_states[:, 3:6])
        outputs_aw = utils.rotate(cur_quats, end_states[:, 6:9])
        end_states = torch.cat((outputs_pw, outputs_vw, outputs_aw), dim=-1)

        traj_time = (
            torch.zeros(cur_states.shape[0])
            .fill_(self.uav_param.segment_time / self.uav_param.traj_num)
            .to(cur_states)
        )
        # print(cur_states[0,:])
        # print(end_states[0,:])
        # print(cur_goals_w[0,:])
        cost_component = self.traj_optimizer.optimize_trajectory(
            cur_states, end_states, traj_time, cur_map_ids, None, cur_goals_w
        )
        traj_costs = cost_component["total_cost"].clone().detach()
        pred_cost_loss = F.mse_loss(loss_preds, traj_costs).mean()
        total_loss = cost_component["total_cost"].mean() + 10 * pred_cost_loss + length_cost.mean() * self.config.wl
        # Log metrics
        self.log_metrics(
            {
                "train/smooth_loss": cost_component["cost_smooth"],
                "train/colli_loss": cost_component["cost_collide"],
                "train/goal_loss": cost_component["cost_goal"],
                "train/radio_mean": length.clone().detach().mean(),
                "train/segment_traj_costs": length_cost.clone().detach().mean(),
                "train/traj_costs": traj_costs.mean(),
                "train/loss_pred_loss": pred_cost_loss.detach().mean().item(),
            },
            step=self.state.global_step,
        )
        return (total_loss, outputs) if return_outputs else total_loss

    def _log_predictions(self, inputs, outputs):
        """
        Helper method to log prediction visualizations.
        TODO: Implement your prediction visualization logic
        """
        # Save to disk
        save_dir = os.path.join(self.args.output_dir, "prediction_visuals")
        os.makedirs(save_dir, exist_ok=True)
        # vutils.save_image(...)


def main():
    # Initialize model optimizer param
    all_args = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    # Load model
    model = load_model(all_args)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    all_args.model_type = model.model_type
    # Initialize your dataset
    train_dataset = Aeroseek_Dataset(all_args)
    # Training arguments
    now = datetime.datetime.now()
    time_str = now.strftime("%Y%m%d_%H%M%S")
    output_dir = f"{all_args.output_dir}/{time_str}"
    training_args = TrainingArguments(
        run_name=output_dir,
        output_dir=output_dir,
        per_device_train_batch_size=all_args.num_batches,
        gradient_accumulation_steps=all_args.accumulate_step,
        learning_rate=all_args.learning_rate,
        weight_decay=all_args.weight_decay,
        max_steps=all_args.num_iteration,
        bf16=False,
        report_to=all_args.report_to.split(","),
        dataloader_num_workers=4,
        save_steps=20,
        logging_steps=10,
        save_total_limit=3,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        dataloader_drop_last=True,
        max_grad_norm=1,
        warmup_steps=300,
        lr_scheduler_type="constant_with_warmup",
    )
    # Initialize trainer
    trainer = AeroseekTrainer(
        config=all_args,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    # Start training
    trainer.train(resume_from_checkpoint=all_args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
