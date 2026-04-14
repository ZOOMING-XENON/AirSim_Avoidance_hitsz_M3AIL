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

import Aeroseek.model.utils.nw_utils as utils
from Aeroseek.model.dataset import Aeroseek_Dataset
from Aeroseek.model.nw_resnet_model import Aeroseek, load_model

# from Aeroseek.model.resnet_model import load_model, Aeroseek
from Aeroseek.model.nw_traj_optimizer import TrajOptimizer


def log_topk_grads(model, k=10):
    stats = []
    for n, p in model.named_parameters():
        if p.grad is not None:
            stats.append((n, p.grad.data.norm().item()))
    stats.sort(key=lambda x: x[1], reverse=True)
    for n, v in stats[:k]:
        print(f"{n:50s} | grad_norm={v:.3e}")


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
        torch.autograd.set_detect_anomaly(True)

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
        # for waypoints to world points
        cur_pos = inputs["pos"].repeat_interleave(
            self.config.traj_num, dim=0
        )  # world frame [tensor]
        cur_quats = self.tensor_to_numpy(
            inputs["quat"].repeat_interleave(self.config.traj_num, dim=0)
        )  # numpy
        # for traj generation
        cur_vel_acc_goal = inputs["obs"].repeat_interleave(
            self.config.traj_num, dim=0
        )  # body frame [tensor]
        cur_map_ids = inputs["map_id"].repeat_interleave(self.config.traj_num, dim=0)

        cur_vel_w = utils.rotate(cur_quats, cur_vel_acc_goal[:, 0:3])
        cur_acc_w = utils.rotate(cur_quats, cur_vel_acc_goal[:, 3:6])
        cur_vel_acc_w = torch.cat((cur_vel_w, cur_acc_w), dim=-1)
        cur_goals_w = utils.transform(
            cur_quats, cur_pos, cur_vel_acc_goal[:, 6:9] * self.uav_param.goal_length
        )
        # print(cur_pos.shape, cur_quats.shape, cur_constraints.shape, cur_goals_w.shape, cur_map_ids.shape)
        # torch.Size([64, 3]) (64, 4) torch.Size([16, 6]) torch.Size([16, 3]) torch.Size([16])
        # cur_pos: [B * traj_num, 3]
        # cur_vel_acc_goal: [B * traj_num, 6]
        # cur_quats: [B * traj_num, wxyz]
        # cur_goals_w: [B * traj_num, 3]
        # cur_map_ids: [B * traj_num]
        return cur_pos, cur_vel_acc_w, cur_quats, cur_goals_w, cur_map_ids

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
        cur_pos, cur_vel_acc_w, cur_quats, cur_goals_w, cur_map_ids = (
            self.prepare_traj_optimizer_inputs(inputs)
        )
        # model forward pass
        raw_obs = inputs["obs"]
        inputs["obs"] = self.uav_param.normalize_obs(inputs["obs"])
        outputs = model(**inputs)
        outputs_p, outputs_v, outputs_a, time_segment, score, length = (
            model.pred_to_endstate(outputs, self.uav_param)
        )
        # print("--------------------")
        # print(length)
        # outputs_p: [B, traj_num, 2, 3]
        # outputs_v: [B, traj_num, 2, 3]
        # outputs_a: [B, traj_num, 1, 3]
        # time_segment: [B, traj_num, 2]
        # score: [B, traj_num]
        # length: [B, traj_num, 2]

        # transform to world frame
        B, traj_num, N, D = outputs_p.shape
        mid_point_pw = utils.transform(
            cur_quats, cur_pos, outputs_p[:, :, 0, :].reshape(B * traj_num, D)
        ).reshape(B * traj_num, D)
        mid_point_vw = utils.rotate(
            cur_quats, outputs_v[:, :, 0, :].reshape(B * traj_num, D)
        ).reshape(B * traj_num, D)

        endstate_pw = utils.transform(
            cur_quats, cur_pos, outputs_p[:, :, 1, :].reshape(B * traj_num, D)
        ).reshape(B * traj_num, D)
        endstate_vp = utils.rotate(
            cur_quats, outputs_v[:, :, 1, :].reshape(B * traj_num, D)
        )
        endstate_ap = utils.rotate(
            cur_quats, outputs_a[:, :, 0, :].reshape(B * traj_num, D)
        )
        score = score.reshape(B * traj_num, 1)
        time_segment = time_segment.reshape(B * traj_num, 2)
        start_state = torch.cat((cur_pos, cur_vel_acc_w), dim=-1)  # [batch_size, 9]
        mid_state = torch.cat((mid_point_pw, mid_point_vw), dim=-1)  # [batch_size, 6]
        end_state = torch.cat(
            (endstate_pw, endstate_vp, endstate_ap), dim=-1
        )  # [batch_size, 9]
        # print(traj_time, traj_time.shape)
        # print(cur_states[0,:])
        # print(end_states[0,:])
        # print(cur_goals_w[0,:])
        cost_components, poly7_traj = self.traj_optimizer.optimize_trajectory(
            start_state,
            mid_state,
            end_state,
            time_segment,
            cur_map_ids,
            None,
            cur_goals_w,
        )
        
        total_loss_label = cost_components["total_cost"].detach().clone()
        pred_cost_loss = F.smooth_l1_loss(score, total_loss_label).mean()
        total_loss = cost_components["total_cost"].mean() + 20 * pred_cost_loss

        # Log metrics
        log_metric = {
            "train/goal_loss": cost_components["cost_goal"],
            "train/smooth_loss": cost_components["cost_smooth"],
            "train/colli_loss": cost_components["cost_collide"],
            "train/pred_loss": pred_cost_loss.detach().clone().item(),
            "train/gt_loss": total_loss_label.mean().item(),
            "train/radio_mean": length.detach().clone().mean().item(),
            "train/total_loss": total_loss.detach().clone().item(),
        }
        self.log_metrics(log_metric, step=self.state.global_step)
        # print(log_metric)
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
    all_args = utils.load_config_with_ruamel(
        "src/Policy/Aeroseek/config/nw_config.yaml"
    )
    # all_args.ckpt_path = "results/20250913_100735/checkpoint-11040/model.safetensors"
    all_args.resume_from_checkpoint = "results/20250913_203857/checkpoint-60420"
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
