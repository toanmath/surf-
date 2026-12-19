"""FlexLoRA adapter adapted from Subspace-Tuning/loralib (new rank components keep the model dtype)."""

import math
import re
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer:
    def __init__(self, r: int, lora_alpha: int, lora_dropout: float, merge_weights: bool):
        self.r = r
        self.lora_alpha = lora_alpha
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.merged = False
        self.merge_weights = merge_weights


class SVDLinear(nn.Linear, LoRALayer):
    # SVD-based adaptation implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_E = nn.Parameter(self.weight.new_zeros(r, 1))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.ranknum = nn.Parameter(self.weight.new_zeros(1), requires_grad=False)
            self.ranknum.data.fill_(float(self.r))
            self.scaling = self.lora_alpha if self.lora_alpha > 0 else float(self.r)
            self.weight.requires_grad = False
            self.ranknum.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.zeros_(self.lora_E)
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.normal_(self.lora_B, mean=0.0, std=0.02)

    def train(self, mode: bool = True):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if self.merge_weights and self.merged:
            if self.r > 0:
                self.weight.data -= T(
                    self.lora_B @ (self.lora_A * self.lora_E)
                ) * self.scaling / (self.ranknum + 1e-5)
            self.merged = False

    def eval(self):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        nn.Linear.eval(self)
        if self.merge_weights and not self.merged:
            if self.r > 0:
                self.weight.data += T(
                    self.lora_B @ (self.lora_A * self.lora_E)
                ) * self.scaling / (self.ranknum + 1e-5)
            self.merged = True

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        if self.r > 0 and not self.merged:
            result = F.linear(x, T(self.weight), bias=self.bias)
            if self.r > 0:
                try:
                    result += (
                        self.lora_dropout(x) @ (self.lora_A * (self.lora_E)).T @ self.lora_B.T
                    ) * self.scaling / (self.ranknum + 1e-5)
                except Exception as e:
                    print(e)
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)


class RankAllocator(object):
    def __init__(
        self, model,
        init_warmup: int,
        final_warmup: int,
        mask_interval: int,
        total_step: Optional[int] = None,
        tb_writter=None,
        tb_writter_loginterval=500, k=2, b=4,
        output_dir=None,
        enable_scheduler=False,
    ):
        self.k = k
        self.b = b
        self.initial_b = b
        self.enable_scheduler = enable_scheduler
        self.output_dir = output_dir
        self.initial_warmup = init_warmup
        self.final_warmup = final_warmup
        self.mask_interval = mask_interval
        self.total_step = total_step
        self.model = model
        self.rank_pattern = {}
        self.get_lora_param_name()

        def extract_layer_number(name):
            match = re.search(r'\.layer\.(\d+)\.', name)
            return int(match.group(1)) if match else float('inf')

        self.rank_names = sorted(
            [n for n, _ in model.named_parameters() if "lora_E" in n],
            key=extract_layer_number,
        )

        self.tb_writter = tb_writter
        self.log_interval = tb_writter_loginterval

    def get_lora_param_name(self):
        self.name_set = set()
        self.total_rank = 0
        self.shape_dict = {}
        for n, p in self.model.named_parameters():
            if "lora_A" in n:
                name_mat = n.replace("lora_A", "%s")
                self.name_set.add(name_mat)
                self.total_rank += p.size(0)
                self.shape_dict[n] = p.shape
            if "lora_B" in n:
                self.shape_dict[n] = p.shape
        self.name_set = list(sorted(self.name_set))

    def compute_matrix_importance(self, name: str, E: torch.Tensor) -> float:
        with torch.no_grad():
            p = E ** 2
            p = p / p.sum()
            rank = E.numel()
            entropy = -torch.sum(p * torch.log(p + 1e-8))
            entropy = entropy / math.log(rank)
            return entropy.item()

    def mask_to_target_rank(self, model, curr_rank):
        lora_A_list = []
        lora_B_list = []
        lora_E_list = []
        lora_E_name_map = {}

        for n, p in model.named_parameters():
            if "lora_A" in n:
                lora_A_list.append(p)
            if "lora_B" in n:
                lora_B_list.append(p)
            if "lora_E" in n:
                lora_E_list.append(p)
                lora_E_name_map[p] = n

        importance_matrix_level_all = []
        importance_matrix_level_r_gt_1 = []
        valid_idx_r_gt_1 = []
        valid_idx_all = []

        for idx, (A, B, E) in enumerate(zip(lora_A_list, lora_B_list, lora_E_list)):
            name = lora_E_name_map[E]
            importance = self.compute_matrix_importance(name, E)
            importance_matrix_level_all.append(importance)
            valid_idx_all.append(idx)

            r = E.shape[0]
            if r > 1:
                importance_matrix_level_r_gt_1.append(importance)
                valid_idx_r_gt_1.append(idx)

        # Lowest-importance matrices lose one rank
        importance_tensor_decrease = torch.tensor(importance_matrix_level_r_gt_1)
        decrease_idx = torch.topk(importance_tensor_decrease, self.b, largest=False).indices.tolist()
        decrease_idx = [valid_idx_r_gt_1[i] for i in decrease_idx]

        # Highest-importance matrices gain one rank
        importance_tensor_increase = torch.tensor(importance_matrix_level_all)
        increase_idx = torch.topk(importance_tensor_increase, self.b, largest=True).indices.tolist()
        increase_idx = [valid_idx_all[i] for i in increase_idx]

        for i in decrease_idx:
            A = lora_A_list[i]  # (r, in_dim)
            B = lora_B_list[i]  # (out_dim, r)
            E = lora_E_list[i]  # (r, 1)

            r = E.shape[0]
            if r <= 1:
                continue

            min_energy_idx = int(torch.argmin(E))

            keep_indices = [j for j in range(r) if j != min_energy_idx]
            keep_indices = torch.tensor(keep_indices, dtype=torch.long, device=A.device)

            A_new = torch.nn.Parameter(A[keep_indices])
            B_new = torch.nn.Parameter(B[:, keep_indices])
            E_new = torch.nn.Parameter(E[keep_indices])

            lora_A_list[i] = A_new
            lora_B_list[i] = B_new
            lora_E_list[i] = E_new

            self._replace_param(model, A, A_new)
            self._replace_param(model, B, B_new)
            self._replace_param(model, E, E_new)

        for i in increase_idx:
            A, B, E = lora_A_list[i], lora_B_list[i], lora_E_list[i]
            hdim_a = A.shape[1]
            hdim_b = B.shape[0]
            new_a = torch.randn(1, hdim_a, device=A.device, dtype=A.dtype)
            new_b = torch.randn(hdim_b, 1, device=B.device, dtype=B.dtype)
            new_e = torch.zeros_like(E[0:1])
            A_new = torch.nn.Parameter(torch.cat([A, new_a], dim=0))
            B_new = torch.nn.Parameter(torch.cat([B, new_b], dim=1))
            E_new = torch.nn.Parameter(torch.cat([E, new_e], dim=0))
            lora_A_list[i] = A_new
            lora_B_list[i] = B_new
            lora_E_list[i] = E_new
            self._replace_param(model, A, A_new)
            self._replace_param(model, B, B_new)
            self._replace_param(model, E, E_new)

        for name in self.rank_names:
            param = dict(model.named_parameters())[name]
            self.rank_pattern[name] = param.size(0)

        return True

    def _replace_param(self, model, old_param, new_param):
        for module_name, module in model.named_modules():
            for name, param in module.named_parameters(recurse=False):
                if param is old_param:
                    setattr(module, name, new_param)
                    return

    def update_and_mask(self, model, global_step):
        self.global_step = global_step
        if global_step < self.total_step - self.final_warmup:
            if self.enable_scheduler:
                self._b_scheduler(global_step)
            if global_step > self.initial_warmup and (global_step - self.initial_warmup) % self.mask_interval == 0 and self.b > 0:
                print(f"[Masking] Step={global_step}, b={self.b}")
                return 0, self.mask_to_target_rank(model, 0)
        return 0, None

    def _b_scheduler(self, global_step):
        initial_b = self.initial_b
        final_b = 0
        total_step = self.total_step
        progress = (global_step - self.initial_warmup) / (total_step - self.final_warmup - self.initial_warmup)
        progress = min(max(progress, 0), 1)
        mul_coeff = progress ** 3
        self.b = round(initial_b + (final_b - initial_b) * mul_coeff)

    def get_rank_pattern(self):
        return self.rank_pattern

    def set_total_step(self, total_step):
        self.total_step = total_step
        assert self.total_step > self.initial_warmup + self.final_warmup


def compute_orth_regu(model, regu_weight=0.1):
    # Orthogonality penalty on lora_A / lora_B
    regu_loss, num_param = 0.0, 0
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            para_cov = p @ p.T if "lora_A" in n else p.T @ p
            I = torch.eye(*para_cov.size(), out=torch.empty_like(para_cov))
            I.requires_grad = False
            regu_loss += torch.norm(para_cov - I, p="fro")
            num_param += 1
    return regu_weight * regu_loss / num_param
