import os
import torch
import numpy as np


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

        # === 添加的日志输出 ===
        print(f"==================================================")
        print(f"Experiment initialized with args: {args}")
        print(f"Model: {args.model} | Seq_len: {args.seq_len} | Pred_len: {args.pred_len}")
        print(f"Patch Len: {args.patch_len} | D_model: {args.d_model} | N_layers: {args.e_layers}")
        # ======================

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
