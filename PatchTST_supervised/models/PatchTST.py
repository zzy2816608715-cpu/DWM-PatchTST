import torch
import torch.nn as nn
from layers.PatchTST_backbone import PatchTST_backbone
from layers.PatchTST_layers import series_decomp

class Model(nn.Module):
    """
    PatchTST
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.decomposition = getattr(configs, 'decomposition', False)

        # The **vars(configs) is the key. 
        # It automatically passes all arguments from run_longExp.py to the backbone.
        if self.decomposition:
            self.decompsition_layer = series_decomp(configs.kernel_size)
            self.model_trend = PatchTST_backbone(c_in=self.enc_in, context_window=self.seq_len,
                                                 target_window=self.pred_len, **vars(configs))
            self.model_res = PatchTST_backbone(c_in=self.enc_in, context_window=self.seq_len,
                                               target_window=self.pred_len, **vars(configs))
        else:
            self.model = PatchTST_backbone(c_in=self.enc_in, context_window=self.seq_len,
                                           target_window=self.pred_len, **vars(configs))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [Batch, Input length, Channel]
        
        if self.decomposition:
            res_init, trend_init = self.decompsition_layer(x_enc)
            # Pass tensors directly without permutation, the backbone will handle it.
            res = self.model_trend(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
        else:
            # Pass the tensor directly. The backbone expects [Batch, Input length, Channel].
            x = self.model(x_enc) 

        # The output from the backbone is already in the correct shape.
        return x[:, -self.pred_len:, :]