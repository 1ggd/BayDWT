import glob
import os.path

import PIL.Image as Image
import numpy as np
import torchvision
import torchvision.transforms as T
from mmengine import ConfigDict
from mmengine.model import BaseModel, ImgDataPreprocessor
from mmseg.models.backbones import SwinTransformer
from torchvision.models.segmentation import fcn_resnet50, deeplabv3_resnet50
import torch.nn.functional as F
from mmseg.structures import SegDataSample
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from base.base import (PatchEmbed, PatchUnEmbed, Mask_Model, HL_Fusion, TllbleConv, BayesianImagingModel,
                   PureTransformerBlock, ChannelAttention, LGHAGate, feature_adain, WaveletShrinkageDenoiser,
                   SegHead)

from base.mutiply import DAF_Neck
import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward, DWTInverse
import random
from safetensors.torch import load_file
from mmengine.logging import MessageHub

random.seed(24)
np.random.seed(24)
torch.manual_seed(24)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
path = r"/public/guanwang/data/OAM-TCD/images/"
img_path = sorted(glob.glob(path + "*.tif"))


class StyleBank:
    """Style bank for sampling diverse style images (OAM-TCD) to enable style perturbation.
    Corresponds to the style encoding bank described in Section 3.2.
    """
    def __init__(self, style_image_paths, img_num=200, img_size=(256, 256)):
        self.style_image_paths = style_image_paths
        self.num_total = len(style_image_paths)
        self.transform = T.Compose([
            T.ToTensor(),
            T.Resize(img_size, antialias=False)
        ])
        self.buffer_size = min(img_num, self.num_total)
        self.img_size = img_size
        self._build_buffer()

    def _build_buffer(self):
        buffer_tensors = []
        init_indices = torch.randperm(self.num_total)[:self.buffer_size]
        for idx in init_indices:
            img = Image.open(self.style_image_paths[idx.item()]).convert('RGB')
            buffer_tensors.append(self.transform(img).unsqueeze(0))
        self.style_buffer_cpu = torch.cat(buffer_tensors, dim=0)

    def refresh(self):
        self._build_buffer()

    def sample(self, images):
        batch_size = images.size(0)
        idx = torch.randint(0, self.buffer_size, (batch_size,))
        return self.style_buffer_cpu[idx].to(images.device)


class WaveletEdgeEnhancer(nn.Module):
    """
    Asymmetric Wavelet Style Enhancement (AWSE) module.
    Corresponds to Section 3.2 in the paper.

    Decomposes features into low-frequency (Y_ll) and high-frequency (Y_lh, Y_h)
    subbands via DWT (Eq. 5). Applies uncertainty-gated AdaIN style perturbation
    only to the low-frequency subband (Eq. 6). Performs non-linear shrinkage on
    high-frequency subbands (Eq. 7) and reconstructs via IDWT (Eq. 8).

    Args:
        input_dim: feature channel dimension
        head_num: number of attention heads (unused, kept for compatibility)
        wavelet_type: wavelet basis, default 'db2' (Daubechies-2)
    """
    def __init__(self, input_dim=8, head_num=4, wavelet_type='db2'):
        super().__init__()
        self.dwt = DWTForward(J=1, mode='periodization', wave=wavelet_type)
        self.idwt = DWTInverse(mode='periodization', wave=wavelet_type)

        self.UP_ll = PatchUnEmbed(out_chans=input_dim, embed_dim=input_dim)
        self.UP_lh = PatchUnEmbed(out_chans=input_dim * 3, embed_dim=input_dim * 3)

        self.cha_tten = ChannelAttention(input_dim)
        self.lg_4 = LGHAGate(input_dim)
        self.lg_2 = LGHAGate(input_dim)
        self.lg_f = LGHAGate(input_dim)
        self.style_bank = None

        self.lh_denoiser = WaveletShrinkageDenoiser(input_dim * 3)
        self.h_denoiser = WaveletShrinkageDenoiser(input_dim * 3)

        self.lh_feature_extractor = nn.Sequential(
            nn.Conv2d(input_dim * 3, input_dim * 3, kernel_size=3, padding=1, groups=input_dim, bias=False),
            nn.BatchNorm2d(input_dim * 3),
            nn.ReLU6()
        )
        self.h_feature_extractor = nn.Sequential(
            nn.Conv2d(input_dim * 3, input_dim * 3, kernel_size=3, padding=1, groups=input_dim, bias=False),
            nn.BatchNorm2d(input_dim * 3),
            nn.ReLU6()
        )

        self.fu = HL_Fusion(dim=input_dim * 3, height=2)
        self.style_proj = nn.Sequential(
            nn.Conv2d(3, input_dim*3, kernel_size=1,),
            nn.Conv2d(input_dim*3, input_dim, kernel_size=1,),
            nn.InstanceNorm2d(input_dim),
            nn.ELU(),
        )
        self.norm = nn.Sequential(
            nn.Conv2d(input_dim, input_dim*3, kernel_size=1,),
            nn.Conv2d(input_dim*3, input_dim, kernel_size=1,),
            nn.InstanceNorm2d(input_dim),
            nn.ELU(),
        )

        for param in self.dwt.parameters():
            param.requires_grad = False
            param.data = param.data.float()
        for param in self.idwt.parameters():
            param.requires_grad = False
            param.data = param.data.float()

    def forward(self, input_tensor, res=None, img_uncertainty=None, model_uncertainty=None):
        if self.training and self.style_bank is None:
            self.style_bank = StyleBank(img_path, 10)

        with torch.cuda.amp.autocast(enabled=False):
            x = input_tensor.float()
            N, C, H, W = x.shape

            if img_uncertainty is None:
                img_uncertainty = torch.zeros((N, 1, H, W), device=x.device, dtype=x.dtype)

            unc_H2 = F.interpolate(
                img_uncertainty.float(),
                size=(H // 2, W // 2),
                mode='bilinear',
                align_corners=True
            ).to(x.device)

            # Eq. (5): DWT decomposition
            pred_Yl, pred_Yh_list = self.dwt(x)
            h = pred_Yh_list[0]

            pred_Yll, pred_Ylh_list = self.dwt(pred_Yl)
            lh = pred_Ylh_list[0]

            processed_Yl = self.UP_ll(pred_Yll) + pred_Yl
            mixed_ll = self.cha_tten(processed_Yl)

            # Eq. (6): uncertainty-gated style perturbation on low-frequency subband
            if self.training and res == 1:
                dynamic_alpha = 0.1 + 0.8 * unc_H2
                if dynamic_alpha.shape[2:] != mixed_ll.shape[2:]:
                    dynamic_alpha = F.interpolate(
                        dynamic_alpha,
                        size=mixed_ll.shape[2:],
                        mode='bilinear',
                        align_corners=False
                    )
                t_ll = self.style_bank.sample(processed_Yl)
                if processed_Yl.shape[2:] != t_ll.shape[2:]:
                    t_ll = F.interpolate(t_ll, size=processed_Yl.shape[2:], mode='bilinear', align_corners=False)
                t_ll = t_ll.to(processed_Yl.device)
                t_ll_feat = self.style_proj(t_ll)
                mixed_ll = feature_adain(mixed_ll, t_ll_feat, alpha=dynamic_alpha.to(device))

            # Eq. (7): non-linear shrinkage on high-frequency subbands
            lh_modified = lh
            lh_modified = self.lg_4(pred_Yll, lh_modified)
            lh_modified = lh_modified.flatten(start_dim=1, end_dim=2)
            lh_features = self.lh_feature_extractor(lh_modified)
            lh_denoised = self.lh_denoiser(lh_features)
            lh_final_aligned = self.UP_lh(lh_denoised)

            h_modified = h
            h_modified = self.lg_2(processed_Yl, h_modified)
            h_modified = h_modified.flatten(start_dim=1, end_dim=2)
            h_features = self.h_feature_extractor(h_modified)
            h_denoised = self.h_denoiser(h_features)

            processed_Yh = [lh_final_aligned, h_denoised]
            cy = self.fu(processed_Yh).view(N, C, 3, H // 2, W // 2)

            low_freq_mask = torch.sigmoid(torch.mean(mixed_ll, dim=1, keepdim=True))
            high_freq_suppression = 1. if res == 0 else (1 - 0.6 * torch.sigmoid(unc_H2)).unsqueeze(2)

            cy_filtered = cy * low_freq_mask.unsqueeze(2) * high_freq_suppression
            cy_filtered = self.lg_f(mixed_ll, cy_filtered)

            # Eq. (8): asymmetric IDWT reconstruction
            out = self.idwt((mixed_ll, [cy_filtered]))
            out = self.norm(out).to(input_tensor.dtype)

        return out


class MTModel(nn.Module):
    """
    Main model containing Swin Transformer backbone, DIBR (BayesianImagingModel),
    AWSE (WaveletEdgeEnhancer), and UTA (PureTransformerBlock).
    """
    def __init__(self, em_channels=256, out_channels=16, num_classes=2, config=None):
        super().__init__()
        self.lambda_rec = 0.1
        self.lambda_z = 1.
        self.em_channels = em_channels

        self.backbone = SwinTransformer(
            embed_dims=96 if config == 'tiny' else 128,
            depths=[2, 2, 6, 2] if config == 'tiny' else [2, 2, 18, 2],
            num_heads=[3, 6, 12, 24] if config == 'tiny' else [4, 8, 16, 32],
            window_size=7 if config == 'tiny' else 12,
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.2,
            out_indices=(0, 1, 2, 3),
            use_abs_pos_embed=False,
            act_cfg=dict(type='GELU'),
            norm_cfg=dict(type='LN'),
            with_cp=True,
            pretrained=None,
            frozen_stages=-1,
            init_cfg=None
        )

        LOCAL_SWIN_PATH = os.path.join('./models/pretrained/',
                                       "swin_tiny_patch4_window7_224_mmseg.pth" if config == 'tiny' else 'swin_base_patch4_window12_384_mmseg.pth')
        checkpoint = torch.load(LOCAL_SWIN_PATH, map_location='cpu', weights_only=True)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        self.backbone.load_state_dict(state_dict, strict=False)
        print(f"Loaded mmseg Swin weights: {LOCAL_SWIN_PATH}")
        self.backbone = self.backbone.to('cuda')
        self.channels = [96, 192, 384, 768] if config == 'tiny' else [128, 256, 512, 1024]

        # DAF: Dynamic Adaptive Fusion
        self.fuse_conv1 = DAF_Neck([self.channels[0], self.channels[1], self.channels[2]], self.em_channels)
        self.fuse_conv2 = DAF_Neck([self.channels[1], self.channels[2], self.channels[3]], self.em_channels)
        self.fuse_conv3 = DAF_Neck([self.channels[0], self.channels[2], self.channels[3]], self.em_channels)

        # DIBR: BayesianImagingModel at each scale (Section 3.1, Eq. 1-4)
        self.BNN1 = BayesianImagingModel(img_channels=self.em_channels*2,
                                         feature_dim=16 if config == 'tiny' else 64,
                                         z_dim=self.em_channels*2)
        self.BNN2 = BayesianImagingModel(img_channels=self.em_channels*2,
                                         feature_dim=16 if config == 'tiny' else 64,
                                         z_dim=self.em_channels*2)
        self.BNN3 = BayesianImagingModel(img_channels=self.em_channels*2,
                                         feature_dim=16 if config == 'tiny' else 64,
                                         z_dim=self.em_channels*2)
        self.BNN4 = BayesianImagingModel(img_channels=self.em_channels*2,
                                         feature_dim=16 if config == 'tiny' else 64,
                                         z_dim=self.em_channels*2)

        # AWSE: WaveletEdgeEnhancer at each scale (Section 3.2, Eq. 5-8)
        self.walend1 = WaveletEdgeEnhancer(input_dim=self.em_channels*2, head_num=4, wavelet_type='db2')
        self.walend2 = WaveletEdgeEnhancer(input_dim=self.em_channels*2, head_num=4, wavelet_type='db2')
        self.walend3 = WaveletEdgeEnhancer(input_dim=self.em_channels*2, head_num=4, wavelet_type='db2')
        self.walend4 = WaveletEdgeEnhancer(input_dim=self.em_channels*2, head_num=4, wavelet_type='db2')

        # UTA: PureTransformerBlock with Top-K sparse attention (Section 3.3, Eq. 9)
        self.layer_1 = PureTransformerBlock(dim=self.channels[0], em_dim=self.em_channels*2, num_heads=4)
        self.layer_2 = PureTransformerBlock(dim=self.channels[1], em_dim=self.em_channels*2, num_heads=4)
        self.layer_3 = PureTransformerBlock(dim=self.channels[2], em_dim=self.em_channels*2, num_heads=4)
        self.layer_4 = PureTransformerBlock(dim=self.channels[3], em_dim=self.em_channels*2, num_heads=4)

        # Decoder
        self.up1 = PatchUnEmbed(out_chans=self.channels[2], embed_dim=self.em_channels*2)
        self.up2 = PatchUnEmbed(out_chans=self.channels[1], embed_dim=self.channels[2]+self.em_channels*2)
        self.up3 = PatchUnEmbed(out_chans=self.channels[0], embed_dim=self.channels[1]+self.em_channels*2)
        self.up4 = PatchUnEmbed(out_chans=64, embed_dim=self.channels[0]+self.em_channels*2)
        self.up5 = PatchUnEmbed(out_chans=out_channels, embed_dim=64)

        self.segmentation_head = SegHead(in_channels=out_channels, num_classes=num_classes)

    def get_uncertainty_variance(self, x, num_samples=10):
        """Estimate epistemic uncertainty via Monte Carlo Dropout.
        Returns predicted mask and variance (uncertainty) over classes.
        """
        was_training = self.segmentation_head.training
        self.segmentation_head.train()
        sum_probs = None
        sum_sq_probs = None
        with torch.no_grad():
            for _ in range(num_samples):
                logits = self.segmentation_head(x)
                probs = torch.softmax(logits, dim=1)
                if sum_probs is None:
                    sum_probs = probs.clone()
                    sum_sq_probs = probs ** 2
                else:
                    sum_probs += probs
                    sum_sq_probs += probs ** 2
        self.segmentation_head.train(was_training)
        mean_probs = sum_probs / num_samples
        mean_sq_probs = sum_sq_probs / num_samples
        variance_all = (mean_sq_probs - (mean_probs ** 2)).clamp(min=0)
        variance = variance_all.mean(dim=1)
        pred_mask = mean_probs.argmax(dim=1)
        return pred_mask, variance

    def forward(self, imgs, res=None):
        features = self.backbone(imgs)
        x1, x2, x3, x4 = features[0], features[1], features[2], features[3]

        x1_f1, x2_f1, x3_f1 = self.fuse_conv1([x1, x2, x3])
        x2_f2, x3_f2, x4_f2 = self.fuse_conv2([x2, x3, x4])
        x1_f3, x3_f3, x4_f3 = self.fuse_conv3([x1, x3, x4])
        x1_ft = torch.cat([x1_f1, x1_f3], dim=1)
        x2_ft = torch.cat([x2_f2, x2_f1], dim=1)
        x3_ft = torch.cat([x3_f3, x3_f1], dim=1)
        x4_ft = torch.cat([x4_f3, x4_f2], dim=1)

        x1_s_b = self.BNN1(x1_ft)
        x2_s_b = self.BNN2(x2_ft)
        x3_s_b = self.BNN3(x3_ft)
        x4_s_b = self.BNN4(x4_ft)

        x4_up_s_b = self.up1(x4_s_b['z_inv'])
        x3_up_s_b = self.up2(torch.cat([x4_up_s_b, x3_s_b['z_inv']], dim=1))
        x2_up_s_b = self.up3(torch.cat([x3_up_s_b, x2_s_b['z_inv']], dim=1))
        x1_up_s_b = self.up4(torch.cat([x2_up_s_b, x1_s_b['z_inv']], dim=1))
        x5_up_s_b = self.up5(x1_up_s_b)
        _, fx_uy = self.get_uncertainty_variance(x5_up_s_b, num_samples=3 if self.training else 10)

        x1_w = self.walend1(x1_s_b['z_inv'], res,
                            x1_s_b['std'] if self.training else torch.zeros_like(x1_s_b['std']))
        x2_w = self.walend2(x2_s_b['z_inv'], res,
                            x2_s_b['std'] if self.training else torch.zeros_like(x2_s_b['std']))
        x3_w = self.walend3(x3_s_b['z_inv'], res,
                            x3_s_b['std'] if self.training else torch.zeros_like(x3_s_b['std']))
        x4_w = self.walend4(x4_s_b['z_inv'], res,
                            x4_s_b['std'] if self.training else torch.zeros_like(x4_s_b['std']))

        x1_w_b = self.BNN1(x1_w)
        x2_w_b = self.BNN2(x2_w)
        x3_w_b = self.BNN3(x3_w)
        x4_w_b = self.BNN4(x4_w)
        x4_up_w_b = self.up1(x4_w_b['z_inv'])
        x3_up_w_b = self.up2(torch.cat([x4_up_w_b, x3_w_b['z_inv']], dim=1))
        x2_up_w_b = self.up3(torch.cat([x3_up_w_b, x2_w_b['z_inv']], dim=1))
        x1_up_w_b = self.up4(torch.cat([x2_up_w_b, x1_w_b['z_inv']], dim=1))
        x5_up_w_b = self.up5(x1_up_w_b)
        _, fx_uy2 = self.get_uncertainty_variance(x5_up_w_b, num_samples=3 if self.training else 10)
        qut_w = torch.sigmoid(1. - (fx_uy * fx_uy2).unsqueeze(dim=1).cuda())

        res_loss, kl_loss = 0., 0.
        if self.training:
            res_loss = ((x1_s_b['x_recon'] + x2_s_b['x_recon'] + x3_s_b['x_recon'] + x4_s_b['x_recon'] +
                         x1_w_b['x_recon'] + x2_w_b['x_recon'] + x3_w_b['x_recon'] + x4_w_b['x_recon']) * self.lambda_rec)
            kl_loss = (x1_s_b['kl_inv'] + x2_s_b['kl_inv'] + x3_s_b['kl_inv'] + x4_s_b['kl_inv'] +
                       x1_w_b['kl_inv'] + x2_w_b['kl_inv'] + x3_w_b['kl_inv'] + x4_w_b['kl_inv'])
            if torch.isnan(res_loss) or torch.isinf(res_loss):
                res_loss = torch.tensor(0.0, device=imgs.device)
                print("Warning: res_loss is nan/inf, skipped")
            if torch.isnan(kl_loss) or torch.isinf(kl_loss):
                kl_loss = torch.tensor(0.0, device=imgs.device)
                print("Warning: kl_loss is nan/inf, skipped")

        # UTA: Top-K sparse attention (Eq. 9)
        x1_nk = self.layer_1(x1_w, x1_w_b['z_inv'], x1_s_b['z_inv'],
                             F.adaptive_max_pool2d(qut_w, x1_w.shape[-2:])) + x1_ft
        x2_nk = self.layer_2(x2_w, x2_w_b['z_inv'], x2_s_b['z_inv'],
                             F.adaptive_max_pool2d(qut_w, x2_w.shape[-2:])) + x2_ft
        x3_nk = self.layer_3(x3_w, x3_w_b['z_inv'], x3_s_b['z_inv'],
                             F.adaptive_max_pool2d(qut_w, x3_w.shape[-2:])) + x3_ft
        x4_nk = self.layer_4(x4_w, x4_w_b['z_inv'], x4_s_b['z_inv'],
                             F.adaptive_max_pool2d(qut_w, x4_w.shape[-2:])) + x4_ft

        x1_up = self.up1(x4_nk)
        x2_up = self.up2(torch.cat([x1_up, x3_nk], dim=1))
        x3_up = self.up3(torch.cat([x2_up, x2_nk], dim=1))
        x4_up = self.up4(torch.cat([x3_up, x1_nk], dim=1))
        x5_up = self.up5(x4_up)
        out = self.segmentation_head(x5_up)

        return {
            'seg_lt': out,
            'kl_loss': kl_loss,
            'res_loss': res_loss,
        }


@MODELS.register_module()
class BayDWT(BaseModel):
    """
    Full BayDWT model for single-source domain generalization (SSDG).
    Combines DIBR, AWSE, and UTA modules.
    Includes 15% random token masking for regularization during training.
    """
    def __init__(self, num_classes, prob_ratio=(0.1, 0.4), win_size=16, dice_smooth=0.1):
        super().__init__(data_preprocessor=ImgDataPreprocessor())
        self.num_classes = num_classes
        self.dice_smooth = dice_smooth
        self.mask_layer = Mask_Model(ratio_range=prob_ratio, win_size=win_size)
        self.mtm = MTModel(em_channels=256, out_channels=64, num_classes=num_classes, config='base')

    def init_weights(self):
        super().init_weights()
        if hasattr(self, 'mtm') and hasattr(self.mtm, 'segmentation_head'):
            for m in self.mtm.segmentation_head.modules():
                if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        print("[BayDWT] init_weights completed.")

    def _get_kl_weight(self):
        """Annealing schedule for KL loss weight (Eq. 10)."""
        if not self.training:
            return 0.01
        try:
            message_hub = MessageHub.get_current_instance()
            epoch = message_hub.get_info('epoch')
        except Exception:
            epoch = 0
        if epoch < 10:
            return 1.0
        elif epoch < 35:
            return 0.1
        else:
            return 0.005

    def _focal_loss(self, pred, target, gamma=2.0, alpha=0.25):
        valid_mask = (target != 255)
        pred_valid = pred.permute(0, 2, 3, 1)[valid_mask]
        target_valid = target[valid_mask]
        if target_valid.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        ce_loss = F.cross_entropy(pred_valid, target_valid, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = alpha * ((1.0 - pt) ** gamma) * ce_loss
        return focal_loss.mean()

    def TotalVariationLoss(self, logits, weight=0.001):
        probs = F.softmax(logits, dim=1)
        tv_h = torch.pow(probs[:, :, 1:, :] - probs[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(probs[:, :, :, 1:] - probs[:, :, :, :-1], 2).sum()
        return weight * (tv_h + tv_w) / logits.size(0)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        imgs = inputs
        apply_mask_prob = 0.15
        mask_2d = 0.
        res = 2

        if self.training:
            if random.random() <= apply_mask_prob:
                res = 0
                masked_imgs, mask_2d = self.mask_layer(imgs)
                imgs = masked_imgs
            elif apply_mask_prob < random.random() <= apply_mask_prob * 3:
                res = 1
        logits = self.mtm(imgs, res)

        if mode == 'loss':
            labels = data_samples["labels"]
            if isinstance(labels, list):
                labels = torch.stack(labels, dim=0)
            labels = labels.long()
            loss_seg = F.cross_entropy(logits['seg_lt'], labels)
            loss_Var = self.TotalVariationLoss(logits['seg_lt'])
            loss_dice = self._dice_loss(logits['seg_lt'], labels)

            mask_inv = 1.0 - mask_2d
            rec_mse = logits["res_loss"]
            loss_rec = (rec_mse * mask_inv).mean() if isinstance(mask_inv, torch.Tensor) else rec_mse.mean()
            kl_weight = self._get_kl_weight()
            loss_kl = kl_weight * logits["kl_loss"]

            return dict(
                loss_seg=loss_seg,
                loss_var=loss_Var,
                loss_dice=loss_dice,
                loss_rec=loss_rec * 0.1,
                loss_kl=loss_kl
            )
        elif mode == 'predict':
            return self.predict(logits['seg_lt'], data_samples)
        elif mode == 'tensor':
            return logits["res_loss"]

    def _dice_loss(self, pred, target):
        pred = F.softmax(pred, dim=1)
        valid_mask = (target != 255).float().unsqueeze(1)
        target_safe = target.clone()
        target_safe[target == 255] = 0
        target_one_hot = F.one_hot(target_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        pred = pred * valid_mask
        target_one_hot = target_one_hot * valid_mask
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        cardinality = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + self.dice_smooth) / (cardinality + self.dice_smooth)
        return 1.0 - dice.mean()

    def predict(self, logit, data_samples):
        seg_preds = logit.argmax(dim=1)
        out_data_samples = []
        batch_size = logit.size(0)
        for i in range(batch_size):
            sample = SegDataSample()
            sample.pred_sem_seg = PixelData(data=seg_preds[i].unsqueeze(0))
            if data_samples is not None and 'labels' in data_samples:
                sample.gt_sem_seg = PixelData(data=data_samples['labels'][i].unsqueeze(0))
            if data_samples is not None and 'img_path' in data_samples:
                sample.set_metainfo(dict(img_path=data_samples['img_path'][i]))
            else:
                sample.set_metainfo(dict(img_path=f'temp_{i}.png'))
            out_data_samples.append(sample)
        return out_data_samples


class MyModel(BaseModel):
    """Baseline model using DeepLabV3 for comparison."""
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = deeplabv3_resnet50(weights=None, num_classes=num_classes)
        self.decoder = nn.Conv2d(8, num_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, imgs, data_samples=None, mode='tensor'):
        x = self.encoder(imgs)['out']
        if mode == 'loss':
            return self.loss(x, data_samples)
        elif mode == 'predict':
            return self.predict(x, data_samples)
        elif mode == 'tensor':
            return x

    def loss(self, logit_seg, data_samples):
        losses = dict()
        labels = data_samples['labels'].long()
        losses['loss_seg'] = F.cross_entropy(logit_seg, labels)
        return losses

    def predict(self, logit, data_samples):
        seg_preds = logit.argmax(dim=1, keepdim=True)
        out_data_samples = []
        for i in range(logit.size(0)):
            sample = SegDataSample()
            sample.pred_sem_seg = PixelData(data=seg_preds[i])
            if data_samples is not None and 'labels' in data_samples:
                gt = data_samples['labels'][i]
                if gt.dim() == 2:
                    gt = gt.unsqueeze(0)
                sample.gt_sem_seg = PixelData(data=gt)
            if data_samples is not None and 'img_path' in data_samples:
                sample.set_metainfo(dict(img_path=data_samples['img_path'][i]))
            else:
                sample.set_metainfo(dict(img_path=f'temp_{i}.png'))
            out_data_samples.append(sample)
        return out_data_samples


if __name__ == '__main__':
    from thop import profile, clever_format
    x_in = torch.randn(size=(1, 3, 256, 256), dtype=torch.float32).to(torch.device('cuda'))
    model = BayDWT(num_classes=2).to(torch.device('cuda'))
    flops, params = profile(model, inputs=(x_in,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")
    y = model(x_in)
    print(y.shape)