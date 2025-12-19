
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class SinusoidalPositionalEncoding2D(nn.Module):
    def __init__(self, num_feats=128):
        super().__init__()
        self.num_feats = num_feats

    def forward(self, x):  # x: (B,C,H,W)
        B, C, H, W = x.shape
        device = x.device
        y_embed = torch.linspace(0, 1, H, device=device).unsqueeze(1).repeat(1, W)
        x_embed = torch.linspace(0, 1, W, device=device).unsqueeze(0).repeat(H, 1)
        dim_t = torch.arange(self.num_feats, device=device)
        dim_t = 10000 ** (2 * (dim_t // 2) / self.num_feats)

        pos_x = x_embed.unsqueeze(-1) / dim_t
        pos_y = y_embed.unsqueeze(-1) / dim_t
        pos_x = torch.stack([pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()], dim=-1).flatten(-2)
        pos_y = torch.stack([pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()], dim=-1).flatten(-2)
        pos = torch.cat([pos_y, pos_x], dim=-1)     # (H,W,2F)
        pos = pos.permute(2, 0, 1).unsqueeze(0).repeat(B, 1, 1, 1)  # (B,2F,H,W)
        return pos
class TransformerEncodeLayer(nn.Module):
    def __init__(self, dim, num_heads=8, expansion=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * expansion)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * expansion), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B,C,H,W)
        B, C, H, W = x.shape
        x_seq = x.flatten(2).permute(0, 2, 1)  # (B,HW,C)
        x_seq = x_seq + self.attn(self.norm1(x_seq), self.norm1(x_seq), self.norm1(x_seq))[0]
        x_seq = x_seq + self.mlp(self.norm2(x_seq))
        x = x_seq.permute(0, 2, 1).reshape(B, C, H, W)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, in_ch, embed_dim=256, num_layers=2, num_heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.proj_in = nn.Conv2d(in_ch, embed_dim, 1)
        self.layers = nn.ModuleList([
            TransformerEncodeLayer(embed_dim, num_heads=num_heads, expansion=mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.proj_out = nn.Conv2d(embed_dim, in_ch, 1)
    def forward(self, x):
        x = self.proj_in(x)
        for blk in self.layers:
            x = blk(x)
        x = self.proj_out(x)
        return x





class LiteDecoderLayer(nn.Module):
    def __init__(self, d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, q, k, v):
        q = q + self.self_attn(self.norm1(q), self.norm1(q), self.norm1(q))[0]
        q = q + self.cross_attn(self.norm2(q), k, v)[0]
        q = q + self.ffn(self.norm3(q))
        return q

class LiteDecoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=2, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            LiteDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        ])

    def forward(self, q, mem):
        k = v = mem
        for layer in self.layers:
            q = layer(q, k, v)
        return q


class DynamicQueryDecoder(nn.Module):
    def __init__(self, feat_ch=256, topk=80, d_model=256, dec_layers=2, nhead=8,
                 delta_scale=0.30, size_init=0.06):
        super().__init__()
        self.topk = topk
        self.num_classes = 2       
        self.delta_scale = float(delta_scale)  
        self.size_init = float(size_init)      

        self.query_proj = nn.Linear(feat_ch + 2, d_model)

        self.mem_in_proj = nn.Conv2d(feat_ch, d_model, 1)
        self.pos2d = SinusoidalPositionalEncoding2D(num_feats=d_model // 2)
        self.mem_proj = nn.Conv2d(d_model, d_model, 1)

        self.decoder = LiteDecoder(d_model=d_model, nhead=nhead, num_layers=dec_layers)

 
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.num_classes)
        )

        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4)
        )
 
        for m in self.box_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
        nn.init.zeros_(self.box_head[-1].bias)

    @staticmethod
    def _topk_indices(hm, k):
        """
        Pool-NMS 选局部峰，再全图 Top-K。
        输入 hm 为 logits 或 prob 均可；若通道>1则取通道最大。
        返回：
          scores: (B,K)
          xs, ys: (B,K)  像素坐标
          H, W   : 特征图高宽
        """

        if hm.dim() == 4:
       
            prob = torch.sigmoid(hm) if hm.dtype.is_floating_point else hm
            if prob.size(1) > 1:
                prob = prob.amax(dim=1)  
            else:
                prob = prob.squeeze(1)   
        else:

            prob = torch.sigmoid(hm) if hm.dtype.is_floating_point else hm

        B, H, W = prob.shape


        pooled = F.max_pool2d(prob.unsqueeze(1), kernel_size=3, stride=1, padding=1)  
        pooled = pooled.squeeze(1)                                                    
        keep = torch.where(prob.eq(pooled), prob, torch.zeros_like(prob))            


        K = min(int(k), H * W)
        scores, idx = keep.view(B, -1).topk(K, dim=1, largest=True, sorted=True)     


        ys = (idx // W).float()  
        xs = (idx %  W).float()  

        return scores, xs, ys, H, W

    @staticmethod
    def _bilinear_sample(feat, xs, ys):
        B, C, H, W = feat.shape
        gx = (xs / (W - 1) - 0.5) * 2
        gy = (ys / (H - 1) - 0.5) * 2
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # (B,1,K,2)
        sampled = F.grid_sample(feat, grid, mode='bilinear', align_corners=True)  # (B,C,1,K)
        return sampled.squeeze(2).transpose(1, 2)  # (B,K,C)

    def forward(self, hm, feat, mems=None):
        B, Cf, H, W = feat.shape
        scores0, xs, ys, H, W = self._topk_indices(hm, self.topk)
        sampled_feat = self._bilinear_sample(feat, xs, ys)


        cx0 = xs / (W - 1)
        cy0 = ys / (H - 1)
        query_pos01 = torch.stack([cx0, cy0], dim=-1)  # (B,K,2)


        xn = cx0 * 2 - 1
        yn = cy0 * 2 - 1
        pos = torch.stack([xn, yn], dim=-1)

        q = torch.cat([sampled_feat, pos], dim=-1)
        q = self.query_proj(q)

        if mems is None:
            mems = [feat]
        mem_list = []
        for m in mems:
            m_proj = self.mem_in_proj(m)
            pm = self.pos2d(m_proj)
            m_d = self.mem_proj(m_proj + pm)
            mem_list.append(m_d.flatten(2).transpose(1, 2))
        mem = torch.cat(mem_list, dim=1)

        q = self.decoder(q, mem)

        cls_logits = self.cls_head(q)           # (B,K,2)


        raw = self.box_head(q)                  # (B,K,4) -> [dx, dy, sw, sh]
        dxy = torch.tanh(raw[..., :2]) * self.delta_scale       # [-delta, +delta]
        log_wh = raw[..., 2:] 
        swh = self.size_init * torch.exp(log_wh)  

        cx = (cx0 + dxy[..., 0]).clamp(0.0, 1.0)
        cy = (cy0 + dxy[..., 1]).clamp(0.0, 1.0)
        w  = swh[..., 0].clamp(1e-4, 1.0)
        h  = swh[..., 1].clamp(1e-4, 1.0)

        box_abs = torch.stack([cx, cy, w, h], dim=-1)

        return box_abs, cls_logits, query_pos01,q



class GliaTransformerCenter_DETRHead(nn.Module):
    def __init__(self, num_classes=1, topk=80,
                 transformer_cfg=None, pretrained_backbone=True):
        super().__init__()
        if transformer_cfg is None:
            transformer_cfg = dict(embed_dim=1024, num_layers=2, num_heads=8, mlp_ratio=4.0, dropout=0.0)


        if pretrained_backbone:
            try:
                backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            except Exception:
                backbone = models.resnet50(pretrained=True)
        else:
            backbone = models.resnet50(weights=None)

        self.enc1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)   # /2, 64
        self.enc2 = nn.Sequential(backbone.maxpool, backbone.layer1)             # /4, 256
        self.enc3 = backbone.layer2                                              # /8, 512
        self.enc4 = backbone.layer3                                              # /16, 1024
        self.enc5 = backbone.layer4                                              # /32, 2048


        self.transformer = TransformerBlock(in_ch=1024,
                                            embed_dim=transformer_cfg['embed_dim'],
                                            num_layers=transformer_cfg['num_layers'],
                                            num_heads=transformer_cfg['num_heads'],
                                            mlp_ratio=transformer_cfg['mlp_ratio'],
                                            dropout=transformer_cfg['dropout'])


        self.fpn5 = nn.Conv2d(2048, 256, 1)
        self.fpn4 = nn.Conv2d(1024, 256, 1)
        self.fpn3 = nn.Conv2d(512, 256, 1)
        self.fpn2 = nn.Conv2d(256, 256, 1)


        self.fpn_conv4 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.fpn_conv3 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.fpn_conv2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        self.heatmap_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, 1)
        )

        if isinstance(self.heatmap_head[-1], nn.Conv2d) and self.heatmap_head[-1].bias is not None:
            nn.init.constant_(self.heatmap_head[-1].bias, -2.19)


        self.query_decoder = DynamicQueryDecoder(
            feat_ch=256, topk=topk, d_model=256, dec_layers=6, nhead=8,
            delta_scale=0.3, size_init=0.08
        )

    def forward(self, x):

        c1 = self.enc1(x)   # /2
        c2 = self.enc2(c1)  # /4
        c3 = self.enc3(c2)  # /8
        c4 = self.enc4(c3)  # /16
        c5 = self.enc5(c4)  # /32


        c4t = self.transformer(c4)


        p5 = F.interpolate(c5, scale_factor=2, mode='bilinear', align_corners=False)      # /16
        p4 = self.fpn_conv4(self.fpn4(c4t) + self.fpn5(p5))                               # /16 -> /8 后续上采样
        p4_up = F.interpolate(p4, scale_factor=2, mode='bilinear', align_corners=False)   # /8
        p3 = self.fpn_conv3(self.fpn3(c3) + p4_up)                                        # /8 -> /4 后续上采样
        p3_up = F.interpolate(p3, scale_factor=2, mode='bilinear', align_corners=False)   # /4
        p2 = self.fpn_conv2(self.fpn2(c2) + p3_up)                                        # /4

        feat = p2  # /4 分辨率特征
        heatmap = self.heatmap_head(feat)


        pred_boxes, pred_scores, query_pos,query_embed = self.query_decoder(heatmap, feat, mems=[feat, p3, p4])

        return {
            "heatmap": heatmap,           # (B,C,H/4,W/4)
            "pred_boxes": pred_boxes,     # (B,K,4)  归一化 [0,1] (cx,cy,w,h)
            "pred_scores": pred_scores,   # (B,K,2) 分类logits
            "query_pos": query_pos,        # (B,K,2)  anchor中心（cx0,cy0）∈[0,1]
            "query_embed": query_embed
        }
