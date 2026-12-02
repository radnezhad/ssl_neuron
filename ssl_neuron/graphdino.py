# Attention and Block adapted from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
# DINO adapted from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/dino.py

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any


class GraphAttention(nn.Module):
    """ Implements GraphAttention.

    Graph Attention interpolates global transformer attention
    (all nodes attend to all other nodes based on their
    dot product similarity) and message passing (nodes attend
    to their 1-order neighbour based on dot-product
    attention).

    Attributes:
        dim: Dimensionality of key, query and value vectors.
        num_heads: Number of parallel attention heads.
        bias: If set to `True`, use bias in input projection layers.
          Default is `False`.
        use_exp: If set to `True`, use the exponential of the predicted
          weights to trade-off global and local attention.
    """
    def __init__(self,
                 dim: int,
                 num_heads: int = 8,
                 bias: bool = False,
                 use_exp: bool = True) -> nn.Module:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = dim ** -0.5
        self.use_exp = use_exp

        self.qkv_projection = nn.Linear(dim, dim * num_heads * 3, bias=bias)
        self.proj = nn.Linear(dim * num_heads, dim)
        
        # Weigth to trade of local vs. global attention.
        self.predict_gamma = nn.Linear(dim, 2)
        # Initialize projection such that gamma is close to 1
        # in the beginning of training.
        self.predict_gamma.weight.data.uniform_(0.0, 0.01)

        
    @torch.jit.script
    def fused_mul_add(a, b, c, d):
        return (a * b) + (c * d)

    def forward(self, x, adj):
        B, N, C = x.shape # (batch x num_nodes x feat_dim)
        qkv = self.qkv_projection(x).view(B, N, 3, self.num_heads, self.dim).permute(0, 3, 1, 2, 4)
        query, key, value = qkv.unbind(dim=3) # (batch x num_heads x num_nodes x dim)

        attn = (query @ key.transpose(-2, -1)) * self.scale # (batch x num_heads x num_nodes x num_nodes)

        # Predict trade-off weight per node
        gamma = self.predict_gamma(x)[:, None].repeat(1, self.num_heads, 1, 1)
        if self.use_exp:
            # Parameterize gamma to always be positive
            gamma = torch.exp(gamma)

        adj = adj[:, None].repeat(1, self.num_heads, 1, 1)

        # Compute trade-off between local and global attention.
        attn = self.fused_mul_add(gamma[:, :, :, 0:1], attn, gamma[:, :, :, 1:2], adj)
        
        attn = attn.softmax(dim=-1)

        x = (attn @ value).transpose(1, 2).reshape(B, N, -1) # (batch_size x num_nodes x (num_heads * dim))
        return self.proj(x)
    
    
class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> nn.Module:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
    def forward(self, x):
        return self.net(x)


class AttentionBlock(nn.Module):
    """ Implements an attention block.
    """
    def __init__(self,
                 dim: int,
                 num_heads: int,
                 mlp_ratio: int = 4,
                 bias: bool = False,
                 use_exp: bool = True,
                 norm_layer: Any = nn.LayerNorm) -> nn.Module:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = GraphAttention(dim, num_heads=num_heads, bias=bias, use_exp=use_exp)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim=dim, hidden_dim=dim * mlp_ratio)

    def forward(self, x, a):
        x = self.norm1(x)
        x = self.attn(x, a) + x
        x = self.norm2(x)
        x = self.mlp(x) + x
        return x
    
    
class GraphTransformer(nn.Module):
    def __init__(self,
                 n_nodes: int = 200,
                 dim: int = 32,
                 depth: int = 5,
                 num_heads: int = 8,
                 mlp_ratio: int = 2,
                 feat_dim: int = 8,
                 num_classes: int = 1000,
                 pos_dim: int = 32,
                 proj_dim: int = 128,
                 use_exp: bool = True,
                 ibot_prototypes: int = 0) -> nn.Module:
        super().__init__()

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.cls_pos_embedding = nn.Parameter(torch.randn(1, 1, dim))

        self.blocks = nn.Sequential(*[
            AttentionBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_exp=use_exp)
            for i in range(depth)])

        self.to_pos_embedding = nn.Linear(pos_dim, dim)

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim)
        )

        self.projector = nn.Sequential(
            nn.Linear(dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, num_classes)
        )

        self.to_node_embedding = nn.Sequential(
            nn.Linear(feat_dim, dim * 2),
            nn.ReLU(True),
            nn.Linear(dim * 2, dim)
        )

        # iBOT (only if ibot_prototypes > 0, so models without it keep exactly the original parameters):
        # a learned token that replaces the input of masked nodes, and a node head of its own (own LayerNorm and
        # projector, as DINOv2's separate iBOT head) that maps node tokens to ibot_prototypes prototypes.
        if ibot_prototypes > 0:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.node_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.GELU(),
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, ibot_prototypes)
            )

    def forward(self, node_feat, adj, lapl, mask=None, return_nodes=False):
        B, N, _ = node_feat.shape

        # Compute initial node embedding.
        x = self.to_node_embedding(node_feat)

        # iBOT: masked nodes get the mask token instead of the embedding of their position. Their edges and
        # Laplacian encoding stay, so the model still knows where in the tree the hidden part is.
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)

        # Compute positional encoding
        pos_embedding_token = self.to_pos_embedding(lapl)

        # Add "classification" token
        cls_pos_enc = self.cls_pos_embedding.repeat(B, 1, 1)
        pos_embedding = torch.cat((cls_pos_enc, pos_embedding_token), dim=1)

        cls_tokens = self.cls_token.repeat(B, 1, 1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add classification token entry to adjanceny matrix. 
        adj_cls = torch.zeros(B, N + 1, N + 1, device=node_feat.device)
        # TODO(test if useful)
        adj_cls[:, 0, 0] = 1.
        adj_cls[:, 1:, 1:] = adj

        x += pos_embedding
        for block in self.blocks:
            x = block(x, adj_cls)
        nodes = x[:, 1:]
        x = x[:, 0]
        x = self.mlp_head(x)

        if return_nodes:
            return x, self.projector(x), nodes
        return x, self.projector(x)


class ExponentialMovingAverage():
    """ Exponential moving average.

    Attributes:
        decay: Moving average decay parameter in [0., 1.] (float).
    """
    def __init__(self, decay: float):
        super().__init__()
        self.decay = decay
        assert (decay > 0.) and (decay < 1.), 'Decay must be in [0., 1.]'

    def update_average(
        self,
        previous_state: torch.Tensor,
        update: torch.Tensor,
        decay: float = None,
    ):
        if previous_state is None:
            return update
        if decay is not None:
            return previous_state * decay + (1 - decay) * update
        else:
            return previous_state * self.decay + (1 - self.decay) * update


def update_moving_average(ema_updater, teacher_model, student_model, decay=None):
    for student_params, teacher_params in zip(student_model.parameters(), teacher_model.parameters()):
        teacher_weights, weight_update = teacher_params.data, student_params.data
        teacher_params.data = ema_updater.update_average(teacher_weights, weight_update, decay=decay)


def koleo_loss(x, eps=1e-8):
    """ KoLeo regularizer (Sablayrolles et al. 2019; DINOv2, loss/koleo_loss.py).

    Minus the mean log distance of every L2-normalized embedding to its nearest neighbour in the batch,
    so it pushes embeddings apart and spreads them evenly over the sphere.
    """
    x = F.normalize(x.float(), p=2, dim=-1, eps=eps)
    with torch.no_grad():
        dots = x @ x.t()
        dots.fill_diagonal_(-1.)  # a point is not its own neighbour
        nearest = dots.argmax(dim=1)
    distances = F.pairwise_distance(x, x[nearest], p=2, eps=eps)
    return -torch.log(distances + eps).mean()


class GraphDINO(nn.Module):
    def __init__(
        self,
        transformer: nn.Module,
        num_classes: int = 1000,
        student_temp: float = 0.9,
        teacher_temp: float = 0.06,
        moving_average_decay: float = 0.999,
        center_moving_average_decay: float = 0.9,
        koleo_weight: float = 0.,
        ibot_weight: float = 0.,
    ):
        super().__init__()

        self.student_encoder = transformer
        self.teacher_encoder = copy.deepcopy(self.student_encoder)

        # Weights of teacher model are updated using an exponential moving
        # average of the student model. Thus, disable gradient update.
        for p in self.teacher_encoder.parameters():
            p.requires_grad = False

        self.teacher_ema_updater = ExponentialMovingAverage(moving_average_decay)

        self.register_buffer('teacher_centers', torch.zeros(1, num_classes))
        self.register_buffer('previous_centers',  torch.zeros(1, num_classes))

        self.teacher_centering_ema_updater = ExponentialMovingAverage(center_moving_average_decay)

        self.student_temp = student_temp
        self.teacher_temp = teacher_temp

        # KoLeo regularizer on the student's graph embeddings (DINOv2: weight 0.1). Off if 0.
        self.koleo_weight = koleo_weight

        # iBOT masked-node loss (DINOv2: weight 1.0). Off if 0. Its node logits get their own center.
        self.ibot_weight = ibot_weight
        if ibot_weight > 0:
            n_prototypes = transformer.node_head[-1].out_features
            self.register_buffer('teacher_node_centers', torch.zeros(1, n_prototypes))
            self.register_buffer('previous_node_centers', torch.zeros(1, n_prototypes))

        # Loss terms of the last step, for logging (empty unless an extra loss is on).
        self.last_losses = {}

    def compute_loss(self, teacher_logits, student_logits, eps = 1e-20):
        teacher_logits = teacher_logits.detach()
        student_probs = (student_logits / self.student_temp).softmax(dim = -1)
        teacher_probs = ((teacher_logits - self.teacher_centers) / self.teacher_temp).softmax(dim = -1)
        loss = - (teacher_probs * torch.log(student_probs + eps)).sum(dim = -1).mean()
        return loss

    def compute_ibot_loss(self, teacher_logits, student_logits, mask):
        """ iBOT: cross-entropy between the teacher's and the student's prototype distributions of the masked nodes.

        As in DINOv2: the masked nodes of a cell are averaged, so each masked cell counts equally, and the sum is
        divided by all cells (cells without a mask count as 0).
        """
        teacher_probs = ((teacher_logits.detach() - self.teacher_node_centers) / self.teacher_temp).softmax(dim=-1)
        student_log_probs = (student_logits / self.student_temp).log_softmax(dim=-1)
        loss_per_node = -(teacher_probs * student_log_probs).sum(dim=-1)
        masked_in_cell = mask.sum(dim=1, keepdim=True).expand_as(mask)[mask]
        return (loss_per_node / masked_in_cell).sum() / mask.shape[0]

    def update_moving_average(self, decay=None):
        update_moving_average(self.teacher_ema_updater, self.teacher_encoder, self.student_encoder, decay=decay)

        new_teacher_centers = self.teacher_centering_ema_updater.update_average(self.teacher_centers, self.previous_centers)
        self.teacher_centers.copy_(new_teacher_centers)

        if self.ibot_weight > 0:
            self.teacher_node_centers.copy_(self.teacher_centering_ema_updater.update_average(
                self.teacher_node_centers, self.previous_node_centers))

    def forward(self, node_feat1, node_feat2, adj1, adj2, lapl1, lapl2, mask1=None, mask2=None):
        batch_size = node_feat1.shape[0]

        # Concatenate the two views to compute embeddings as one batch.
        node_feat = torch.cat([node_feat1, node_feat2], dim=0)
        adj = torch.cat([adj1, adj2], dim=0)
        lapl = torch.cat([lapl1, lapl2], dim=0)

        # iBOT: the student sees the masked views (also for the DINO loss, as in DINOv2), the teacher the full ones.
        use_ibot = self.ibot_weight > 0 and mask1 is not None
        if use_ibot:
            mask = torch.cat([mask1, mask2], dim=0).bool()
            student_z, student_proj, student_nodes = self.student_encoder(node_feat, adj, lapl, mask=mask, return_nodes=True)
        else:
            student_z, student_proj = self.student_encoder(node_feat, adj, lapl)
        student_proj1, student_proj2 = torch.split(student_proj, batch_size, dim=0)

        with torch.no_grad():
            if use_ibot:
                _, teacher_proj, teacher_nodes = self.teacher_encoder(node_feat, adj, lapl, return_nodes=True)
            else:
                _, teacher_proj = self.teacher_encoder(node_feat, adj, lapl)
            teacher_proj1, teacher_proj2 = torch.split(teacher_proj, batch_size, dim=0)

        teacher_logits_avg = teacher_proj.mean(dim = 0)
        self.previous_centers.copy_(teacher_logits_avg)

        loss1 = self.compute_loss(teacher_proj1, student_proj2)
        loss2 = self.compute_loss(teacher_proj2, student_proj1)
        loss = (loss1 + loss2) / 2
        losses = {'dino': loss.detach()}

        if self.koleo_weight > 0:
            # On z, the 32-d embedding we evaluate; per view, summed over the two views (DINOv2: per global crop).
            koleo = koleo_loss(student_z[:batch_size]) + koleo_loss(student_z[batch_size:])
            loss = loss + self.koleo_weight * koleo
            losses['koleo'] = koleo.detach()

        if use_ibot and mask.any():
            # Node head on the masked nodes only: the student's (masked input) vs the teacher's (full input).
            student_node_logits = self.student_encoder.node_head(student_nodes[mask])
            with torch.no_grad():
                teacher_node_logits = self.teacher_encoder.node_head(teacher_nodes[mask])
            self.previous_node_centers.copy_(teacher_node_logits.mean(dim=0, keepdim=True))
            ibot = self.compute_ibot_loss(teacher_node_logits, student_node_logits, mask)
            loss = loss + self.ibot_weight * ibot
            losses['ibot'] = ibot.detach()
            losses['masked_fraction'] = mask.float().mean()

        self.last_losses = losses if len(losses) > 1 else {}
        return loss


def create_model(config):
    num_classes = config['model']['num_classes']

    ibot_weight = config['model'].get('ibot_weight', 0.)
    ibot_prototypes = config['model'].get('ibot_num_prototypes', 1024) if ibot_weight > 0 else 0

    # Create encoder.
    transformer = GraphTransformer(n_nodes=config['data']['n_nodes'],
                 dim=config['model']['dim'], 
                 depth=config['model']['depth'], 
                 num_heads=config['model']['n_head'],
                 feat_dim=config['data']['feat_dim'],
                 pos_dim=config['model']['pos_dim'],
                 num_classes=num_classes,
                 ibot_prototypes=ibot_prototypes)

    # Create GraphDINO.
    model = GraphDINO(transformer,
                 num_classes=num_classes, 
                 moving_average_decay=config['model']['move_avg'],
                 center_moving_average_decay=config['model']['center_avg'],
                 teacher_temp=config['model']['teacher_temp'],
                 koleo_weight=config['model'].get('koleo_weight', 0.),
                 ibot_weight=ibot_weight
                )
    
    return model