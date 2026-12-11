"""Frame refinement following SwiftMHC's CrossStructureModule (Apache-2.0).

https://github.com/X-lab-3D/swiftmhc-inference/blob/main/swiftmhc/modules/cross_structure_module.py
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from openfold.model.primitives import Linear, ipa_point_weights_init_
from openfold.model.structure_module import AngleResnet, BackboneUpdate, StructureModuleTransition
from openfold.utils.rigid_utils import Rigid


class CrossInvariantPointAttention(nn.Module):
    """Peptide queries attend to receptor scalars and points in residue frames."""

    def __init__(self, channels, hidden, heads, query_points, value_points):
        super().__init__()
        self.heads = heads
        self.hidden = hidden
        self.query_points = query_points
        self.value_points = value_points
        self.query = Linear(channels, heads * hidden, bias=False)
        self.key_value = Linear(channels, 2 * heads * hidden, bias=False)
        self.query_xyz = Linear(channels, 3 * heads * query_points, bias=False)
        self.key_value_xyz = Linear(channels, 3 * heads * (query_points + value_points), bias=False)
        self.point_weight = nn.Parameter(torch.zeros(heads))
        ipa_point_weights_init_(self.point_weight)
        self.output = Linear(heads * (hidden + 4 * value_points), channels, init="final")

    def forward(self, peptide, pocket, peptide_frames, pocket_frames, pocket_mask):
        q = self.query(peptide).unflatten(-1, (self.heads, self.hidden))
        k, v = self.key_value(pocket).unflatten(-1, (self.heads, 2 * self.hidden)).chunk(2, dim=-1)
        q_xyz = self.query_xyz(peptide).unflatten(-1, (3, self.heads, self.query_points)).movedim(-3, -1)
        kv_xyz = self.key_value_xyz(pocket).unflatten(
            -1, (3, self.heads, self.query_points + self.value_points)
        ).movedim(-3, -1)
        q_xyz = peptide_frames[..., None, None].apply(q_xyz)
        k_xyz, v_xyz = pocket_frames[..., None, None].apply(kv_xyz).split(
            (self.query_points, self.value_points), dim=-2
        )

        scalar_logits = torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(self.hidden)
        distance_sq = (q_xyz[:, :, None] - k_xyz[:, None, :]).square().sum(dim=(-1, -2))
        point_logits = distance_sq.movedim(-1, 1) * F.softplus(self.point_weight)[None, :, None, None]
        logits = (scalar_logits - point_logits / math.sqrt(18 * self.query_points)) / math.sqrt(2)
        masked = ~pocket_mask[:, None, None, :]
        attention = logits.masked_fill(masked, -torch.finfo(logits.dtype).max).softmax(dim=-1)
        attention = attention.masked_fill(masked, 0)

        values = torch.einsum("bhij,bjhc->bihc", attention.to(v.dtype), v)
        # Average offsets to keep the value calculation independent of the global origin.
        offsets = v_xyz[:, None] - peptide_frames.get_trans()[:, :, None, None, None, :]
        points = torch.einsum("bhij,bijhpc->bihpc", attention.to(offsets.dtype), offsets)
        points = peptide_frames.get_rots()[..., None, None].invert_apply(points)
        lengths = (points.square().sum(dim=-1) + 1e-8).sqrt()
        features = torch.cat((values.flatten(2), points.flatten(2), lengths.flatten(2)), dim=-1)
        return self.output(features.to(peptide.dtype))


class CrossStructureModule(nn.Module):
    def __init__(self, channels, hidden, heads, query_points, value_points, blocks, dropout, use_quat):
        super().__init__()
        self.blocks = blocks
        self.use_quat = use_quat
        self.translation_scale = 10.0
        self.peptide_norm = nn.LayerNorm(channels)
        self.pocket_norm = nn.LayerNorm(channels)
        self.peptide_input = Linear(channels, channels)
        self.pocket_input = Linear(channels, channels)
        self.condition = Linear(15, channels)
        self.cross_attention = CrossInvariantPointAttention(channels, hidden, heads, query_points, value_points)
        self.attention_norm = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels))
        self.transition = StructureModuleTransition(channels, num_layers=1, dropout_rate=dropout)
        self.update_frames = BackboneUpdate(channels)
        self.predict_angles = AngleResnet(channels, 2 * channels, no_blocks=2, no_angles=7, epsilon=1e-12)
        with torch.no_grad():
            self.predict_angles.linear_out.bias.reshape(7, 2)[:, 1].fill_(1e-2)

    def forward(self, peptide, pocket, peptide_frames, pocket_frames, noisy_torsions, t, peptide_mask, pocket_mask):
        condition = torch.cat((noisy_torsions, t.expand(-1, peptide.shape[1], -1)), dim=-1)
        initial = self.peptide_norm(peptide) + self.condition(condition)
        peptide = self.peptide_input(initial)
        pocket = self.pocket_input(self.pocket_norm(pocket))
        peptide_frames = peptide_frames.scale_translation(1 / self.translation_scale)
        pocket_frames = pocket_frames.scale_translation(1 / self.translation_scale)

        for _ in range(self.blocks):
            update = self.cross_attention(peptide, pocket, peptide_frames, pocket_frames, pocket_mask)
            peptide = self.transition(self.attention_norm(peptide + update))
            frame_update = self.update_frames(peptide).masked_fill(~peptide_mask[..., None], 0)
            if self.use_quat:
                peptide_frames = peptide_frames.compose_q_update_vec(frame_update)
            else:
                update_quat = F.pad(frame_update[..., :3], (1, 0), value=1)
                local_update = Rigid.from_tensor_7(torch.cat((update_quat, frame_update[..., 3:]), dim=-1),
                                                   normalize_quats=True)
                peptide_frames = peptide_frames.compose(local_update)

        _, angles = self.predict_angles(peptide, initial)
        return peptide_frames.scale_translation(self.translation_scale), angles, peptide
