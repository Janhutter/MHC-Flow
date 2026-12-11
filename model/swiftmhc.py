"""MHC-Flow adapter for SwiftMHC's peptide, receptor, and cross-structure stages."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from openfold.model.primitives import Linear
from openfold.model.structure_module import InvariantPointAttention
from openfold.utils.rigid_utils import Rigid, Rotation

from model.confidence_score import Confidence_Score
from swiftmhc.modules.cross_structure_module import CrossStructureModule


class PeptideSelfAttention(nn.Module):
    """SwiftMHC sequence attention with relative positions in logits and values."""

    def __init__(self, channels, hidden, heads, dropout):
        super().__init__()
        self.heads = heads
        self.hidden = hidden
        self.qkv = Linear(channels, 3 * heads * hidden, bias=False)
        self.relative_bias = nn.Embedding(33, heads)
        self.output = Linear(heads * (hidden + 33), channels, init="final")
        self.attention_norm = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels))
        self.transition = nn.Sequential(Linear(channels, 2 * channels, init="relu"), nn.ReLU(),
                                        Linear(2 * channels, channels, init="final"))
        self.transition_norm = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels))

    def forward(self, sequence, relative_positions, mask):
        q, k, v = self.qkv(sequence).unflatten(-1, (self.heads, 3 * self.hidden)).chunk(3, dim=-1)
        bias = self.relative_bias(relative_positions).movedim(-1, 0)
        logits = (torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(self.hidden) + bias) / math.sqrt(2)
        logits = logits.masked_fill(~mask[:, None, None, :], -torch.finfo(logits.dtype).max)
        attention = logits.softmax(dim=-1).to(v.dtype)
        scalar = torch.einsum("bhij,bjhc->bihc", attention, v)
        relative = F.one_hot(relative_positions, num_classes=33).to(attention.dtype)
        position = torch.einsum("bhij,ijc->bihc", attention, relative)
        update = self.output(torch.cat((position.flatten(2), scalar.flatten(2)), dim=-1))
        sequence = self.attention_norm(sequence + update)
        return self.transition_norm(sequence + self.transition(sequence))


class SwiftMHC(nn.Module):
    def __init__(self, num_atoms, num_residues, network_params, use_quat, ba, confidence_score):
        super().__init__()
        self.use_quat = use_quat
        self.rot_dim = 4 if use_quat else 9
        channels = network_params.joint_dim
        hidden = getattr(network_params, "ipa_hidden_dim", 16)
        heads = getattr(network_params, "ipa_heads", 2)
        dropout = getattr(network_params, "dropout", 0.1)
        self.peptide_embedding = Linear(num_atoms, channels)
        self.pocket_embedding = Linear(num_residues, channels)
        self.peptide_layers = nn.ModuleList(PeptideSelfAttention(channels, hidden, heads, dropout) for _ in range(2))
        self.peptide_norm = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels))
        self.pocket_attention = InvariantPointAttention(channels, 1, hidden, heads, 4, 8)
        self.pocket_norm = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels))
        self.structure = CrossStructureModule(channels, hidden, heads, 4, 8, network_params.num_layers,
                                              dropout, use_quat)
        self.affinity = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(channels), Linear(channels, 2 * channels),
                                      nn.ReLU(), Linear(2 * channels, 1)) if ba else None
        self.confidence = Confidence_Score(channels) if confidence_score else None

    def _frames(self, state):
        frame_dim = self.rot_dim + 3
        if self.use_quat:
            return Rigid.from_tensor_7(state[..., :frame_dim], normalize_quats=True)

        # The matrix ODE solvers can supply intermediate matrices off SO(3).
        matrix = state[..., :self.rot_dim].unflatten(-1, (3, 3))
        first = F.normalize(matrix[..., 0], dim=-1)
        third = F.normalize(torch.linalg.cross(first, matrix[..., 1], dim=-1), dim=-1)
        second = torch.linalg.cross(third, first, dim=-1)
        rot = Rotation(rot_mats=torch.stack((first, second, third), dim=-1))
        return Rigid(rot, state[..., self.rot_dim:frame_dim])

    def forward(self, peptide, pocket, t, peptide_idx, angle_mask, peptide_mask, pocket_context):
        batch = t.shape[0]
        peptide = peptide.reshape(batch, -1, peptide.shape[-1])
        pocket = pocket.reshape(batch, -1, pocket.shape[-1])
        frame_dim = self.rot_dim + 3
        geometry_dim = frame_dim + 14
        peptide_frames, pocket_frames = self._frames(peptide), self._frames(pocket)
        peptide_features = peptide[..., geometry_dim:]
        noisy_angles = peptide[..., frame_dim:geometry_dim].unflatten(-1, (7, 2))
        if angle_mask is None:
            angle_mask = torch.ones_like(noisy_angles[..., 0], dtype=torch.bool)
        else:
            angle_mask = angle_mask.reshape(noisy_angles.shape[:-1]).bool()
        noisy_angles = noisy_angles.masked_fill(~angle_mask[..., None], 0).flatten(-2)
        if peptide_mask is None:
            peptide_mask = torch.ones_like(peptide_features[..., 0], dtype=torch.bool)
        else:
            peptide_mask = peptide_mask.reshape(peptide_features.shape[:2]).bool()

        pocket_context = pocket_context or {}
        self_mask = pocket_context.get("self_residues_mask")
        if self_mask is None:
            self_mask = torch.ones_like(pocket[..., 0], dtype=torch.bool)
        else:
            self_mask = self_mask.reshape(pocket.shape[:2]).bool()
        cross_mask = pocket_context.get("cross_residues_mask")
        if cross_mask is None:
            cross_mask = self_mask
        else:
            cross_mask = cross_mask.reshape(pocket.shape[:2]).bool() & self_mask
            cross_mask = torch.where(cross_mask.any(dim=-1, keepdim=True), cross_mask, self_mask)

        pep_state = self.peptide_embedding(peptide_features)
        positions = torch.arange(peptide.shape[1], device=peptide.device)
        relative = (positions[None, :] - positions[:, None]).clamp(-16, 16) + 16
        for layer in self.peptide_layers:
            pep_state = self.peptide_norm(pep_state + layer(pep_state, relative, peptide_mask))

        proximity = pocket_context.get("proximities")
        if proximity is None:
            ca = pocket_frames.get_trans()
            proximity = (1 + torch.cdist(ca, ca)).reciprocal().unsqueeze(-1)
        proximity = proximity.reshape(batch, pocket.shape[1], pocket.shape[1], 1)
        proximity = F.layer_norm(proximity, proximity.shape[1:])
        receptor = self.pocket_embedding(pocket[..., frame_dim:])
        for _ in range(2):
            update = self.pocket_attention(receptor, proximity, pocket_frames, self_mask.to(receptor.dtype))
            receptor = self.pocket_norm(receptor + update)

        frames, angles, refined = self.structure(
            pep_state, receptor, peptide_frames, pocket_frames, noisy_angles, t.reshape(batch, 1, 1),
            peptide_mask, cross_mask,
        )
        rotation = frames.get_rots()
        rot = rotation.get_quats() if self.use_quat else rotation.get_rot_mats().flatten(-2)
        if self.use_quat:
            # Keep the endpoint on the same quaternion hemisphere as the solver input.
            alignment = (rot * peptide_frames.get_rots().get_quats()).sum(dim=-1, keepdim=True)
            rot = torch.where(alignment < 0, -rot, rot)
        angles = angles.masked_fill(~(angle_mask & peptide_mask[..., None])[..., None], 0).flatten(-2)
        endpoint = torch.cat((rot, frames.get_trans(), angles, peptide_features), dim=-1).flatten(0, 1)
        affinity = None
        if self.affinity is not None:
            scores = self.affinity(pep_state + refined).squeeze(-1)
            affinity = scores.masked_fill(~peptide_mask, 0).sum(dim=-1)
        confidence = 0 if self.confidence is None else self.confidence(refined.flatten(0, 1), peptide_idx)
        return endpoint, pocket.flatten(0, 1), confidence, affinity
