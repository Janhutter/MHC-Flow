"""
EGNN architecture from Schneuing et al. 2023 & Satorras et al. 2022
Quaternion variant: rot is represented as quaternions (4-dim) instead of rotation matrices (9-dim).
"""

from torch import nn
import torch.nn.functional as F
import torch
import math

from torch.nn.utils.parametrizations import orthogonal

from ReQFlow.so3_utils import rotmat_to_rotvec, rotvec_to_rotmat
from openfold.utils.rigid_utils import quat_to_rot
from tools.quat import safe_rot_to_quat

from model.egnn import _GNN
from model.egnn_all_atom import (
    _AllAtomEGNN,
    _AllAtomBlock,
    _AllAtomUpdate,
    _AllAtomGCL,
    _AllAtomSinusoidsEmbedding,
    coord2cross,
    coord2diff,
    norm_angle,
    rotation_6d_to_matrix,
    unsorted_segment_sum,
)


class GCL(_AllAtomGCL):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=0, nodes_att_dim=0, act_fn=nn.SiLU(), attention=False):
        super().__init__(input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                         edges_in_d, nodes_att_dim, act_fn, attention)


class SinusoidsEmbeddingNew(_AllAtomSinusoidsEmbedding):
    pass


class EquivariantUpdate(_AllAtomUpdate):
    _ba_uses_updated_rotations_and_angles = True

    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0,
                 reflection_equiv=True, variational=True, ba=False):
        super().__init__(hidden_nf, normalization_factor, aggregation_method, edges_in_d,
                         act_fn, tanh, coords_range, reflection_equiv, variational, ba)

    def _rotation_matrix(self, rot):
        return quat_to_rot(rot)

    def _rotation_output(self, rot_mat):
        rot = safe_rot_to_quat(rot_mat)
        return F.normalize(rot, dim=-1, eps=1e-6)


class EquivariantBlock(_AllAtomBlock):
    _gcl_cls = GCL
    _update_cls = EquivariantUpdate

    def __init__(self, hidden_nf, edge_feat_nf=2, device='cpu', act_fn=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=15, norm_constant=1, sin_embedding=None,
                 normalization_factor=100, aggregation_method='sum', reflection_equiv=True, variational=True, ba=False):
        super().__init__(hidden_nf, edge_feat_nf, device, act_fn, n_layers, attention, norm_diff, tanh,
                         coords_range, norm_constant, sin_embedding, normalization_factor,
                         aggregation_method, reflection_equiv, variational, ba)


class EGNN_all_atom(_AllAtomEGNN):
    _block_cls = EquivariantBlock
    _sin_embedding_cls = SinusoidsEmbeddingNew
    _rotation_dim = 4

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=3, attention=False,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=15, norm_constant=1, inv_sublayers=2,
                 sin_embedding=False, normalization_factor=100, aggregation_method='sum', reflection_equiv=True,
                 edge_sin_attr=False, all_atom=False, variational=True, ba=False):
        super().__init__(in_node_nf, in_edge_nf, hidden_nf, device, act_fn, n_layers, attention, norm_diff,
                         out_node_nf, tanh, coords_range, norm_constant, inv_sublayers, sin_embedding,
                         normalization_factor, aggregation_method, reflection_equiv, edge_sin_attr,
                         all_atom, variational, ba)

    def _prepare_rotation(self, rot):
        rot = rot.reshape(-1, 4)
        return F.normalize(rot, dim=-1, eps=1e-6)


class GNN(_GNN):
    _gcl_cls = GCL

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='sum', device='cpu',
                 act_fn=nn.SiLU(), n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None):
        super().__init__(in_node_nf, in_edge_nf, hidden_nf, aggregation_method, device,
                         act_fn, n_layers, attention, normalization_factor, out_node_nf)
