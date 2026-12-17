"""
EGNN architecture from Schneuing et al. 2023 & Satorras et al. 2022
"""

from torch import nn
import torch.nn.functional as F
import torch
import math

from torch.nn.utils.parametrizations import orthogonal

from ReQFlow.so3_utils import rotmat_to_rotvec, rotvec_to_rotmat
from model.egnn import (
    _GCL,
    _GNN,
    _SinusoidsEmbeddingNew,
    _CoordinateUpdate,
    _EGNN,
    _EquivariantBlock,
    _centered_cross,
    _coord2diff,
    _reduce_segments,
)


def rotation_6d_to_matrix(d6):
    """
    Converts 6D rotation representation to 3x3 rotation matrix.
    Args:
        d6: Batch of 6D vectors [Batch, 6]
    Returns:
        Batch of rotation matrices [Batch, 3, 3]
    """
    # 1. Split into two 3D vectors
    x_raw = d6[:, 0:3]
    y_raw = d6[:, 3:6]
    
    # 2. Normalize the first vector
    x = F.normalize(x_raw, dim=-1, eps=1e-5)
    
    # 3. Orthogonalize the second vector (Gram-Schmidt)
    # y = y_raw - (x · y_raw) * x
    z = torch.cross(x, y_raw, dim=-1)
    z = F.normalize(z, dim=-1, eps=1e-5)

    # 4. Compute the third vector (Cross product)
    y = torch.cross(z, x, dim=-1)
    
    # 5. Stack to form the 3x3 matrix
    # Reshape vectors to [B, 3, 1] and concatenate
    rot = torch.stack([x, y, z], dim=-1)
    
    return rot


def norm_angle(s):

    # s needs to be change (B, 7, 2)

    norm_denom = torch.sqrt(
        torch.clamp(
            torch.sum(s ** 2, dim=-1, keepdim=True),
            min=1e-2,
        )
    )
    s = s / norm_denom
    return s


class _AllAtomGCL(_GCL):
    @staticmethod
    def _segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method):
        return unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method)


class GCL(_AllAtomGCL):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=0, nodes_att_dim=0, act_fn=nn.SiLU(), attention=False):
        super().__init__(input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                         edges_in_d, nodes_att_dim, act_fn, attention)


class _AllAtomSinusoidsEmbedding(_SinusoidsEmbeddingNew):
    _eps = 1e-5


class SinusoidsEmbeddingNew(_AllAtomSinusoidsEmbedding):
    pass


class _AllAtomUpdate(_CoordinateUpdate):
    _ba_uses_updated_rotations_and_angles = False

    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0,
                 reflection_equiv=True, variational=True, ba=False):
        super().__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        self.reflection_equiv = reflection_equiv
        self.ba = ba
        input_edge = hidden_nf * 2 + edges_in_d
        input_rot = hidden_nf * 2 + 1 + edges_in_d 
        self.variational = variational
        self.angle_dim = 14
        
        self.coord_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, 1, bias=False))

        nn.init.zeros_(self.coord_mlp[-1].weight) 
        
        self.cross_product_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, 1, bias=False)
        ) if not self.reflection_equiv else None
        if self.cross_product_mlp is not None:
            nn.init.zeros_(self.cross_product_mlp[-1].weight)
        
        self.rot_mlp = nn.Sequential(
            nn.Linear(input_rot, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, 3, bias=False)
        )
        nn.init.zeros_(self.rot_mlp[-1].weight) 

        self.angle_mlp = nn.Sequential(
            nn.Linear(input_edge + self.angle_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, self.angle_dim, bias=False)
        )

        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        if self.ba:
            ba_input_dim = input_edge + 18
            self.ba1_mlp = torch.nn.Sequential(
                torch.nn.Linear(ba_input_dim, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 64),
            )
            self.ba2_mlp = torch.nn.Sequential(
                torch.nn.Linear(hidden_nf + 64, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1),
            )
            self.ba_edge_proj = nn.Linear(64, hidden_nf, bias=False)
            nn.init.zeros_(self.ba_edge_proj.weight)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.ba and (prefix + 'ba1_mlp.0.weight') in state_dict:
            checkpoint_weight = state_dict[prefix + 'ba1_mlp.0.weight']
            checkpoint_input_dim = checkpoint_weight.shape[1]
            current_input_dim = self.ba1_mlp[0].in_features
            if checkpoint_input_dim != current_input_dim:
                self.ba1_mlp = torch.nn.Sequential(
                    torch.nn.Linear(checkpoint_input_dim, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 64),
                ).to(checkpoint_weight.device)
            projection_key = prefix + 'ba_edge_proj.weight'
            if projection_key not in state_dict:
                # Older heads used the node features directly.
                state_dict[projection_key] = torch.zeros_like(self.ba_edge_proj.weight)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs
        )

    def _rotation_matrix(self, rot):
        return rot

    def _rotation_output(self, rot_mat):
        return rot_mat

    @staticmethod
    def _relative_rotation(rot, row, col):
        rot_diff = torch.bmm(rot[row].transpose(-2, -1), rot[col])
        rot_diff = rotmat_to_rotvec(rot_diff)
        dist_sq = torch.sum(rot_diff**2, dim=-1, keepdim=True)
        return rot_diff, dist_sq

    def _angle_difference(self, a, row, col):
        a_row = a[row].view(-1, 7, 2)
        a_col = a[col].view(-1, 7, 2)
        sin_diff = a_row[..., 0] * a_col[..., 1] - a_row[..., 1] * a_col[..., 0]
        cos_diff = a_row[..., 1] * a_col[..., 1] + a_row[..., 0] * a_col[..., 0]
        angle_diff = torch.stack([sin_diff, cos_diff], dim=-1).view(-1, self.angle_dim)
        return angle_diff

    def coord_model(self, h, x, edge_index, coord_diff, coord_cross,
                    edge_attr, edge_mask, update_coords_mask=None, mol_dim=None):
        agg = self._coord_aggregation(
            h, edge_index, coord_diff, coord_cross, edge_attr, edge_mask,
            update_coords_mask, x, unsorted_segment_sum,
        )

        agg = torch.clamp(agg, min=-20.0, max=20.0)

        x = x + agg

        return x
    
    def rot_model(self, h, rot, edge_index, coord_diff, coord_cross,
                    edge_attr, edge_mask, update_coords_mask=None,
                    mol_dim=None):

        row, col = edge_index
        rot_mat = self._rotation_matrix(rot)
        rot_diff, dist_sq = self._relative_rotation(rot_mat, row, col)
        input_tensor = torch.cat([h[row], h[col], edge_attr, dist_sq], dim=-1)
        rot_matrix = self.rot_mlp(input_tensor)

        if self.tanh:
            rot_matrix = torch.tanh(rot_matrix) * self.coords_range
        
        trans = rot_diff * rot_matrix

        if edge_mask is not None:
            trans = trans * edge_mask   

        agg = unsorted_segment_sum(trans, row, num_segments=rot.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)
        
        

        if update_coords_mask is not None:
            agg = update_coords_mask * agg

        agg = rotvec_to_rotmat(agg)
        rot_mat = torch.einsum("ijk, ikn -> ijn", rot_mat, agg)
        
        rot_peptide = rot_mat[:mol_dim]
        d6_x = rot_peptide[:, :, 0]
        d6_y = rot_peptide[:, :, 1]
        d6 = torch.cat([d6_x, d6_y], dim=-1)
        rot_peptide = rotation_6d_to_matrix(d6)
        rot_mat = torch.cat([rot_peptide, rot_mat[mol_dim:]], dim=0)

        return self._rotation_output(rot_mat)
    
    def angle_model(self, h, a, edge_index, coord_diff, coord_cross,
                    edge_attr, edge_mask, update_coords_mask=None, angle_mask=None, mol_dim=None):
        row, col = edge_index
        
        angle_diff = self._angle_difference(a, row, col)

        input_tensor = torch.cat([h[row], h[col], edge_attr, angle_diff], dim=1)

        if self.tanh:
            trans = angle_diff * torch.tanh(self.angle_mlp(input_tensor))
        else:
            trans = angle_diff * self.angle_mlp(input_tensor)
        
        if edge_mask is not None:
            trans = trans * edge_mask
        
        agg = unsorted_segment_sum(trans, row, num_segments=a.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)

        if update_coords_mask is not None:
            agg = update_coords_mask * agg

        a_reshaped = a.view(-1, 7, 2)
        agg_reshaped = agg.view(-1, 7, 2)
        sin_a, cos_a = a_reshaped[..., 0], a_reshaped[..., 1]
        sin_agg, cos_agg = agg_reshaped[..., 0], agg_reshaped[..., 1]
        new_sin = sin_a * cos_agg + cos_a * sin_agg
        new_cos = cos_a * cos_agg - sin_a * sin_agg
        a_reshaped = torch.stack([new_sin, new_cos], dim=-1)
        a = a_reshaped.view(-1, self.angle_dim)

        if angle_mask is not None:
            a_mol = a[:mol_dim].reshape(-1, 7, 2)
            a_mol = a_mol * angle_mask.view(-1, 7).unsqueeze(-1)
            a = torch.cat([a_mol.view(-1, self.angle_dim), a[mol_dim:]], dim=0)

        return a

    def ba_model(self, h, a, edge_index, coord_diff, coord_cross,
                    edge_attr, edge_mask, update_coords_mask=None, angle_mask=None, mol_dim=None, mask=None, rot=None):

        row, col = edge_index
        
        rot_mat = self._rotation_matrix(rot)
        _, dist_sq = self._relative_rotation(rot_mat, row, col)

        angle_diff = self._angle_difference(a, row, col)

        # Map each edge direction from global coordinates into the receiving residue's frame.
        local_coord_diff = torch.bmm(rot_mat[row].transpose(-2, -1), coord_diff.unsqueeze(-1)).squeeze(-1)
        edge_inputs = torch.cat([
            h[row], h[col], edge_attr,
            local_coord_diff, dist_sq, angle_diff
        ], dim=1)
        edge_features = self.ba1_mlp(edge_inputs)

        if edge_mask is not None:
            edge_features = edge_features * edge_mask

        agg = unsorted_segment_sum(edge_features, row, num_segments=h.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)

        edge_update = self.ba_edge_proj(F.layer_norm(agg, (agg.shape[-1],)))
        refined = h + edge_update
        combined = torch.cat([refined, agg], dim=1)
        ba = self.ba2_mlp(combined)

        return ba


    def forward(self, h, rot, x, angles, edge_index, coord_diff, coord_cross,
                edge_attr=None, node_mask=None, edge_mask=None,
                update_coords_mask=None, mol_dim=None, angle_mask=None, mask=None):

        angles_orig = angles
        rot_orig = rot

        x = self.coord_model(h, x, edge_index, coord_diff, coord_cross,
                              edge_attr, edge_mask,
                              update_coords_mask=update_coords_mask, mol_dim=mol_dim)
        rot = self.rot_model(h, rot, edge_index, coord_diff, coord_cross,
                            edge_attr, edge_mask, update_coords_mask=update_coords_mask,
                            mol_dim=mol_dim)
        a = self.angle_model(h, angles, edge_index, coord_diff, coord_cross,
                            edge_attr, edge_mask, update_coords_mask=update_coords_mask,
                            angle_mask=angle_mask, mol_dim=mol_dim)
        if self.ba:
            if self._ba_uses_updated_rotations_and_angles:
                ba_angles, ba_rot = a, rot
            else:
                ba_angles, ba_rot = angles_orig, rot_orig
            ba = self.ba_model(h, ba_angles, edge_index, coord_diff, coord_cross,
                                edge_attr, edge_mask, update_coords_mask=update_coords_mask,
                                angle_mask=angle_mask, mol_dim=mol_dim, mask=mask, rot=ba_rot)
        else:
            ba = None

        if node_mask is not None:
            x = x * node_mask
            rot = rot * node_mask
            a = a * node_mask

        return rot, x, a, ba


class EquivariantUpdate(_AllAtomUpdate):
    pass


class _AllAtomBlock(_EquivariantBlock):
    def _coord2diff(self, x, edge_index, norm_constant):
        return coord2diff(x, edge_index, norm_constant)

    def _coord2cross(self, x, edge_index, batch_mask, norm_constant):
        return coord2cross(x, edge_index, batch_mask, norm_constant)

    def __init__(self, hidden_nf, edge_feat_nf=2, device='cpu', act_fn=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=15, norm_constant=1, sin_embedding=None,
                 normalization_factor=100, aggregation_method='sum', reflection_equiv=True, variational=True, ba=False):
        super().__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range)
        self.norm_diff = norm_diff
        self.norm_constant = norm_constant
        self.sin_embedding = sin_embedding
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.reflection_equiv = reflection_equiv
        self.variational = variational
        self.ba = ba

        self._add_gcl_layers(
            n_layers, edge_feat_nf, act_fn, attention, self.normalization_factor, self.aggregation_method,
        )
        self.add_module("gcl_equiv", self._update_cls(hidden_nf, edges_in_d=edge_feat_nf, act_fn=nn.SiLU(), tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method,
                                                       reflection_equiv=self.reflection_equiv,
                                                       variational=self.variational,
                                                       ba=self.ba))
        self.to(self.device)

    def forward(self, h, rot, x, angles, edge_index, node_mask=None, edge_mask=None,
                edge_attr=None, update_coords_mask=None, batch_mask=None, mol_dim=None,
                angle_mask=None, mask=None):

        edge_attr, coord_diff, coord_cross = self._edge_geometry(x, edge_index, edge_attr, batch_mask)
        h = self._run_gcl_layers(h, edge_index, edge_attr, node_mask, edge_mask)
        rot, x, a, ba = self._modules["gcl_equiv"](h, rot, x, angles, edge_index, coord_diff, coord_cross, edge_attr,
                                           node_mask, edge_mask, update_coords_mask=update_coords_mask, mol_dim=mol_dim,
                                           angle_mask=angle_mask, mask=mask)

        if node_mask is not None:
            h = h * node_mask
        return h, rot, x, a, ba


class EquivariantBlock(_AllAtomBlock):
    _gcl_cls = GCL
    _update_cls = EquivariantUpdate


class _AllAtomEGNN(_EGNN):
    _rotation_dim = 9

    def _coord2diff(self, x, edge_index):
        return coord2diff(x, edge_index)

    def _prepare_rotation(self, rot):
        return rot.reshape(-1, 3, 3)

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=3, attention=False,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=15, norm_constant=1, inv_sublayers=2,
                 sin_embedding=False, normalization_factor=100, aggregation_method='sum', reflection_equiv=True, edge_sin_attr=False, all_atom=False, variational=True, ba=False):
        super().__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range/n_layers)
        self.norm_diff = norm_diff
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.reflection_equiv = reflection_equiv
        # self.edge_sin_attr = edge_sin_attr
        self.all_atom = all_atom
        self.variational = variational
        self.ba = ba

        self._init_layers(
            in_node_nf, in_edge_nf, out_node_nf, device, act_fn, n_layers, attention,
            norm_diff, tanh, coords_range, norm_constant, inv_sublayers, sin_embedding,
            variational=self.variational, final_block_kwargs={"ba": self.ba},
        )

    def legacy_affinity_prefixes(self, prefix):
        if not self.ba:
            return ()
        return tuple(f"{prefix}e_block_{i}.gcl_equiv.ba{head}_mlp."
                     for i in range(self.n_layers - 1) for head in (1, 2))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        legacy_prefixes = self.legacy_affinity_prefixes(prefix)
        if legacy_prefixes:
            for name in tuple(state_dict):
                if name.startswith(legacy_prefixes):
                    del state_dict[name]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None, update_coords_mask=None,
                batch_mask=None, edge_attr=None, rot=None, angles=None, mol_dim=None, angle_mask=None, mask=None):
        
        rot = self._prepare_rotation(rot)

        h, edge_feat = self._embed_inputs(h, x, edge_index, edge_attr)

        for i in range(0, self.n_layers):
            h, rot, x, angles, ba = self._modules["e_block_%d" % i](
                h, rot, x, angles, edge_index, node_mask=node_mask, edge_mask=edge_mask,
                edge_attr=edge_feat, update_coords_mask=update_coords_mask,
                batch_mask=batch_mask, mol_dim=mol_dim, angle_mask=angle_mask, mask=mask)

        h_out = self._embed_output(h, node_mask)

        rot = rot.view(-1, self._rotation_dim)

        return h_out, x, h, rot, angles, ba


class EGNN_all_atom(_AllAtomEGNN):
    _block_cls = EquivariantBlock
    _sin_embedding_cls = SinusoidsEmbeddingNew


class GNN(_GNN):
    _gcl_cls = GCL

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='sum', device='cpu',
                 act_fn=nn.SiLU(), n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None):
        super().__init__(in_node_nf, in_edge_nf, hidden_nf, aggregation_method, device,
                         act_fn, n_layers, attention, normalization_factor, out_node_nf)


def coord2diff(x, edge_index, norm_constant=1):
    return _coord2diff(x, edge_index, norm_constant, eps=1e-5)


def coord2cross(x, edge_index, batch_mask, norm_constant=1):
    cross = _centered_cross(x, edge_index, batch_mask, unsorted_segment_sum)
    norm = torch.sqrt(torch.sum(cross**2, dim=1, keepdim=True) + 1e-5)
    cross = cross / (norm + norm_constant)
    if torch.any(norm < 1e-6):
        print("Warning: Zero cross product detected in coord2cross. Check for collinear points.")
    return cross


def unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method: str):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
        Normalization: 'sum' or 'mean'.
    """
    result_shape = (num_segments,) + data.shape[1:]
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    
    if len(data.shape) == 2:
        segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    else:
        segment_ids = segment_ids.unsqueeze(-1).unsqueeze(-1).expand(-1, data.size(1), data.size(2))
    return _reduce_segments(data, segment_ids, result, normalization_factor, aggregation_method)
