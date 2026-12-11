import torch
import torch.nn.functional as F
from torch import nn
from torch_scatter import scatter_add, scatter_mean

from openfold.utils.rigid_utils import quat_to_rot
from tools.rigid import Rigid


class AllAtomFlow(nn.Module):
    def _sample_translations(self, molecule, protein_pocket, protein_trans):
        peptide_idx = molecule["idx"]
        pocket_idx = protein_pocket["idx"]
        protein_trans = protein_trans.reshape(-1, 3)
        pocket_center = scatter_mean(protein_trans, pocket_idx, dim=0)
        pocket_mask = protein_pocket.get("cross_residues_mask")
        if pocket_mask is not None:
            weights = pocket_mask.reshape(-1, 1).to(protein_trans)
            counts = scatter_add(weights, pocket_idx, dim=0)
            pocket_sum = scatter_add(protein_trans * weights, pocket_idx, dim=0)
            pocket_center = torch.where(counts > 0, pocket_sum / counts.clamp_min(1), pocket_center)

        noise = torch.randn_like(pocket_center[peptide_idx])
        noise = noise - scatter_mean(noise, peptide_idx, dim=0)[peptide_idx]
        return (noise + pocket_center[peptide_idx]).reshape(*molecule["h"].shape[:-1], 3)

    def _predict_in_peptide_frame(self, peptide, pocket, t, molecule, protein_pocket,
                                  peptide_pos=None, angle_mask=None, mask=None):
        peptide_idx, pocket_idx = molecule["idx"], protein_pocket["idx"]
        if self.com_handling == "no_COM":
            return self.neural_net(peptide, pocket, t, peptide_idx, pocket_idx,
                                   peptide_pos, angle_mask, mask, pocket_context=protein_pocket)

        translation = slice(self.rot_dim, self.rot_dim + self.x_dim)
        peptide = peptide.flatten(0, -2)
        pocket = pocket.flatten(0, -2)
        center = scatter_mean(peptide[:, translation], peptide_idx, dim=0)
        peptide_shift, pocket_shift = center[peptide_idx], center[pocket_idx]
        centered_peptide = peptide.clone()
        centered_pocket = pocket.clone()
        centered_peptide[:, translation] -= peptide_shift
        centered_pocket[:, translation] -= pocket_shift
        pred_peptide, pred_pocket, confidence, affinity = self.neural_net(
            centered_peptide, centered_pocket, t, peptide_idx, pocket_idx,
            peptide_pos, angle_mask, mask, pocket_context=protein_pocket,
        )
        # Express the predicted positions in the caller's frame for losses and integration.
        pred_peptide = pred_peptide.clone()
        pred_pocket = pred_pocket.clone()
        pred_peptide[:, translation] += peptide_shift
        pred_pocket[:, translation] += pocket_shift
        return pred_peptide, pred_pocket, confidence, affinity

    def _score_affinity(self, peptide_pose, pocket, peptide_features, molecule, protein_pocket,
                        peptide_pos, mask):
        frame_dim = self.rot_dim + self.x_dim
        angles = F.normalize(peptide_pose[:, frame_dim:].reshape(-1, 7, 2), dim=-1, eps=1e-6)
        angle_mask = molecule["torsion_angles_mask"]
        angles = angles * angle_mask.reshape(-1, 7, 1)
        peptide = torch.cat((peptide_pose[:, :frame_dim], angles.flatten(1), peptide_features), dim=-1)
        t = peptide.new_ones((molecule["size"].numel(), 1, 1))
        return self._predict_in_peptide_frame(
            peptide, pocket, t, molecule, protein_pocket,
            peptide_pos, angle_mask, mask,
        )[3]

    def _target_pose(self, molecule):
        frames = molecule.get("backbone_rigid_tensor")
        angles = molecule.get("torsion_angles_sin_cos")
        if frames is None or angles is None:
            return None

        rigid = Rigid.from_tensor_4x4(frames.reshape(-1, 4, 4))
        quat, trans = rigid.to_tensor_7().split((4, 3), dim=-1)
        rot = quat if self.rot_dim == 4 else quat_to_rot(quat).flatten(1)
        return torch.cat((rot, trans, angles.reshape(-1, self.angle_dim)), dim=-1)

    def _affinity_loss(self, molecule, prediction, loss_function):
        if prediction is None:
            zero = molecule["x"].new_zeros(())
            return zero, zero

        target = molecule["affinity"].reshape(-1).float()
        prediction = prediction.reshape(-1).float()
        loss = loss_function(prediction, target)
        squared_error = (prediction - target).square()
        mask = molecule.get("ba_mask")
        if mask is not None:
            mask = mask.reshape(-1).bool()
            loss = loss.masked_fill(~mask, 0)
            squared_error = squared_error.masked_fill(~mask, 0)
        return loss, squared_error
