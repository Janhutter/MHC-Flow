import torch


def safe_rot_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to quaternions (w, x, y, z) with nonnegative w."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.flatten(-2).unbind(-1)
    w_sq = 1.0 + m00 + m11 + m22
    x_sq = 1.0 + m00 - m11 - m22
    y_sq = 1.0 - m00 + m11 - m22
    z_sq = 1.0 - m00 - m11 + m22

    # These terms are four times the squared components. The largest is at
    # least one, so only take its square root and recover the other components
    # from the off-diagonal entries.
    largest, index = torch.stack((w_sq, x_sq, y_sq, z_sq), dim=-1).max(dim=-1, keepdim=True)
    numerators = torch.stack((
        torch.stack((w_sq, m21 - m12, m02 - m20, m10 - m01), dim=-1),
        torch.stack((m21 - m12, x_sq, m01 + m10, m02 + m20), dim=-1),
        torch.stack((m02 - m20, m01 + m10, y_sq, m12 + m21), dim=-1),
        torch.stack((m10 - m01, m02 + m20, m12 + m21, z_sq), dim=-1),
    ), dim=-2)
    numerator = numerators.gather(-2, index.unsqueeze(-1).expand(*index.shape, 4)).squeeze(-2)
    quat = numerator / (2.0 * largest.clamp_min(1.0).sqrt())
    return torch.where(quat[..., :1] < 0, -quat, quat)


def conjugate_quat(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)

def multiply_quat(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:

    return torch.cat(
        (
            q2[..., :1] * q1[..., 0:1] - q2[..., 1:2] * q1[..., 1:2] - q2[..., 2:3] * q1[..., 2:3] - q2[..., 3:4] * q1[..., 3:4],
            q2[..., :1] * q1[..., 1:2] + q2[..., 1:2] * q1[..., 0:1] - q2[..., 2:3] * q1[..., 3:4] + q2[..., 3:4] * q1[..., 2:3],
            q2[..., :1] * q1[..., 2:3] + q2[..., 1:2] * q1[..., 3:4] + q2[..., 2:3] * q1[..., 0:1] - q2[..., 3:4] * q1[..., 1:2],
            q2[..., :1] * q1[..., 3:4] - q2[..., 1:2] * q1[..., 2:3] + q2[..., 2:3] * q1[..., 1:2] + q2[..., 3:4] * q1[..., 0:1],
        ),
        dim=-1,
    )

def rotate_vec_by_quat(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    r = v.new_zeros(list(v.shape[:-1]) + [4])
    r[..., 1:] = v

    q_conj = conjugate_quat(q)
    r = multiply_quat(multiply_quat(q, r), q_conj)

    return r[..., 1:]
