import torch as t

def matrix_dot_vector(a, b) -> t.Tensor:
    """
    Compute the product of matrix `a` and vector `b` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of length m, or tensor(-1) if dimensions mismatch.
    """
    a_t = t.as_tensor(a)
    b_t = t.as_tensor(b)

    if a_t.ndim != 2 or b_t.ndim != 1 or a_t.shape[1] != b_t.shape[0]:
        return t.tensor(-1)
    
    common_type = t.promote_types(a_t.dtype, b_t.dtype)
    a_t = a_t.to(common_type)
    b_t = b_t.to(common_type)

    return a_t @ b_t
