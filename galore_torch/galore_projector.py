import torch
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        import os
        _EXECUTOR = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    return _EXECUTOR


def _compute_svd(matrix: torch.Tensor, rank: int, type: str):
    U, S, Vh = torch.linalg.svd(matrix, full_matrices=False)
    if type == "right":
        return Vh[:rank, :]
    elif type == "left":
        return U[:, :rank]
    elif type == "full":
        return [U[:, :rank], Vh[:rank, :]]
    raise ValueError(f"type should be left, right or full, got {type}")


class GaLoreProjector:
    """Gradient Low-Rank Projector with optional asynchronous SVD offloading.

    When ``svd_offload=True``, SVD is offloaded to CPU and runs asynchronously
    in a background thread pool.  The projection matrix used at update step *t*
    is computed from the gradient at step *t-1*, introducing a one-step staleness
    in exchange for overlapping SVD with GPU forward/backward passes.
    """

    def __init__(self, rank, verbose=False, update_proj_gap=200, scale=1.0,
                 proj_type="std", svd_offload=False):
        self.rank = rank
        self.verbose = verbose
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.proj_type = proj_type
        self.ortho_matrix = None

        self._svd_offload = svd_offload
        self._pending = None

    def project(self, full_rank_grad, iter):
        if self.proj_type == "std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="right")
                low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t().to(full_rank_grad.device))
            else:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="left")
                low_rank_grad = torch.matmul(self.ortho_matrix.t().to(full_rank_grad.device), full_rank_grad)

        elif self.proj_type == "reverse_std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="left")
                low_rank_grad = torch.matmul(self.ortho_matrix.t().to(full_rank_grad.device), full_rank_grad)
            else:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="right")
                low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t().to(full_rank_grad.device))

        elif self.proj_type == "right":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="right")
            low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t().to(full_rank_grad.device))

        elif self.proj_type == "left":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="left")
            low_rank_grad = torch.matmul(self.ortho_matrix.t().to(full_rank_grad.device), full_rank_grad)

        elif self.proj_type == "full":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type="full")
            low_rank_grad = (
                torch.matmul(self.ortho_matrix[0].t().to(full_rank_grad.device), full_rank_grad)
                @ self.ortho_matrix[1].t().to(full_rank_grad.device)
            )
        else:
            raise ValueError(f"Unknown proj_type: {self.proj_type}")

        return low_rank_grad

    def project_back(self, low_rank_grad):
        if self.proj_type == "std":
            if low_rank_grad.shape[0] >= low_rank_grad.shape[1]:
                full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix.to(low_rank_grad.device))
            else:
                full_rank_grad = torch.matmul(self.ortho_matrix.to(low_rank_grad.device), low_rank_grad)

        elif self.proj_type == "reverse_std":
            if low_rank_grad.shape[0] <= low_rank_grad.shape[1]:
                full_rank_grad = torch.matmul(self.ortho_matrix.to(low_rank_grad.device), low_rank_grad)
            else:
                full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix.to(low_rank_grad.device))

        elif self.proj_type == "right":
            full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix.to(low_rank_grad.device))

        elif self.proj_type == "left":
            full_rank_grad = torch.matmul(self.ortho_matrix.to(low_rank_grad.device), low_rank_grad)

        elif self.proj_type == "full":
            full_rank_grad = (
                torch.matmul(self.ortho_matrix[0].to(low_rank_grad.device), low_rank_grad)
                @ self.ortho_matrix[1].to(low_rank_grad.device)
            )
        else:
            raise ValueError(f"Unknown proj_type: {self.proj_type}")

        return full_rank_grad * self.scale

    def get_orthogonal_matrix(self, weights, rank, type):
        if weights.data.dtype != torch.float:
            original_dtype = weights.data.dtype
            matrix = weights.data.float()
        else:
            original_dtype = None
            matrix = weights.data

        if not self._svd_offload:
            result = _compute_svd(matrix, rank, type)
        else:
            result = self._async_svd(matrix, rank, type)

        if original_dtype is not None:
            if type == "full":
                result = [m.to(dtype=original_dtype) for m in result]
            else:
                result = result.to(dtype=original_dtype)
        return result

    def _async_svd(self, matrix, rank, type):
        """Async SVD: overlap CPU SVD with GPU training.

        First call runs synchronously. Subsequent calls collect the previous
        async result and submit a new SVD job to the CPU thread pool, so the
        projection at step t uses SVD computed from the gradient at step t-1.
        """
        executor = _get_executor()

        if self._pending is None:
            result = _compute_svd(matrix, rank, type)
            self._submit_next(executor, matrix, rank, type)
            return result

        prev = self._pending
        if isinstance(prev, Future):
            prev = prev.result()
        result = self._to_device(prev, matrix.device, type)
        self._submit_next(executor, matrix, rank, type)
        return result

    def _submit_next(self, executor, matrix, rank, type):
        matrix_cpu = matrix.detach().cpu().float()
        self._pending = executor.submit(_compute_svd, matrix_cpu, rank, type)

    @staticmethod
    def _to_device(result, device, type):
        if type == "full":
            return [m.to(device=device) for m in result]
        return result.to(device=device)
