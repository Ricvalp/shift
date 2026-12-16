"""Public numerical controls for both production teachers."""

from dataclasses import asdict, dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class Options:
    endpoint_tol: float = 1e-4
    rtol: float = 1e-5
    atol: float = 1e-7
    max_step: float = 0.05
    min_step: float = 1e-7
    rank_rtol: float = 1e-6
    rank_margin: float = 1.2
    max_condition: float = 1e10
    compatibility_tol: float = 1e-8
    repair_limit: float = 0.02
    repair_scaled_limit: float = 5.0
    repair_path_limit: float = 0.1
    max_retries: int = 12
    max_steps: int = 2048
    max_repairs: int = 8
    max_backtracks: int = 12
    direct_ftol: float = 1e-11
    direct_maxiter: int = 200
    stationarity_tol: float = 1e-5
    active_tol: float = 1e-8
    jac_chunk: int = 32

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not (isfinite(value) and value > 0):
                raise ValueError(f"{key} must be finite and positive")
            if (
                key
                in {
                    "max_retries",
                    "max_steps",
                    "max_repairs",
                    "max_backtracks",
                    "direct_maxiter",
                    "jac_chunk",
                }
                and type(value) is not int
            ):
                raise ValueError(f"{key} must be an integer")
        if not (self.min_step <= self.max_step <= 1):
            raise ValueError("0 < min_step <= max_step <= 1 required")
        if not (1 <= self.rank_margin < 1 / self.rank_rtol):
            raise ValueError("invalid rank ambiguity band")

    def strict(self):
        """Tighten error controls, preserving the scientific rank convention."""
        return replace(
            self,
            rtol=self.rtol / 100,
            atol=self.atol / 100,
            endpoint_tol=self.endpoint_tol / 100,
            max_step=self.max_step / 2,
            compatibility_tol=self.compatibility_tol / 10,
            direct_ftol=self.direct_ftol / 10,
            stationarity_tol=self.stationarity_tol / 10,
            max_steps=4 * self.max_steps,
        )
