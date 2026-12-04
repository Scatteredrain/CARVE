from __future__ import annotations

from dataclasses import dataclass

from .base import SelectorContext, SelectorOutput
from .carve import CARVEConfig, select_carve


PROJECTOR_TRAINING_FREE_METHODS = {
    "carve",
}


@dataclass(frozen=True)
class ProjectorTrainingFreeConfig:
    method: str
    target_keep_ratio: float
    carve_rho: float = 0.25
    carve_tau: float = 1.0
    carve_L_min: int = 2
    carve_L_max: int = 8
    carve_delta: int = 1
    carve_b1: float = 1.0
    carve_b2: float = 1.0
    carve_b3: float = 0.5
    carve_beta_temp: float = 4.0
    carve_K_min: int = 1
    carve_target_tokens_per_slice: int = 32
    carve_theta_merge: float = 0.1
    carve_gamma_q: float = 0.9
    carve_eta: float = 0.6
    carve_boundary_down: float = 0.3
    carve_nms_r: int = 2
    carve_kappa: int = 2
    carve_weighted_merge: bool = True
    carve_merge_tau: float = 0.1
    carve_zeta: float = 0.0
    carve_use_attention: bool = True
    carve_att_w: float = 1.0
    carve_use_query_guidance: bool = False
    carve_q_pool: str = "topk_mean"
    carve_q_topk: int = 8
    carve_w_qrel: float = 1.0
    carve_w_change: float = 1.0
    carve_window_agg: str = "q90"
    carve_slice_coverage: float = 0.5
    carve_min_skip_ratio: float = 0.0
    carve_use_soft_alloc: bool = False
    carve_soft_rho_min: float = 0.25
    carve_soft_w_change: float = 1.0
    carve_soft_w_res: float = 0.5
    carve_soft_temp: float = 1.0
    carve_soft_coverage: float = 0.5
    carve_soft_res_edge_debias: bool = True


def select_projector_training_free_tokens(
    ctx: SelectorContext,
    config: ProjectorTrainingFreeConfig,
    *,
    tokenizer=None,
    question_text: str = "",
) -> SelectorOutput:
    method = str(config.method).strip().lower()
    if method == "carve":
        return select_carve(
            ctx,
            CARVEConfig(
                rho=float(config.carve_rho),
                tau=float(config.carve_tau),
                L_min=int(config.carve_L_min),
                L_max=int(config.carve_L_max),
                delta=int(config.carve_delta),
                b1=float(config.carve_b1),
                b2=float(config.carve_b2),
                b3=float(config.carve_b3),
                beta_temp=float(config.carve_beta_temp),
                K_min=int(config.carve_K_min),
                target_tokens_per_slice=int(config.carve_target_tokens_per_slice),
                theta_merge=float(config.carve_theta_merge),
                gamma_q=float(config.carve_gamma_q),
                eta=float(config.carve_eta),
                boundary_down=float(config.carve_boundary_down),
                nms_r=int(config.carve_nms_r),
                kappa=int(config.carve_kappa),
                weighted_merge=bool(config.carve_weighted_merge),
                merge_tau=float(config.carve_merge_tau),
                zeta=float(config.carve_zeta),
                use_attention=bool(config.carve_use_attention),
                att_w=float(config.carve_att_w),
                use_query_guidance=bool(config.carve_use_query_guidance),
                q_pool=str(config.carve_q_pool),
                q_topk=int(config.carve_q_topk),
                w_qrel=float(config.carve_w_qrel),
                w_change=float(config.carve_w_change),
                window_agg=str(config.carve_window_agg),
                slice_coverage=float(config.carve_slice_coverage),
                min_skip_ratio=float(config.carve_min_skip_ratio),
                use_soft_alloc=bool(config.carve_use_soft_alloc),
                soft_rho_min=float(config.carve_soft_rho_min),
                soft_w_change=float(config.carve_soft_w_change),
                soft_w_res=float(config.carve_soft_w_res),
                soft_temp=float(config.carve_soft_temp),
                soft_coverage=float(config.carve_soft_coverage),
                soft_res_edge_debias=bool(config.carve_soft_res_edge_debias),
            ),
            question_text=question_text,
        )
    raise ValueError(f"Unsupported projector training-free method: {config.method}")
