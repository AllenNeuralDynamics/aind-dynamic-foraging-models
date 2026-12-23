"""Dynamically generate pydantic models for MMLPF agent parameters.

The MMLPF's free parameters are the VOLATILITIES of the random walk, not the
latents themselves. alpha, beta and phi drift trial to trial; what maximum
marginal likelihood fits is how fast each is allowed to drift. That is the
mapping onto DynamicForagingAgentMLEBase: its "parameters" are our sigmas.

Bounds mirror block_cv.DE_BOUNDS = [(0.001, 0.4)] * 3. Defaults are the
cohort medians from the frozen-beta refit (sigma_alpha 0.321, sigma_phi 0.178);
sigma_beta defaults to its free-fit cohort median 0.251 so the unfrozen model is
the default, and frozen beta is obtained with clamp_params={"sigma_beta": 0.0}.
"""

from typing import Tuple, Type

from pydantic import BaseModel, Field

from .util import create_pydantic_models_dynamic


def generate_pydantic_mmlpf_params(
    freeze_beta: bool = False,
) -> Tuple[Type[BaseModel], Type[BaseModel]]:
    """Dynamically generate Pydantic models for MMLPF agent parameters.

    Parameters
    ----------
    freeze_beta : bool, optional
        If True, sigma_beta is still a field (so set_params and the fitting-result
        dict keep a stable schema) but its fitting bounds collapse to [0, 0].
        Prefer the trainer's `clamp_params={"sigma_beta": 0.0}` where available;
        this flag exists so the frozen model can also be built standalone.
    """
    params_fields = {}
    fitting_bounds = {}

    params_fields["sigma_alpha"] = (
        float,
        Field(
            default=0.321,
            ge=0.0,
            le=0.4,
            description="Random-walk SD of the learning rate, in logit space",
        ),
    )
    fitting_bounds["sigma_alpha"] = (0.001, 0.4)

    params_fields["sigma_beta"] = (
        float,
        Field(
            default=0.0 if freeze_beta else 0.251,
            ge=0.0,
            le=0.4,
            description="Random-walk SD of the inverse temperature, in log space",
        ),
    )
    fitting_bounds["sigma_beta"] = (0.0, 0.0) if freeze_beta else (0.001, 0.4)

    params_fields["sigma_phi"] = (
        float,
        Field(
            default=0.178, ge=0.0, le=0.4, description="Random-walk SD of the perseveration weight"
        ),
    )
    fitting_bounds["sigma_phi"] = (0.001, 0.4)

    return create_pydantic_models_dynamic(params_fields, fitting_bounds)
