"""Maximum-marginal-likelihood particle filter (MMLPF) as a generative-model agent.

WHAT THIS IS
------------
A wrapper that exposes the MMLPF -- a particle filter over drifting alpha, beta
and phi -- through the `DynamicForagingAgentMLEBase` interface, so the BFM
wrapper can score it alongside the other foragers:

    agent = ForagerMMLPF(num_particles=1500, seed=42)
    agent.fit(choice_sessions, reward_sessions, DE_kwargs=...)
    agent.set_params(**fitted)
    choice_prob = agent.perform_closed_loop_multi_session(choices, rewards)

HOW IT MAPS ONTO THE BASE CLASS
-------------------------------
The base class is written for point-parameter agents: a fixed parameter vector,
per-trial `act` / `learn`, differential evolution over those parameters. The
MMLPF's latents DRIFT, and what DE fits is the volatility of that drift. The
mapping is therefore:

    base-class "parameters"  ->  sigma_alpha, sigma_beta, sigma_phi
    base-class latent state  ->  the particle cloud P (reset per session)
    act()                    ->  posterior-mean P(right) from the current cloud
    learn()                  ->  reweight by the observed choice, resample,
                                 then apply the Q update inside every particle

Each particle carries [Q_left, Q_right, logit(alpha), log(beta), phi], the same
five-column layout as `block_cv.mmlpf_masked`, with the same priors and clips so
that this class and the existing research code agree trial for trial.

TWO THINGS TO KNOW BEFORE TRUSTING A NUMBER FROM THIS
-----------------------------------------------------
1. **The likelihood is Monte Carlo.** Two runs with different seeds give
   slightly different choice probabilities. `_cost_func_for_DE` builds a fresh
   agent for every evaluation from `agent_kwargs` alone, and an agent built
   without a seed draws fresh randomness, which makes the DE objective noisy
   (about 1 nat of spread at identical parameters on a 300-trial session).
   The constructor therefore stores `seed` in `agent_kwargs`, so every
   evaluation replays the same random stream and DE sees a deterministic
   surface. Pass the seed as a constructor argument (or inside `agent_kwargs`
   when going through a trainer), never only as a bare `**kwargs` entry.
2. **Particle count is a speed/accuracy knob, not a free parameter.** The
   research code uses 300 particles during the volatility search and 1500 for
   the scored pass. Scoring at 300 will be biased relative to published numbers.

EQUIVALENCE CHECK AGAINST THE RESEARCH CODE (run before reporting anything)
---------------------------------------------------------------------------
`block_cv.mmlpf_masked` draws from the global `np.random` stream while this
class draws from `self.rng`, so the two follow different Monte Carlo paths and
agree statistically, not bit for bit. Compare them at matched volatilities and
particle count:

    from block_cv import mmlpf_masked
    out = mmlpf_masked(sa, sb, sp, ch, rw, np.ones(len(ch), bool),
                       num_particles=1500, seed=0, collect=True)
    agent = ForagerMMLPF(num_particles=1500, seed=0,
                         params=dict(sigma_alpha=sa, sigma_beta=sb, sigma_phi=sp))
    agent.perform_closed_loop(ch, rw)
    r = np.corrcoef(agent.choice_prob[1], out["p_right"])[0, 1]
    mad = np.abs(agent.choice_prob[1] - out["p_right"]).mean()
    # On a 400-trial synthetic session: r = 0.9999, mean |diff| = 0.003,
    # 0.1333 vs 0.1332 bits/trial.

If they disagree by more than Monte Carlo noise, the wrapper would be scoring a
model that is not the one in the MMLPF results.
"""

from typing import Literal, Optional

import numpy as np
from scipy.special import expit

from .base import DynamicForagingAgentMLEBase
from .params.forager_mmlpf_params import generate_pydantic_mmlpf_params

# -- Priors and clips, kept identical to block_cv.py (PARAM_VERSION 3) --
ALPHA_PRIOR_LOGIT = (-0.847, 0.65)  # logit(0.30), sd spanning ~0.14-0.53
LOG_BETA_PRIOR = (np.log(15.0), 0.5)
PHI_PRIOR_SD = 0.5
LOG_BETA_LO, LOG_BETA_HI = np.log(0.01), np.log(100.0)

# Column layout of the particle matrix
_Q_L, _Q_R, _A, _B, _P = 0, 1, 2, 3, 4


class ForagerMMLPF(DynamicForagingAgentMLEBase):
    """Particle filter over drifting learning rate, inverse temperature and
    perseveration; the fitted parameters are the volatilities of that drift."""

    def __init__(
        self,
        num_particles: int = 1500,
        phi_prior: Literal["zero", "auto"] = "zero",
        freeze_beta: bool = False,
        resample: Literal["systematic", "multinomial"] = "systematic",
        seed: Optional[int] = 42,
        params: dict = {},
        **kwargs,
    ):
        """Init

        Parameters
        ----------
        num_particles : int, optional
            Particles carried per trial, by default 1500 (the scored-pass value
            in the research code; the volatility search there uses 300).
        phi_prior : {"zero", "auto"}, optional
            Prior mean for phi. "zero" is the published behaviour: particles
            start at no stickiness and must climb, which is why summaries
            exclude the first ~200 trials as burn-in. "auto" is reserved for a
            data-derived prior and is not implemented in this class yet.
        freeze_beta : bool, optional
            Collapse sigma_beta's fitting bounds to [0, 0]. Equivalent to the
            trainer's clamp_params={"sigma_beta": 0.0}; provided so the frozen
            model can be built standalone.
        resample : {"systematic", "multinomial"}, optional
            Resampling scheme, by default "systematic".
        seed : int or None, optional
            Seed of the particle filter's random stream, by default 42. It is
            stored in agent_kwargs so that every agent the optimizer rebuilds
            replays the same stream (see the module docstring). None gives fresh
            randomness on every construction, which makes fitting noisy.
        params : dict, optional
            Initial volatilities, e.g. dict(sigma_alpha=0.321, sigma_phi=0.178).
        """
        if phi_prior != "zero":
            raise NotImplementedError(
                f"phi_prior={phi_prior!r} is not implemented; use phi_prior='zero'."
            )
        self.agent_kwargs = dict(
            num_particles=num_particles,
            phi_prior=phi_prior,
            freeze_beta=freeze_beta,
            resample=resample,
            seed=seed,
        )
        super().__init__(agent_kwargs=self.agent_kwargs, params=params, seed=seed, **kwargs)

    # ---------------------------------------------------------------- params
    def _get_params_model(self, agent_kwargs):
        """Pydantic models for the volatilities and their fitting bounds."""
        return generate_pydantic_mmlpf_params(freeze_beta=agent_kwargs["freeze_beta"])

    def get_agent_alias(self):
        """Get the agent alias"""
        return "MMLPF" + ("_frozenBeta" if self.agent_kwargs["freeze_beta"] else "")

    # ----------------------------------------------------------------- state
    def _reset(self):
        """Reset the agent and draw a fresh particle cloud from the priors."""
        super()._reset()
        n = self.agent_kwargs["num_particles"]

        self._P = np.zeros((n, 5))
        self._P[:, _Q_L] = self.rng.uniform(0, 1, n)
        self._P[:, _Q_R] = self.rng.uniform(0, 1, n)
        self._P[:, _A] = self.rng.normal(*ALPHA_PRIOR_LOGIT, n)
        self._P[:, _B] = self.rng.normal(*LOG_BETA_PRIOR, n)
        self._P[:, _P] = self.rng.normal(0.0, PHI_PRIOR_SD, n)

        self._prev = 0.0  # +1 after a right choice, -1 after a left choice

        # Posterior means, recorded for get_latent_variables(). n_trials + 1 so
        # the update after the last trial is visible, matching ForagerQLearning.
        self._latent = {
            k: np.full(self.n_trials + 1, np.nan)
            for k in ("alpha", "beta", "phi", "q_left", "q_right", "rpe")
        }

    # ------------------------------------------------------------------- act
    def act(self, _):
        """One-step-ahead choice probability from the current particle cloud.

        Diffusion happens here, before the prediction, so the probability
        returned for trial t already reflects the walk into trial t -- the same
        order as the loop in block_cv.mmlpf_masked.
        """
        n = self.agent_kwargs["num_particles"]
        p = self.params

        # -- Random walk --
        self._P[:, _A] += self.rng.normal(0, p.sigma_alpha, n)
        self._P[:, _B] += self.rng.normal(0, p.sigma_beta, n)
        self._P[:, _P] += self.rng.normal(0, p.sigma_phi, n)

        # Clip the STATE, not the value: a state left free to wander past the
        # boundary takes many steps to return, which creates a pile-up there.
        self._P[:, _B] = np.clip(self._P[:, _B], LOG_BETA_LO, LOG_BETA_HI)

        alpha = expit(self._P[:, _A])
        beta = np.exp(self._P[:, _B])
        phi = self._P[:, _P]
        q_l, q_r = self._P[:, _Q_L], self._P[:, _Q_R]

        z = beta * (q_r - q_l) + phi * self._prev
        pr_right = expit(np.clip(z, -50, 50))

        # Record posterior means for this trial
        if self.trial <= self.n_trials:
            self._latent["alpha"][self.trial] = alpha.mean()
            self._latent["beta"][self.trial] = beta.mean()
            self._latent["phi"][self.trial] = phi.mean()
            self._latent["q_left"][self.trial] = q_l.mean()
            self._latent["q_right"][self.trial] = q_r.mean()

        self._p_right_particles = pr_right  # handed to learn() for reweighting
        p_right = float(pr_right.mean())
        choice_prob = np.array([1.0 - p_right, p_right])

        # The base class ignores the sampled action under closed loop (history
        # is clamped), but perform() against a task needs a real draw.
        choice = int(self.rng.random() < p_right)
        return choice, choice_prob

    # ----------------------------------------------------------------- learn
    def learn(self, _observation, choice, reward, _next_observation, _done):
        """Reweight particles by the observed choice, resample, then update Q.

        Note self.trial has already been incremented by the base class, so the
        trial just observed is self.trial - 1.
        """
        n = self.agent_kwargs["num_particles"]
        pr_right = self._p_right_particles
        p_obs = pr_right if choice == 1 else (1.0 - pr_right)

        # -- Weight and resample --
        total = float(np.sum(p_obs))
        if total < 1e-20:
            w = np.full(n, 1.0 / n)
        else:
            w = p_obs / total
        self._P = self._P[self._resample_idx(w, n)].copy()

        # -- Q update inside every particle, with that particle's own alpha --
        alpha = expit(self._P[:, _A])
        col = _Q_R if choice == 1 else _Q_L
        rpe = reward - self._P[:, col]
        self._P[:, col] += alpha * rpe
        self._prev = 1.0 if choice == 1 else -1.0

        if self.trial - 1 < len(self._latent["rpe"]):
            self._latent["rpe"][self.trial - 1] = float(rpe.mean())

    def _resample_idx(self, weights, n):
        """Systematic or multinomial resampling indices."""
        if self.agent_kwargs["resample"] == "multinomial":
            return self.rng.choice(n, size=n, p=weights)
        positions = (self.rng.random() + np.arange(n)) / n
        return np.searchsorted(np.cumsum(weights), positions).clip(0, n - 1)

    # --------------------------------------------------------------- latents
    def get_latent_variables(self):
        """Posterior-mean latents per trial, plus the choice probabilities."""
        return {k: v.tolist() for k, v in self._latent.items()} | {
            "choice_prob": self.choice_prob.tolist()
        }

    def plot_latent_variables(self, ax, if_fitted=False):
        """Plot the posterior-mean latents."""
        style = dict(lw=2, ls=":") if if_fitted else dict(lw=0.5)
        prefix = "fitted_" if if_fitted else ""
        x = np.arange(self.n_trials + 1) + 1
        ax.plot(x, self._latent["q_left"], label=f"{prefix}Q(L)", color="red", **style)
        ax.plot(x, self._latent["q_right"], label=f"{prefix}Q(R)", color="blue", **style)
        ax_t = ax.twinx()
        ax_t.plot(x, self._latent["phi"], label=f"{prefix}phi", color="purple", **style)
        ax_t.set(ylabel="phi")
