"""Testing the MMLPF (particle filter over drifting alpha, beta and phi)"""

import os
import unittest

import numpy as np
from aind_behavior_gym.dynamic_foraging.task import CoupledBlockTask

from aind_dynamic_foraging_models.generative_model import ForagerMMLPF

N_TRIALS = 200
N_PARTICLES = 200  # Small for speed; the scored pass in the research code uses 1500
TRUE_PARAMS = dict(sigma_alpha=0.2, sigma_beta=0.1, sigma_phi=0.15)
FIT_NAMES = ["sigma_alpha", "sigma_beta", "sigma_phi"]


def _generate_session(seed=42):
    """Run the MMLPF as a generative agent on a baited coupled-block task"""
    forager = ForagerMMLPF(num_particles=N_PARTICLES, seed=seed)
    forager.set_params(**TRUE_PARAMS)
    task = CoupledBlockTask(reward_baiting=True, num_trials=N_TRIALS, seed=seed)
    forager.perform(task)
    return forager


class TestMMLPF(unittest.TestCase):
    """Testing the MMLPF forager"""

    def test_generative_and_closed_loop(self):
        """A generative run is reproduced exactly by a closed-loop run at the same seed"""
        os.makedirs("tests/results", exist_ok=True)
        forager = _generate_session()

        # Histories match between agent and task
        np.testing.assert_array_equal(forager.choice_history, forager.task.get_choice_history())
        np.testing.assert_array_equal(forager.reward_history, forager.task.get_reward_history())

        # Choice probabilities are valid
        self.assertTrue(np.all((forager.choice_prob >= 0) & (forager.choice_prob <= 1)))
        np.testing.assert_allclose(forager.choice_prob.sum(axis=0), 1.0)

        # Plotting with latents works
        fig, _ = forager.plot_session(if_plot_latent=True)
        fig.savefig("tests/results/test_MMLPF.png")
        self.assertIsNotNone(fig)

        # Latents are recorded for every trial
        latents = forager.get_latent_variables()
        for key in ("alpha", "beta", "phi", "q_left", "q_right", "rpe", "choice_prob"):
            self.assertIn(key, latents)
        self.assertFalse(np.any(np.isnan(latents["alpha"][:N_TRIALS])))

        # A fresh agent with the same seed replays the same random stream, so clamping
        # the generated history must reproduce the generative choice probabilities
        replay = ForagerMMLPF(num_particles=N_PARTICLES, seed=42)
        replay.set_params(**TRUE_PARAMS)
        replay.perform_closed_loop(forager.get_choice_history(), forager.get_reward_history())
        np.testing.assert_array_almost_equal(replay.choice_prob, forager.choice_prob)

    def test_objective_is_deterministic(self):
        """The DE objective must not change between evaluations at identical parameters.

        _cost_func_for_DE rebuilds the agent from agent_kwargs alone, so the seed has to
        travel inside agent_kwargs; otherwise each evaluation draws fresh randomness.
        """
        forager = _generate_session()
        agent = ForagerMMLPF(num_particles=N_PARTICLES, seed=42)
        self.assertEqual(agent.agent_kwargs["seed"], 42)

        args = (
            agent.agent_kwargs,
            [forager.get_choice_history()],
            [forager.get_reward_history()],
            None,
            None,
            FIT_NAMES,
            {},
        )
        values = np.array([TRUE_PARAMS[name] for name in FIT_NAMES])
        negLLs = [ForagerMMLPF._cost_func_for_DE(values, *args) for _ in range(3)]
        self.assertEqual(len(set(negLLs)), 1)

    def test_frozen_beta_fit(self):
        """Fitting with frozen beta clamps sigma_beta to zero and is reproducible"""
        forager = _generate_session()
        choice_history = forager.get_choice_history()
        reward_history = forager.get_reward_history()

        frozen = ForagerMMLPF(num_particles=N_PARTICLES, freeze_beta=True, seed=42)
        self.assertEqual(frozen.get_agent_alias(), "MMLPF_frozenBeta")
        self.assertEqual(ForagerMMLPF().get_agent_alias(), "MMLPF")

        DE_kwargs = dict(workers=1, disp=False, maxiter=3, popsize=4, polish=False)
        results = []
        for _ in range(2):
            frozen = ForagerMMLPF(num_particles=N_PARTICLES, freeze_beta=True, seed=42)
            frozen.fit(
                choice_history,
                reward_history,
                DE_kwargs=dict(DE_kwargs, seed=np.random.default_rng(0)),
            )
            results.append(frozen.fitting_result)

        fitting_result = results[0]
        self.assertEqual(fitting_result.params["sigma_beta"], 0.0)
        self.assertNotIn("sigma_beta", fitting_result.fit_settings["fit_names"])
        self.assertTrue(np.isfinite(fitting_result.log_likelihood))
        np.testing.assert_array_equal(results[0].x, results[1].x)

        # The fitting-result dict and fitted-session plot work
        frozen.get_fitting_result_dict()
        fig, _ = frozen.plot_fitted_session(if_plot_latent=True)
        self.assertIsNotNone(fig)

    def test_multi_session(self):
        """Closed loop over several sessions returns one probability array per session"""
        sessions = [_generate_session(seed=s) for s in (1, 2)]
        choices = [f.get_choice_history() for f in sessions]
        rewards = [f.get_reward_history() for f in sessions]

        agent = ForagerMMLPF(num_particles=N_PARTICLES, seed=42)
        agent.set_params(**TRUE_PARAMS)
        out = agent.perform_closed_loop_multi_session(choices, rewards)
        self.assertEqual(len(out), 2)
        for probs, ch in zip(out, choices):
            self.assertEqual(np.asarray(probs).shape[-1], len(ch))

    def test_unimplemented_phi_prior(self):
        """phi_prior='auto' is reserved and must fail loudly rather than be ignored"""
        with self.assertRaises(NotImplementedError):
            ForagerMMLPF(phi_prior="auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)
