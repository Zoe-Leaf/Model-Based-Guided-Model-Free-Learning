import numpy as np


class HybridModel:
    """Standard MB/MF hybrid model."""

    def __init__(self, params, transition_prob=None):
        self.alpha, self.beta, self.w, self.lam = params
        self.P = transition_prob if transition_prob is not None else np.array([[0.7, 0.3], [0.3, 0.7]])
        self.reset()

    def reset(self):
        self.Qmf1 = np.zeros(2)
        self.Q2 = np.zeros(2)

    def get_choice_prob(self):
        Qmb = self.P.dot(self.Q2)
        Qnet = self.w * Qmb + (1 - self.w) * self.Qmf1
        diff = Qnet[1] - Qnet[0]
        p1 = 1 / (1 + np.exp(-self.beta * diff))
        return np.clip(p1, 1e-10, 1 - 1e-10)

    def update(self, action, state, reward):
        delta2 = reward - self.Q2[state]
        self.Q2[state] += self.alpha * delta2
        delta1 = self.Q2[state] - self.Qmf1[action]
        self.Qmf1[action] += self.alpha * (delta1 + self.lam * delta2)

    def simulate_trial(self):
        p1 = self.get_choice_prob()
        action = 1 if np.random.rand() < p1 else 0
        return action, p1

    def neg_log_likelihood(self, choices, states, rewards):
        self.reset()
        loglik = 0
        for t in range(len(choices)):
            p1 = self.get_choice_prob()
            a1 = int(choices[t])
            loglik += np.log(p1) if a1 == 1 else np.log(1 - p1)
            self.update(a1, int(states[t]), rewards[t])
        return -loglik


class MoranModel:
    """MB-guided MF update model."""

    def __init__(self, params, transition_prob=None):
        self.alpha, self.beta, self.w, self.lam = params
        self.P = transition_prob if transition_prob is not None else np.array([[0.7, 0.3], [0.3, 0.7]])
        self.reset()

    def reset(self):
        self.Qmf1 = np.zeros(2)
        self.Q2 = np.zeros(2)

    def get_choice_prob(self):
        Qmb = self.P.dot(self.Q2)
        Qnet = self.w * Qmb + (1 - self.w) * self.Qmf1
        diff = Qnet[1] - Qnet[0]
        p1 = 1 / (1 + np.exp(-self.beta * diff))
        return np.clip(p1, 1e-10, 1 - 1e-10)

    def compute_posterior(self, state):
        posterior_probs = self.P[:, state]
        posterior_probs = posterior_probs / posterior_probs.sum()
        return posterior_probs

    def update(self, action, state, reward):
        delta2 = reward - self.Q2[state]
        self.Q2[state] += self.alpha * delta2
        posterior_probs = self.compute_posterior(state)
        p_t_a = posterior_probs[action]
        delta1 = self.Q2[state] - self.Qmf1[action]
        self.Qmf1[action] += self.alpha * p_t_a * (delta1 + self.lam * delta2)

    def simulate_trial(self):
        p1 = self.get_choice_prob()
        action = 1 if np.random.rand() < p1 else 0
        return action, p1

    def neg_log_likelihood(self, choices, states, rewards):
        self.reset()
        loglik = 0
        for t in range(len(choices)):
            p1 = self.get_choice_prob()
            a1 = int(choices[t])
            loglik += np.log(p1) if a1 == 1 else np.log(1 - p1)
            self.update(a1, int(states[t]), rewards[t])
        return -loglik


def neg_log_likelihood_hybrid(params, choices, states, rewards, transition_prob=None):
    """Negative log-likelihood for the hybrid model."""
    alpha, beta, w, lam = params
    if not (0 <= alpha <= 1 and 0 <= w <= 1 and 0 <= lam <= 1 and beta >= 0):
        return 1e10
    model = HybridModel(params, transition_prob)
    return model.neg_log_likelihood(choices, states, rewards)


def neg_log_likelihood_moran(params, choices, states, rewards, transition_prob=None):
    """Negative log-likelihood for the Moran model."""
    alpha, beta, w, lam = params
    if not (0 <= alpha <= 1 and 0 <= w <= 1 and 0 <= lam <= 1 and beta >= 0):
        return 1e10
    model = MoranModel(params, transition_prob)
    return model.neg_log_likelihood(choices, states, rewards)


if __name__ == "__main__":
    print("Quick model check...")
    params = [0.5, 3.0, 0.5, 0.5]
    model = HybridModel(params)
    choices, states, rewards = [], [], []
    for _ in range(100):
        action, _ = model.simulate_trial()
        state = 1 if (action == 0 and np.random.rand() < 0.7) or (action == 1 and np.random.rand() < 0.3) else 0
        reward = np.random.rand()
        choices.append(action)
        states.append(state)
        rewards.append(reward)
        model.update(action, state, reward)
    nll = neg_log_likelihood_hybrid(params, choices, states, rewards)
    print(f"Hybrid NLL: {nll:.2f}")
    model_moran = MoranModel(params)
    nll_moran = neg_log_likelihood_moran(params, choices, states, rewards)
    print(f"Moran NLL: {nll_moran:.2f}")

