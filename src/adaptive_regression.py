"""Per-series adaptive regression engine from notebooks 06 and 07."""

from __future__ import annotations

import numpy as np

from .concept_drift import ConceptDriftMonitor


class SeriesModel:
    """RLS-updated linear model with DAR adaptation operations."""

    def __init__(self, theta, P, lambda_ff: float = 0.995, pending_max: int = 50,
                 adjust_k: int = 30, lambda_reg: float = 1.0):
        self.theta = np.asarray(theta, dtype=float).reshape(-1).copy()
        self.P = np.asarray(P, dtype=float).copy()
        self.lambda_ff = float(lambda_ff)
        self.pending: list[tuple[np.ndarray, float]] = []
        self.pending_max = pending_max
        self.adjust_k = adjust_k
        self.lambda_reg = lambda_reg

    def predict(self, x) -> float:
        return float(np.append(np.asarray(x, dtype=float), 1.0) @ self.theta)

    def _rls(self, x, y) -> None:
        xb = np.append(np.asarray(x, dtype=float), 1.0).reshape(-1, 1)
        error = float(y) - float((xb.T @ self.theta.reshape(-1, 1)).item())
        px = self.P @ xb
        gain = px / (self.lambda_ff + float((xb.T @ px).item()))
        self.theta += gain.ravel() * error
        self.P = (self.P - gain @ xb.T @ self.P) / self.lambda_ff

    def update_coefficients(self, x, y) -> None:
        for pending_x, pending_y in self.pending:
            self._rls(pending_x, pending_y)
        self.pending.clear()
        self._rls(x, y)

    def delay_learning(self, x, y) -> None:
        self.pending.append((np.asarray(x, dtype=float).copy(), float(y)))
        if len(self.pending) > self.pending_max:
            self.pending.pop(0)

    def adjust_slope_intercept(self, signed_errors) -> None:
        if len(signed_errors):
            self.theta[-1] += float(np.mean(signed_errors[-self.adjust_k:]))

    def update_local_region(self, X_region, y_region) -> None:
        X_region = np.asarray(X_region, dtype=float)
        y_region = np.asarray(y_region, dtype=float)
        if len(X_region) < 10:
            return
        X_bias = np.column_stack([X_region, np.ones(len(X_region))])
        regularized = X_bias.T @ X_bias + self.lambda_reg * np.eye(X_bias.shape[1])
        try:
            self.P = np.linalg.inv(regularized)
            self.theta = self.P @ X_bias.T @ y_region
        except np.linalg.LinAlgError:
            return

    def change_fitting_strategy(self) -> None:
        for forgetting_factor in (0.99, 0.995, 0.999):
            if abs(self.lambda_ff - forgetting_factor) > 1e-4:
                self.lambda_ff = forgetting_factor
                return

    def pattern_specific_model(self, pattern_theta, blend: float = 0.5) -> None:
        self.theta = blend * self.theta + (1 - blend) * np.asarray(pattern_theta, dtype=float).reshape(-1)


def run_dar_engine(
    df_test, X_test, y_test, q_table, q_config, warm_theta, warm_P,
    pattern_theta_by_sid, pattern_conf, mode: str = "dar", warmup: int = 20,
    local_k: int = 50, adjust_k: int = 30, pending_max: int = 50, lambda_reg: float = 1.0,
):
    """Run the saved DAR action policy over the ordered test frame."""
    thresholds = q_config["thresholds"]
    costs = np.asarray(q_config["action_cost"], dtype=float)
    lambda_cost = float(q_config["lambda_cost"])
    mu_unnecessary = float(q_config["mu_unnecessary"])
    n = len(df_test)
    predictions = np.zeros(n, dtype=float)
    actions = np.zeros(n, dtype=int)
    states = np.zeros(n, dtype=int)
    rewards = []
    X = np.asarray(X_test, dtype=float)
    y = np.asarray(y_test, dtype=float).reshape(-1)

    for series_id in df_test["series_id"].unique():
        series_frame = df_test.loc[df_test["series_id"] == series_id].sort_values("date")
        model = SeriesModel(warm_theta[series_id], warm_P[series_id], pending_max=pending_max,
                            adjust_k=adjust_k, lambda_reg=lambda_reg)
        confidence = float(pattern_conf.get(str(series_id), pattern_conf.get(series_id, 0.5)))
        conf_bucket = 0 if confidence < thresholds["conf_low"] else (1 if confidence < thresholds["conf_high"] else 2)
        monitor = ConceptDriftMonitor(thresholds["err_low"], thresholds["err_high"],
                                      thresholds["drift_thresh"], thresholds["stab_low"], thresholds["stab_high"])
        signed_errors, X_history, y_history = [], [], []
        previous_action, previous_error = None, None

        for _, row in series_frame.iterrows():
            index = int(row["_global_idx"])
            x_t, y_t = X[index], float(y[index])
            prediction = model.predict(x_t)
            predictions[index] = prediction
            signed_error = y_t - prediction
            error = abs(signed_error)
            signed_errors.append(signed_error)
            X_history.append(x_t.copy())
            y_history.append(y_t)
            if previous_action is not None:
                loss_reduction = previous_error - error
                cost = costs[previous_action]
                unnecessary = int(cost > 0 and loss_reduction < 0.05)
                rewards.append(loss_reduction - lambda_cost * cost - mu_unnecessary * unnecessary)

            state, parts = monitor.observe(error, conf_bucket)
            states[index] = state
            t_in_series = len(signed_errors) - 1
            if mode == "dar_no_ql":
                action = 1
            elif mode == "dar_no_gnn":
                state = parts["error_level"] + 3 * parts["trend"] + 9 * parts["drift"] + 18 + 54 * parts["stability"]
                action = int(np.argmax(q_table[state]))
            elif mode == "dar_no_pattern":
                q_values = np.asarray(q_table[state]).copy()
                q_values[5] = -np.inf
                action = int(np.argmax(q_values))
            else:
                action = 1 if t_in_series < warmup else int(np.argmax(q_table[state]))
            actions[index] = action

            if action == 1:
                model.update_coefficients(x_t, y_t)
            elif action == 2:
                model.adjust_slope_intercept(signed_errors)
            elif action == 3:
                k = min(local_k, len(X_history))
                model.update_local_region(np.asarray(X_history[-k:]), np.asarray(y_history[-k:]))
            elif action == 4:
                model.change_fitting_strategy()
            elif action == 5 and series_id in pattern_theta_by_sid:
                model.pattern_specific_model(pattern_theta_by_sid[series_id])
            elif action == 6:
                model.delay_learning(x_t, y_t)
            previous_action, previous_error = action, error
    return predictions, actions, states, np.asarray(rewards, dtype=float)
