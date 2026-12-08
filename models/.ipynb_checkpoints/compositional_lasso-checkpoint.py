import numpy as np
import pandas as pd
import cvxpy as cp

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class CompositionalLogisticRegression(BaseEstimator, ClassifierMixin):
    """
    L1-penalized logistic regression with a zero-sum constraint
    on the regression coefficients.

    The model solves

        min_{intercept, beta}
            logistic_loss(intercept, beta)
            + alpha * ||beta||_1

        subject to

            sum(beta) = 0.

    The input X is assumed to be compositional and standardized.

    Parameters
    ----------
    alpha : float, default=1.0
        L1 regularization strength.

    solver : str or None, default=None
        CVXPY solver. If None, CLARABEL is preferred,
        then SCS.

    tol : float, default=1e-8
        Threshold used only to determine whether a coefficient
        is considered selected. The fitted coefficients themselves
        are not modified post-hoc.

    max_iter : int, default=10000
        Maximum number of iterations for solvers supporting it.
    """

    def __init__(
        self,
        alpha=1.0,
        solver=None,
        tol=1e-8,
        max_iter=10000
    ):
        self.alpha = alpha
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter


    def _choose_solver(self):

        if self.solver is not None:
            return self.solver

        installed = cp.installed_solvers()

        if "CLARABEL" in installed:
            return "CLARABEL"

        if "SCS" in installed:
            return "SCS"

        raise RuntimeError(
            "No suitable CVXPY solver found. "
            "Install CLARABEL or SCS."
        )


    def _validate_X(self, X, reset=False):

        if isinstance(X, pd.DataFrame):

            if reset:
                self.feature_names_in_ = np.asarray(
                    X.columns,
                    dtype=object
                )

            elif hasattr(self, "feature_names_in_"):

                if not np.array_equal(
                    np.asarray(X.columns),
                    self.feature_names_in_
                ):
                    raise ValueError(
                        "Columns of X differ from those used during fit."
                    )

            X_array = X.values

        else:
            X_array = np.asarray(X)

        X_array = check_array(
            X_array,
            dtype=float
        )

        if reset:
            self.n_features_in_ = X_array.shape[1]

        elif X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has a different number of features "
                "from the fitted data."
            )

        return X_array


    def fit(self, X, y):

        if self.alpha < 0:
            raise ValueError(
                "alpha must be non-negative."
            )

        X_array, y_array = check_X_y(
            X,
            y,
            dtype=float
        )

        X_array = self._validate_X(
            X,
            reset=True
        )

        self.classes_ = np.unique(y_array)

        if len(self.classes_) != 2:
            raise ValueError(
                "CompositionalLogisticRegression "
                "supports binary classification only."
            )

        y_binary = (
            y_array == self.classes_[1]
        ).astype(float)

        n, p = X_array.shape

        beta = cp.Variable(p)
        intercept = cp.Variable()

        eta = (
            X_array @ beta
            + intercept
        )

        loss = cp.sum(
            cp.logistic(eta)
            - cp.multiply(
                y_binary,
                eta
            )
        ) / n

        objective = cp.Minimize(
            loss
            + self.alpha * cp.norm1(beta)
        )

        constraints = [
            cp.sum(beta) == 0
        ]

        problem = cp.Problem(
            objective,
            constraints
        )


        solver = self._choose_solver()

        if solver == "SCS":

            problem.solve(
                solver=solver,
                max_iters=self.max_iter,
                warm_start=True,
                verbose=False
            )

        else:

            problem.solve(
                solver=solver,
                warm_start=True,
                verbose=False
            )


        if beta.value is None:
            raise RuntimeError(
                "Optimization failed."
            )

        beta_hat = np.asarray(
            beta.value
        ).ravel()


        self.coef_ = beta_hat.reshape(
            1,
            -1
        )

        self.intercept_ = np.array([
            float(intercept.value)
        ])

        self.objective_value_ = problem.value
        self.solver_ = solver


        return self

    def decision_function(self, X):

        check_is_fitted(
            self,
            [
                "coef_",
                "intercept_"
            ]
        )

        X_array = self._validate_X(
            X,
            reset=False
        )

        return (
            X_array @ self.coef_[0]
            + self.intercept_[0]
        )


    def predict_proba(self, X):

        score = self.decision_function(X)

        p1 = 1 / (
            1
            + np.exp(
                -np.clip(
                    score,
                    -30,
                    30
                )
            )
        )

        return np.column_stack([
            1 - p1,
            p1
        ])


    def predict(self, X):

        probability = (
            self.predict_proba(X)[:, 1]
        )

        return np.where(
            probability >= 0.5,
            self.classes_[1],
            self.classes_[0]
        )

    @property
    def selected_features_(self):

        check_is_fitted(
            self,
            ["coef_"]
        )

        selected = (
            np.abs(self.coef_[0])
            > self.tol
        )

        if hasattr(
            self,
            "feature_names_in_"
        ):
            return self.feature_names_in_[
                selected
            ]

        return np.where(
            selected
        )[0]