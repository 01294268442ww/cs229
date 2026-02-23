import matplotlib.pyplot as plt
import numpy as np
import util

from linear_model import LinearModel


def main(tau, train_path, eval_path):
    """Problem 5(b): Locally weighted regression (LWR)

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Fit a LWR model
    lwr = LocallyWeightedLinearRegression(0.5)
    lwr.fit(x_train, y_train)
    # Get MSE value on the validation set
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    # Plot validation predictions on top of training set
    y_pred = lwr.predict(x_valid)
    # plot(y_valid, y_pred, "Validation Set")
    MSE = np.mean((y_valid - y_pred) ** 2)
    print(f'MSE:{MSE}')

    plt.figure()
    plt.plot(x_train, y_train, 'bx')
    plt.plot(x_valid, y_pred, 'ro')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()
    # No need to save predictions
    # Plot data
    # *** END CODE HERE ***

class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***
        self.x = x
        self.y = y        
        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        m, n = x.shape
        y_pred = np.zeros(m)
        for i in range(m):
            W = np.diag(np.exp(- np.sum((x[i] - self.x) ** 2, axis=1) / (2 * self.tau ** 2)))
            y_pred[i] = (np.linalg.inv(self.x.T @ W @ self.x) @ self.x.T @ W @ self.y).dot(x[i])
        return y_pred
        # *** END CODE HERE ***
