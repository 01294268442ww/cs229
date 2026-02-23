import numpy as np
import util
import matplotlib.pyplot as plt

from linear_model import LinearModel
from p01b_logreg import LogisticRegression


def main(train_path, eval_path, pred_path):
    """Problem 1(e): Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)
    x_train_log, y_train_log = util.load_dataset(train_path, add_intercept=True)
    # *** START CODE HERE ***
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=False)
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=False)
    gda = GDA()
    gda.fit(x_train, y_train)
    util.plot(x_valid, y_valid, gda.theta)
    log_reg = LogisticRegression()
    log_reg.fit(x_train_log, y_train_log)
    print("log: ", log_reg.theta)
    print("GDA: ", gda.theta)
    plot(x_valid, y_valid, theta_1=log_reg.theta, legend_1="LogisticRegression", theta_2=gda.theta, legend_2="GDA", title="Validation Set 1")

    # *** END CODE HERE ***

def plot(x, y, theta_1, legend_1=None, theta_2=None, legend_2=None, title=None, correction=1.0):
    plt.figure()
    plt.plot(x[y == 1, -2], x[y == 1, -1], 'bx', linewidth=2)
    plt.plot(x[y == 0, -2], x[y == 0, -1], 'go', linewidth=2)

    x1 = np.arange(min(x[:, -2]), max(x[:, -2]), 0.01)
    x2 = -(theta_1[0] / theta_1[2] * correction + theta_1[1] / theta_1[2] * x1)
    plt.plot(x1, x2, color="red", label=legend_1, linewidth=2)

    if theta_2 is not None:
        x2 = -(theta_2[0] / theta_2[2] * correction + theta_2[1] / theta_2[2] * x1)
        plt.plot(x1, x2, color="black", label=legend_2, linewidth=2)
    
    # Add title labels
    plt.xlabel("x1")
    plt.ylabel("x2")
    if legend_1 is not None and legend_2 is not None:
        plt.legend(loc="upper left")
    if title is not None:
        plt.title(title)
    plt.show()

    

class GDA(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).

        Returns:
            theta: GDA model parameters.
        """
        # *** START CODE HERE ***
        m, n = x.shape
        phi = np.sum(y) / m
        mu0 = np.dot(x.T, 1 - y) / np.sum(1 - y)
        mu1 = np.dot(x.T, y) / np.sum(y)

        y_reshaped = np.reshape(y, (m, -1))

        mu_x = y_reshaped * mu1 + (1 - y_reshaped) * mu0 # shape (n, )

        x_centered = x - mu_x

        sigma = np.dot(x_centered.T, x_centered) / m
        sigma_inv = np.linalg.inv(sigma)

        theta = np.dot(sigma_inv, mu1 - mu0)
        theta_0 = 0.5 * mu0.T @ sigma_inv @ mu0 - 0.5 * mu1.T @ sigma_inv @ mu1 - np.log((1 - phi) / phi)
        self.theta = np.insert(theta, 0, theta_0)
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        # 用于添加x_0 = 1
        return util.add_intercept(x) @ self.theta >= 0
        # *** END CODE HERE
