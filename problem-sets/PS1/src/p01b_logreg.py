import numpy as np
import util

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    log_reg = LogisticRegression()
    log_reg.fit(x_train, y_train)
    print(log_reg.theta)
    util.plot(x_train, y_train, theta=log_reg.theta)
    print("The accuracy on training set is: ", np.mean(log_reg.predict(x_train) == y_train))

    util.plot(x_valid, y_valid, theta=log_reg.theta)
    print("The accuracy on training set is: ", np.mean(log_reg.predict(x_valid) == y_valid))
    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    
    def h(self, theat, x):
        """
        h 的 Docstring
        
        :param theat: 说明
        :param x: 说明
        :return (m, )
        """
        return 1 / (1 + np.exp(-np.dot(x, theat)))
    

    def gradient(self, theta, x, y):
        """
        gradient 的 Docstring
        
        :param theta: shape (n, )
        :param x: shape(m, n)
        :param y: shape(m, )
        """
        m, _ = x.shape
        return -1 / m * np.dot(x.T, y - self.h(theta, x))

    def hessian(self, theta, x):
        """
        hessian 的 Docstring
        
        :param theta: 说明
        :param x: 说明
        :return (n, n)
        """
        m, _ = x.shape
        h_theta_x = np.reshape(self.h(theta, x), (-1, 1))
        return 1 / m * np.dot(x.T, h_theta_x * (1 - h_theta_x) * x)
    
    def next_theta(self, theta, x, y):
        return theta - np.dot(np.linalg.inv(self.hessian(theta, x)), self.gradient(theta, x, y))


    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        m, n = x.shape
        self.theta = np.zeros(n)
        old_theta = self.theta
        new_theta = self.next_theta(old_theta, x, y)
        while np.linalg.norm(new_theta - old_theta, 1) >= self.eps:
            old_theta = new_theta
            new_theta = self.next_theta(old_theta, x, y)
        
        self.theta = new_theta

        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        return x @ self.theta >= 0
        # *** END CODE HERE ***
