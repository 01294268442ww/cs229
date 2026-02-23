import numpy as np
import util

from p01b_logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/pred_path
WILDCARD = 'X'

def h(theta, x):
    return 1 / (1 + np.exp(-np.dot(x, theta)))

def predict(theta, x, alpha):
    return h(theta, x) / alpha >= 0.5

def main(train_path, valid_path, test_path, pred_path):
    """Problem 2: Logistic regression for incomplete, positive-only labels.

    Run under the following conditions:
        1. on y-labels,
        2. on l-labels,
        3. on l-labels with correction factor alpha.

    Args:
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    pred_path_c = pred_path.replace(WILDCARD, 'c')
    pred_path_d = pred_path.replace(WILDCARD, 'd')
    pred_path_e = pred_path.replace(WILDCARD, 'e')

    # *** START CODE HERE ***
    # Part (c): Train and test on true labels
    # Make sure to save outputs to pred_path_c
    log_reg = LogisticRegression()
    x_train, t_train = util.load_dataset(train_path, label_col='t', add_intercept=True)
    log_reg.fit(x_train, t_train)
    x_test, t_test = util.load_dataset(test_path, label_col='t', add_intercept=True)
    util.plot(x_test, t_test, log_reg.theta)
    print("Theta is: ", log_reg.theta)
    print("The accuracy on testing set is: ", np.mean(t_test == log_reg.predict(x_test)))

    # Part (d): Train on y-labels and test on true labels
    # Make sure to save outputs to pred_path_d

    log_reg = LogisticRegression()
    x_train, y_train = util.load_dataset(train_path, label_col='y',add_intercept=True)
    log_reg.fit(x_train, y_train)
    x_test, y_test = util.load_dataset(test_path, label_col='y', add_intercept=True)
    util.plot(x_test, y_test, log_reg.theta)
    print("Theta is: ", log_reg.theta)
    print("The accuracy on testing set is: ", np.mean(y_test == log_reg.predict(x_test)))



    # Part (e): Apply correction factor using validation set and test on true labels
    # Plot and use np.savetxt to save outputs to pred_path_e
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    v_plus = x_valid[y_valid == 1]
    alpha = h(log_reg.theta, v_plus).mean()
    theta_prime = log_reg.theta + np.log(2 / alpha - 1) * np.array([1, 0, 0])
    util.plot(x_test, y_test, theta_prime)
    print("Theta_prime is: ", theta_prime)
    print("The accuracy on test set is: ", np.mean(predict(log_reg.theta, x_test, alpha) == t_test))
    # *** END CODER HERE
