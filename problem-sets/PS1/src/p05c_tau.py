import matplotlib.pyplot as plt
import numpy as np
import util

from p05b_lwr import LocallyWeightedLinearRegression


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """Problem 5(b): Tune the bandwidth paramater tau for LWR.

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Search tau_values for the best tau (lowest MSE on the validation set)
    # Fit a LWR model with the best tau value
    # Run on the test set to get the MSE value
    # Save predictions to pred_path
    # Plot data
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    min_MES = np.inf
    best_tau = tau_values[0]
    for tau in tau_values:
        lwr = LocallyWeightedLinearRegression(tau=tau)
        lwr.fit(x_train, y_train)
        y_pred = lwr.predict(x_valid)
        MSE = np.mean((y_pred - y_valid)**2)
        print(f'MSE is:{MSE}')
        if MSE < min_MES:
            best_tau = tau
            min_MES =  MSE
        plt.figure()
        plt.plot(x_train, y_train, 'bx')
        plt.plot(x_valid, y_pred, 'ro')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

    lwr = LocallyWeightedLinearRegression(best_tau)
    lwr.fit(x_train, y_train)
    y_pred = lwr.predict(x_valid)
    print("bset tau is:", best_tau)
    print("min MSE is: ", min_MES)
    plt.figure()
    plt.plot(x_train, y_train, 'bx')
    plt.plot(x_valid, y_pred, 'ro')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

    # *** END CODE HERE ***
