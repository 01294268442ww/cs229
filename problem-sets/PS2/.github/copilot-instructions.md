# CS229 Problem Set 2 - AI Coding Assistant Instructions

## Project Overview
This is Stanford CS229 Problem Set 2, implementing core machine learning algorithms from scratch. The codebase contains skeleton implementations for students to complete, focusing on logistic regression, kernel methods, perceptrons, and spam classification.

## Architecture & Data Flow
- **src/**: Core algorithm implementations (p01_lr.py, p05_percept.py, p06_spam.py)
- **data/**: CSV/TSV datasets (ds1_a.csv for logistic regression, ds5_train.csv for perceptron, ds6_train.tsv for spam)
- **Notebooks**: Analysis and visualization per problem (PS2-1.ipynb, etc.)
- **util.py**: Shared utilities for data loading, plotting, and JSON output
- **svm.py**: Provided SVM implementation for spam classification

Models use dictionary-based state storage. Data flows: load → train → predict → save outputs/plots.

## Key Conventions
- **Student code blocks**: Marked with `*** START CODE HERE ***` and `*** END CODE HERE ***`
- **Kernel functions**: Binary functions taking two vectors, returning scalar (e.g., `dot_kernel(a, b)`)
- **State representation**: Use dicts for model state (e.g., `{'alpha': np.array, 'Xtrain': matrix}`)
- **Output paths**: Save to `./output/` directory (auto-created)
- **Data loading**: `util.load_csv(path, label_col='y', add_intercept=False)` or `util.load_spam_dataset(tsv_path)`

## Common Patterns
- **Perceptron state**: Dict with support vectors and alphas
- **Kernelized predictions**: `np.sum(alpha * y * kernel(x_i, x_j) for support vectors)`
- **Spam features**: Bag-of-words with word dictionary mapping
- **Plotting**: `util.plot_contour(predict_fn)` for decision boundaries, `util.plot_points(x, y)` for data
- **Naive Bayes**: Log-probabilities for spam/ham classes

## Development Workflow
1. Implement functions between code markers
2. Run from `src/` directory: `python p05_percept.py`
3. Outputs: predictions saved as .txt, plots as .pdf in `./output/`
4. Notebooks import from `src` and reference `data/` relatively

## Dependencies
- numpy: Vectorized computations
- matplotlib: Plotting decision boundaries and data points
- Built-ins: csv, json for data I/O

## Example Usage
```python
# Load data
train_x, train_y = util.load_csv('../data/ds5_train.csv')

# Train perceptron
state = initial_state()
for x_i, y_i in zip(train_x, train_y):
    update_state(state, kernel, learning_rate, x_i, y_i)

# Predict and save
predict_y = [predict(state, kernel, x) for x in test_x]
np.savetxt('./output/p05_predictions.txt', predict_y)
```

Focus on completing skeleton functions with efficient numpy operations. Use vectorization over loops where possible.