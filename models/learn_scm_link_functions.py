import torch
import torch.nn as nn
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.mixture import GaussianMixture


def learn_linear_regression(X_train, y_train, classification: bool=False):
    output_dim = len(np.unique(y_train))  # Number of classes for multi-class classification
    if classification:  # Binary classification
        model = LogisticRegression()  # Use logistic regression for binary targets
        model.fit(X_train, y_train)
        if output_dim == 1:
            def predict_fn(X_new):
                    return model.predict_proba(X_new)[:, 1]  # Return probabilities for class 1
        else:
            def predict_fn(X_new):
                return model.predict_proba(X_new)
    else:
        model = LinearRegression()  # Use standard linear regression for continuous targets
        model.fit(X_train, y_train)
        def predict_fn(X_new):
            return model.predict(X_new)  # Return predictions
    
    return predict_fn


def learn_xgb(X_train, y_train, classification: bool=False):
    if classification:  # Binary classification
        model = XGBClassifier()
    else: 
        model = XGBRegressor()
    model.fit(X_train, y_train)
    output_dim = len(np.unique(y_train))  # Number of classes for multi-class classification
    if classification and output_dim == 1:  
        def predict_fn(X_new):
            return model.predict_proba(X_new)[:, 1]
    elif classification and output_dim >1:
        def predict_fn(X_new):
            return model.predict_proba(X_new)
    else:
        def predict_fn(X_new):
            return model.predict(X_new)
    return predict_fn



def learn_nn(X_train, y_train, classification: bool=False, hidden_layer_sizes=(50, 50), epochs=100, learning_rate=0.001, batch_size=32):
    # Check if a GPU is available and use it if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Convert data to PyTorch tensors and move to the appropriate device
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)

    # Prepare data loader
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Define the neural network class
    class FullyConnectedNN(nn.Module):
        def __init__(self, input_dim, hidden_layer_sizes, output_dim):
            super(FullyConnectedNN, self).__init__()
            layers = []
            current_dim = input_dim
            for hidden_dim in hidden_layer_sizes:
                layers.append(nn.Linear(current_dim, hidden_dim))
                layers.append(nn.ReLU())
                current_dim = hidden_dim
            layers.append(nn.Linear(current_dim, output_dim))
            self.net = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.net(x)

    # Determine input and output dimensions
    input_dim = X_train.shape[1]
    if not classification:
        output_dim = 1  # Regression or binary classification (logits)
    else:
        output_dim = len(np.unique(y_train))  # Number of classes for multi-class classification

    # Build the model
    model = FullyConnectedNN(input_dim, hidden_layer_sizes, output_dim).to(device)

    # Define the loss and optimizer
    if classification and output_dim == 1:  # Binary classification
        loss_fn = nn.BCEWithLogitsLoss()  # Sigmoid is applied later
    elif classification and output_dim > 1:  # Multi-class classification
        loss_fn = nn.CrossEntropyLoss()
    else:  # Regression
        loss_fn = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in data_loader:
            # Forward pass
            outputs = model(X_batch).squeeze()  # Get logits or predictions
            loss = loss_fn(outputs, y_batch)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Define the prediction function
    def predict_fn(X_new):
        model.eval()
        with torch.no_grad():
            if len(X_new.shape) == 1:
                # add feature dimension if missing
                X_new = X_new[:,None]
            X_new_tensor = torch.tensor(X_new, dtype=torch.float32).to(device)
            outputs = model(X_new_tensor).squeeze()
            if classification:  # Binary classification
                return torch.sigmoid(outputs).cpu().numpy()  # Apply sigmoid for probabilities
            else:  # Regression
                return outputs.cpu().numpy()

    return predict_fn


def obtain_noise_std(X_test, y_test, predict_fn):
    y_pred = predict_fn(X_test)
    residuals = y_test - y_pred
    noise_std = np.std(residuals)
    return noise_std

def obtain_residuals(X_test, y_test, predict_fn):
    y_pred = predict_fn(X_test)
    residuals = y_test - y_pred
    return residuals

def obtain_gaussian_mixture_params(X_test, y_test, predict_fn):
    # Get predictions and residuals
    y_pred = predict_fn(X_test)
    residuals = (y_test - y_pred).reshape(-1, 1)  # Reshape for GaussianMixture
    
    # Fit a Gaussian Mixture Model with two components
    gmm = GaussianMixture(n_components=2)
    gmm.fit(residuals)
    
    # Extract the means, standard deviations (square root of covariances), and weights
    means = gmm.means_.flatten()
    stds = np.sqrt(gmm.covariances_).flatten()
    weights = gmm.weights_.flatten()

    return means, stds, weights

def obtain_acc(X_test, y_test, predict_fn):
    y_pred = predict_fn(X_test)
    accuracy = np.mean(y_pred == y_test)
    return accuracy