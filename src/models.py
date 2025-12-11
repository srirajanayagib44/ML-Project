"""
Model implementations and helpers:
- train_random_forest
- train_isolation_forest
- build_and_train_autoencoder
- helper to compute reconstruction error
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam


def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    rf.fit(X_train, y_train)
    return rf


def train_isolation_forest(X_train, contamination=0.2, random_state=42):
    # IsolationForest expects 1D array; fit on X_train
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    iso.fit(X_train)
    return iso


def build_autoencoder(input_dim, encoding_dim=8):
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(int(input_dim/2), activation='relu', activity_regularizer=regularizers.l1(1e-5))(input_layer)
    encoded = Dense(encoding_dim, activation='relu')(encoded)
    decoded = Dense(int(input_dim/2), activation='relu')(encoded)
    decoded = Dense(input_dim, activation='linear')(decoded)
    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer=Adam(learning_rate=1e-3), loss='mse')
    return autoencoder


def train_autoencoder(autoencoder, X_train, X_val=None, epochs=50, batch_size=64):
    # Train; if X_val provided use for validation
    history = autoencoder.fit(X_train, X_train, epochs=epochs, batch_size=batch_size, validation_data=(X_val, X_val) if X_val is not None else None, verbose=1)
    return history


def reconstruction_errors(autoencoder, X):
    recon = autoencoder.predict(X)
    mse = np.mean(np.square(X - recon), axis=1)
    return mse
