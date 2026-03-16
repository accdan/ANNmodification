from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

def standarNormalisasi(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X)

def MinMaxNormalisasi(X):
    scaler = MinMaxScaler(feature_range=(0, 1))
    return scaler.fit_transform(X)

def splitDataset(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,  # hasil normalisasi
        y,
        test_size=0.2,
        random_state=42)
    return X_train, X_test, y_train, y_test