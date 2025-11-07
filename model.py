from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input

def build_gru_classifier(input_shape: tuple, params: dict):
    """
    Builds a dynamic GRU classification model based on a dictionary of parameters.
    """
    model = Sequential([Input(shape=input_shape)])
    n_layers = params['n_layers']
    
    for i in range(n_layers):
        units = params[f'gru_units_layer_{i}']
        dropout = params[f'dropout_layer_{i}']
        return_sequences = (i < n_layers - 1)
        
        model.add(GRU(units=units, return_sequences=return_sequences))
        model.add(Dropout(dropout))

    model.add(Dense(units=32, activation='relu'))
    model.add(Dense(units=3, activation='softmax'))
    
    print("--- GRU Classifier Model Architecture ---")
    model.summary()
    
    return model
