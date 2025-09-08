import numpy as np
import pandas as pd
import optuna
import tensorflow as tf
import matplotlib.pyplot as plt
from keras.models import Model
from keras.layers import Input, Dense
from keras.activations import relu, elu
from sklearn.preprocessing import MinMaxScaler
#from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# Leer los datos
df = pd.read_excel(r'C:\Users\rmingorance\OneDrive - IKERLAN S.COOP\Documentos\testread.xlsx', skiprows=1)

# Preprocesar los datos
training_data = df.iloc[:, :14].values # hasta la columna 14
target_data = df.iloc[:, 14:].values # desde la columa 14 
training_data = training_data.astype(np.float32)
target_data = target_data.astype(np.float32)

scaler_training = MinMaxScaler()
training_data_scaled = scaler_training.fit_transform(training_data)
scaler_target = MinMaxScaler()
target_data_scaled = scaler_target.fit_transform(target_data)
random_seed = None
X_train, X_val, y_train, y_val = train_test_split(training_data_scaled, target_data_scaled, test_size=0.2, random_state=random_seed)

# Definir la función de modelo con parámetros definidos por Optuna
def objective(trial):
    # Definir los parámetros de la exploración
    p = {'activation1': trial.suggest_categorical('activation1', ['relu', 'elu']),
         'activation2': trial.suggest_categorical('activation2', ['relu', 'elu']),
         'optimizer': trial.suggest_categorical('optimizer', ['Nadam', 'Adadelta', 'Adagrad']),
         'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
         'first_hidden_layer': trial.suggest_int('first_hidden_layer', 32, 150),
         'second_hidden_layer': trial.suggest_int('second_hidden_layer', 18, 80),
         'third_hidden_layer': trial.suggest_int('third_hidden_layer', 8, 40),
         'batch_size': trial.suggest_int('batch_size', 10, 200),
         'epochs': trial.suggest_int('epochs', 150, 1500)}

    # Definir las entradas
    inputs = Input(shape=(14,))

    # Definir las capas ocultas
    hidden1 = Dense(p['first_hidden_layer'], activation=p['activation1'])(inputs)
    hidden2 = Dense(p['second_hidden_layer'], activation=p['activation2'])(hidden1)
    hidden3 = Dense(p['third_hidden_layer'], activation=p['activation2'])(hidden2)
    # Definir la capa de salida
    output = Dense(6)(hidden3)
    
    # Configurar el optimizador
    if p['optimizer'] == 'Nadam':
     optimizer = tf.keras.optimizers.Nadam(learning_rate=p['learning_rate'])
    elif p['optimizer'] == 'Adadelta':
     optimizer = tf.keras.optimizers.Adadelta(learning_rate=p['learning_rate'])
    elif p['optimizer'] == 'Adagrad':
     optimizer = tf.keras.optimizers.Adagrad(learning_rate=p['learning_rate'])
    else:
     raise ValueError("Unknown optimizer:", p['optimizer'])

    # Construir el modelo
    model = Model(inputs=inputs, outputs=output)
    model.compile(optimizer=p['optimizer'], loss='mean_squared_error', metrics=['mae'])

    # Entrenar el modelo
    history = model.fit(X_train, y_train, epochs=p['epochs'], batch_size=p['batch_size'], validation_data=(X_val, y_val), verbose=0)

    # Evaluar el modelo
    loss, mae = model.evaluate(X_val, y_val)
    return loss


# Ejecutar la búsqueda de hiperparámetros con Optuna
study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
study.optimize(objective, n_trials=100, n_jobs=4)

# Obtener los mejores parámetros
best_params = study.best_params
print("Mejores parámetros:", best_params, )

# Construir el modelo con los mejores parámetros
inputs = Input(shape=(14,))
hidden1 = Dense(best_params['first_hidden_layer'], activation=best_params['activation1'])(inputs)
hidden2 =(Dense(best_params['second_hidden_layer'], activation=best_params['activation2']))(hidden1)
hidden3 =(Dense(best_params['third_hidden_layer'], activation=best_params['activation2']))(hidden2)
output = Dense(6)(hidden3)
best_model = Model(inputs=inputs, outputs=output)
best_model.compile(optimizer=best_params['optimizer'], loss='mean_squared_error', metrics=['mae'])

# Entrenar el modelo con los mejores parámetros
best_model.fit(X_train, y_train, epochs=best_params['epochs'], batch_size=best_params['batch_size'], validation_data=(X_val, y_val), verbose=0)

# Evaluar el modelo entrenado
loss, mae = best_model.evaluate(X_val, y_val)
print("Pérdida final en conjunto de prueba:", loss)
print("Métrica final en conjunto de prueba:", mae)
