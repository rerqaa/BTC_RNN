import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import AdamW
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
import os
from sklearn.utils import class_weight

import config
from model import build_gru_classifier

# Configure GPU and mixed precision
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        print(f"[OK] GPU configured: {gpus[0].name}")
    except RuntimeError as e: print(e)
else: print("[WARNING] GPU not found.")

print("\nLoading data for training...")
with np.load(config.DATA_PATH) as data:
    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    X_test, y_test = data['X_test'], data['y_test']

print(f"Training set shape: X={X_train.shape}, y={y_train.shape}")
input_shape = (X_train.shape[1], X_train.shape[2])

print("\n[INFO] Building model with best hyperparameters...")
model = build_gru_classifier(input_shape, config.BEST_MODEL_PARAMS)

optimizer = AdamW(learning_rate=config.BEST_MODEL_PARAMS['learning_rate'])
optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

y_train_labels = np.argmax(y_train, axis=1)
class_weights_values = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_labels), y=y_train_labels)
class_weights = {i: w for i, w in enumerate(class_weights_values)}
print("\nCalculated Class Weights:")
print(f"  DOWN (0): {class_weights[0]:.2f}, FLAT (1): {class_weights[1]:.2f}, UP (2): {class_weights[2]:.2f}")

print("\nStarting model training...")
callbacks = [
    ModelCheckpoint(filepath=config.BEST_MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max'),
    EarlyStopping(monitor='val_loss', patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=config.REDUCE_LR_PATIENCE, min_lr=1e-6, verbose=1)
]

history = model.fit(
    X_train, y_train,
    epochs=config.EPOCHS,
    batch_size=config.BEST_MODEL_PARAMS['batch_size'],
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

print("\nEvaluating model on the hold-out test set...")
predicted_probabilities = model.predict(X_test)
predicted_classes = np.argmax(predicted_probabilities, axis=1)
true_classes = np.argmax(y_test, axis=1)

print("\n--- Classification Report (Test Data) ---")
class_names = ['DOWN (0)', 'FLAT (1)', 'UP (2)']
print(classification_report(true_classes, predicted_classes, target_names=class_names))

os.makedirs(config.TRAINING_CHARTS_DIR, exist_ok=True)

plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History (Loss)')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(config.TRAINING_CHARTS_DIR, 'loss_history.png'))

plt.figure(figsize=(12, 6))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Training History (Accuracy)')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(config.TRAINING_CHARTS_DIR, 'accuracy_history.png'))

cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix (Test Set)')
plt.ylabel('Actual Class'); plt.xlabel('Predicted Class')
plt.savefig(os.path.join(config.TRAINING_CHARTS_DIR, 'confusion_matrix.png'))

print(f"\nModel saved to '{config.BEST_MODEL_PATH}'. Script finished.")
