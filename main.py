"""
Multi-Layer Neural Network Based Quantum Phase Shift Classifier
for Diagnosis of Renal Tumor Prediction

--- QISKIT IMPLEMENTATION (FAST DEBUG/TEST VERSION) ---

This version trains on a tiny subset (5 images/class) and
evaluates on a small subset (10 images/class) for rapid
end-to-end testing of the full pipeline.
"""

# ============================================================================
# 0. SETUP AND LIBRARIES
# ============================================================================

# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pathlib
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import roc_curve, auc, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import cv2
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Install Qiskit libraries
import subprocess
import sys

print("📦 Installing Qiskit libraries...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "qiskit", "qiskit-machine-learning", "qiskit-aer", "-q"])
print("✅ Qiskit libraries installed successfully")

# Qiskit imports
import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_aer.primitives import Estimator as AerEstimator # Use fast simulator

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Dataset path
DATASET_PATH = pathlib.Path('/kaggle/input/kidney-colorized-ct-normal-cyst-tumor-stone/dataset/')

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 4 # Using a smaller batch size for the tiny dataset
EPOCHS = 2
LEARNING_RATE = 0.001
CLASSES = ['Cyst', 'Normal', 'Stone', 'Tumor']
NUM_CLASSES = len(CLASSES)

# Quantum Configuration
N_QUBITS = 4  # Number of qubits
N_LAYERS = 2  # Number of quantum layers
N_WEIGHTS = N_LAYERS * N_QUBITS * 3 # 3 rotations (RY, RZ, RY) per layer per qubit

print("=" * 80)
print("QISKIT PHASE SHIFT CLASSIFIER (FAST DEBUG VERSION)")
print("=" * 80)
print(f"🔬 Quantum Configuration: {N_QUBITS} Qubits, {N_LAYERS} Layers, {N_WEIGHTS} Weights")
print(f"🚀 Running quick test with EPOCHS={EPOCHS}")

# ============================================================================
# 1. DATA EXPLORATION AND VISUALIZATION (Optional)
# ============================================================================

def explore_dataset(dataset_path):
    """Explore the dataset structure and count files"""
    print("\n📊 DATASET EXPLORATION")
    print("-" * 80)
    
    data_info = []
    
    for split in ['train', 'test']:
        split_path = dataset_path / split
        for class_name in CLASSES:
            class_path = split_path / class_name
            if class_path.exists():
                num_files = len(list(class_path.glob('*.jpg'))) + len(list(class_path.glob('*.png')))
                data_info.append({
                    'Split': split,
                    'Class': class_name,
                    'Count': num_files
                })
                print(f"{split.upper():10s} | {class_name:10s} | {num_files:5d} images")
    
    return pd.DataFrame(data_info)

df_info = explore_dataset(DATASET_PATH)

# ============================================================================
# 2. SAMPLE IMAGE VISUALIZATION (Optional)
# ============================================================================

def display_sample_images(dataset_path, num_samples=3):
    """Display sample images from each class"""
    print("\n🖼️  SAMPLE IMAGES FROM EACH CLASS")
    print("-" * 80)
    
    fig, axes = plt.subplots(NUM_CLASSES, num_samples, figsize=(15, 12))
    
    for i, class_name in enumerate(CLASSES):
        class_path = dataset_path / 'train' / class_name
        image_files = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
        
        for j in range(num_samples):
            if j < len(image_files):
                img_path = image_files[j]
                img = cv2.imread(str(img_path))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                axes[i, j].imshow(img)
                axes[i, j].axis('off')
                if j == 0:
                    axes[i, j].set_title(f'{class_name}', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

# display_sample_images(DATASET_PATH) # Skipping plot for speed

# ============================================================================
# 3. (MODIFIED) DATA GENERATORS (SMALL SUBSET)
# ============================================================================

print("\n⚙️  CREATING SMALL DATASET (5 TRAIN / 2 VAL PER CLASS)")
print("-" * 80)

def load_and_preprocess_image(image_path, target_size=(224, 224)):
    """Loads, resizes, and rescales a single image."""
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    # Rescale is done by the ImageDataGenerator
    return img

def create_small_dataset(num_train_per_class=5, num_val_per_class=2):
    """Manually loads a small subset of data into numpy arrays."""
    x_train, y_train = [], []
    x_val, y_val = [], []
    
    class_indices = {'Cyst': 0, 'Normal': 1, 'Stone': 2, 'Tumor': 3}
    
    for class_name, label_idx in class_indices.items():
        train_path = DATASET_PATH / 'train' / class_name
        
        # Find all jpg/png images
        image_files = list(train_path.glob('*.jpg')) + list(train_path.glob('*.png'))
        np.random.shuffle(image_files) # Shuffle to get random samples
        
        # Load training images
        print(f"Loading {num_train_per_class} train images for {class_name}")
        for img_path in image_files[:num_train_per_class]:
            x_train.append(load_and_preprocess_image(img_path))
            y_train.append(label_idx)
            
        # Load validation images
        print(f"Loading {num_val_per_class} val images for {class_name}")
        for img_path in image_files[num_train_per_class : num_train_per_class + num_val_per_class]:
            x_val.append(load_and_preprocess_image(img_path))
            y_val.append(label_idx)
            
    # Convert to NumPy arrays
    x_train_np = np.array(x_train)
    y_train_np = tf.keras.utils.to_categorical(np.array(y_train), num_classes=NUM_CLASSES)
    x_val_np = np.array(x_val)
    y_val_np = tf.keras.utils.to_categorical(np.array(y_val), num_classes=NUM_CLASSES)
    
    return x_train_np, y_train_np, x_val_np, y_val_np

# Create the small datasets
x_train_small, y_train_small, x_val_small, y_val_small = create_small_dataset(
    num_train_per_class=5, 
    num_val_per_class=2
)

print(f"\nTotal training images: {len(x_train_small)}")
print(f"Total validation images: {len(x_val_small)}")

# Now, create the generators from these numpy arrays
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Use .flow() to create generators from our arrays
train_gen = train_datagen.flow(
    x_train_small,
    y_train_small,
    batch_size=BATCH_SIZE
)

val_gen = val_datagen.flow(
    x_val_small,
    y_val_small,
    batch_size=BATCH_SIZE
)

print("Class indices: {'Cyst': 0, 'Normal': 1, 'Stone': 2, 'Tumor': 3}")

# ============================================================================
# 4. QISKIT CIRCUIT DEFINITION
# ============================================================================

print("\n🔬 BUILDING QISKIT CIRCUIT AND QNN")
print("-" * 80)

# Define ParameterVectors for inputs and weights
input_params = ParameterVector('x', N_QUBITS)
weight_params = ParameterVector('w', N_WEIGHTS)

# Create the quantum circuit
qc = QuantumCircuit(N_QUBITS)

# 1. Encode classical inputs
for i in range(N_QUBITS):
    qc.ry(input_params[i], i)
qc.barrier()

# 2. Apply quantum layers
weight_idx = 0
for layer in range(N_LAYERS):
    for i in range(N_QUBITS):
        qc.ry(weight_params[weight_idx], i); weight_idx += 1
        qc.rz(weight_params[weight_idx], i); weight_idx += 1
    for i in range(N_QUBITS - 1):
        qc.cx(i, i + 1)
    for i in range(N_QUBITS):
        qc.ry(weight_params[weight_idx], i); weight_idx += 1
    qc.barrier()

print("\n📐 Quantum Circuit Architecture:")
print(qc.draw(output='text'))

# 3. Define observables
observables = [SparsePauliOp("I"*(i) + "Z" + "I"*(N_QUBITS-i-1)) for i in range(N_QUBITS)]

# 4. Create the EstimatorQNN
global qnn
qnn = EstimatorQNN(
    circuit=qc,
    observables=observables,
    input_params=input_params,
    weight_params=weight_params,
    input_gradients=False,
    estimator=AerEstimator()
)

print(f"\n✅ EstimatorQNN created successfully.")
print(f"   Input params: {qnn.num_inputs} (matches N_QUBITS)")
print(f"   Weight params: {qnn.num_weights} (matches N_WEIGHTS)")

# ============================================================================
# 5. QISKIT-KERAS CUSTOM LAYER (CORRECTED)
# ============================================================================

class QiskitQuantumLayer(tf.keras.layers.Layer):
    """
    Custom Keras layer that wraps the Qiskit EstimatorQNN.
    It uses @tf.custom_gradient and tf.py_function to bridge
    TensorFlow's graph execution with Qiskit's NumPy-based execution.
    """
    def __init__(self, n_qubits, n_layers, **kwargs):
        super(QiskitQuantumLayer, self).__init__(**kwargs)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_weights = n_layers * n_qubits * 3  # N_WEIGHTS
        
        self.q_weights = self.add_weight(
            name='quantum_weights',
            shape=(self.n_weights,),
            initializer=tf.random_uniform_initializer(minval=0, maxval=2*np.pi),
            trainable=True
        )

    @tf.custom_gradient
    def qnn_wrapper(self, inputs, weights):
        """
        Wraps the QNN forward pass and defines the custom gradient
        for the backward pass, using tf.py_function for both.
        """
        
        # --- Forward Pass ---
        def forward_pass_py(inputs_py, weights_py):
            global qnn
            forward_out_np = qnn.forward(inputs_py, weights_py)
            return forward_out_np.astype(np.float32)

        forward_out = tf.py_function(
            func=forward_pass_py,
            inp=[inputs, weights],
            Tout=tf.float32
        )
        forward_out.set_shape([None, self.n_qubits]) # (batch_size, n_qubits)

        # --- Backward Pass (Custom Gradient) ---
        def custom_grad(upstream_dy):
            def backward_pass_py(inputs_py, weights_py, upstream_dy_py):
                global qnn
                _, weight_grad_np = qnn.backward(inputs_py, weights_py)
                grad_per_sample = np.einsum('bo,bow->bw', upstream_dy_py, weight_grad_np)
                total_grad = np.sum(grad_per_sample, axis=0)
                return total_grad.astype(np.float32)

            total_grad_tf = tf.py_function(
                func=backward_pass_py,
                inp=[inputs, weights, upstream_dy],
                Tout=tf.float32
            )
            total_grad_tf.set_shape([self.n_weights])
            return (None, total_grad_tf)

        return forward_out, custom_grad

    def call(self, inputs):
        return self.qnn_wrapper(inputs, self.q_weights)

    def get_config(self):
        config = super(QiskitQuantumLayer, self).get_config()
        config.update({
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers
        })
        return config

# ============================================================================
# 6. HYBRID QISKIT-CLASSICAL MODEL ARCHITECTURE
# ============================================================================

def create_qiskit_hybrid_model():
    """
    Create Hybrid Qiskit-Classical Neural Network
    """
    print("\n🏗️  BUILDING HYBRID QISKIT-CLASSICAL MODEL")
    print("-" * 80)
    
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # --- Classical Feature Extraction ---
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D((2, 2))(x); x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D((2, 2))(x); x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D((2, 2))(x); x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x); x = layers.GlobalAveragePooling2D()(x)
    
    # --- Pre-quantum processing ---
    x = layers.Dense(128, activation='relu')(x); x = layers.BatchNormalization()(x); x = layers.Dropout(0.4)(x)
    x = layers.Dense(N_QUBITS, activation='tanh')(x); x = layers.Lambda(lambda x: x * np.pi)(x)
    
    # --- QUANTUM LAYER (Qiskit) ---
    x = QiskitQuantumLayer(n_qubits=N_QUBITS, n_layers=N_LAYERS, name='qiskit_layer')(x)
    
    # --- Post-quantum processing ---
    x = layers.Dense(64, activation='relu')(x); x = layers.BatchNormalization()(x); x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x); x = layers.Dropout(0.2)(x)
    
    # Output layer
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='classification')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

# Create model
print("\n🔬 Creating Qiskit Hybrid Model...")
model = create_qiskit_hybrid_model()

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc'), keras.metrics.Precision(), keras.metrics.Recall()]
)

print("\n📋 MODEL ARCHITECTURE:")
print("-" * 80)
model.summary()

# ============================================================================
# 7. CUSTOM PROGRESS CALLBACK
# ============================================================================

class SimpleProgressCallback(keras.callbacks.Callback):
    """A simple callback to print batch-level progress."""
    def __init__(self, steps_per_epoch, print_every_n_batches=1):
        super().__init__()
        self.steps_per_epoch = steps_per_epoch
        self.print_every_n_batches = print_every_n_batches

    def on_epoch_begin(self, epoch, logs=None):
        print(f"\nEpoch {epoch+1} starting...")

    def on_batch_end(self, batch, logs=None):
        batch_num = batch + 1
        if (batch_num % self.print_every_n_batches == 0) or (batch_num == self.steps_per_epoch):
            log_msg = f"...Batch {batch_num}/{self.steps_per_epoch} complete."
            if logs:
                 log_msg += f" Loss: {logs.get('loss', 'N/A'):.4f}, Acc: {logs.get('accuracy', 'N/A'):.4f}"
            print(log_msg)
    
    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoch {epoch+1} complete.")

# ============================================================================
# 8. MODEL TRAINING (MODIFIED FOR 5 STEPS)
# ============================================================================

print("\n🚀 TRAINING QISKIT HYBRID MODEL (FAST 5-STEP TEST)")
print("-" * 80)

# SETTING STEPS PER EPOCH = 5 AS REQUESTED
# Total 20 train images / 4 batch size = 5 steps
steps_per_epoch = len(x_train_small) // BATCH_SIZE
# Total 8 val images / 4 batch size = 2 steps
validation_steps = len(x_val_small) // BATCH_SIZE

# Force to 5 if calculation is different, but this should be 5
if steps_per_epoch != 5:
    print(f"Warning: Calculated steps {steps_per_epoch} != 5. Forcing to 5.")
    steps_per_epoch = 5

print(f"Steps per Epoch: {steps_per_epoch}")
print(f"Validation Steps: {validation_steps}")

# Update callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_qiskit_kidney_model_fast.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
    SimpleProgressCallback(steps_per_epoch, print_every_n_batches=1) # Print every batch
]

# Run the training
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    steps_per_epoch=steps_per_epoch,     # <-- Key change
    validation_steps=validation_steps,   # <-- Key change
    callbacks=callbacks,
    verbose=1
)

# ============================================================================
# 9. TRAINING HISTORY VISUALIZATION
# ============================================================================

def plot_training_history(history):
    """Plot training and validation metrics"""
    print("\n📈 TRAINING HISTORY")
    print("-" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Metrics (on Small Subset)', fontsize=16, fontweight='bold')
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0, 0].set_title('Model Accuracy'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 1].set_title('Model Loss'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)
    
    # Precision
    axes[1, 0].plot(history.history.get('precision', []), label='Train Precision', linewidth=2)
    axes[1, 0].plot(history.history.get('val_precision', []), label='Val Precision', linewidth=2)
    axes[1, 0].set_title('Model Precision'); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)
    
    # Recall
    axes[1, 1].plot(history.history.get('recall', []), label='Train Recall', linewidth=2)
    axes[1, 1].plot(history.history.get('val_recall', []), label='Val Recall', linewidth=2)
    axes[1, 1].set_title('Model Recall'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

plot_training_history(history)

# ============================================================================
# 10. (MODIFIED) MANUAL TEST SET PREPARATION (10 Images per Class)
# ============================================================================
print("\n🧪 PREPARING SMALL TEST SET (10 IMAGES PER CLASS)")
print("-" * 80)

def load_and_preprocess_test_image(image_path, target_size=(224, 224)):
    """Loads, resizes, and rescales a single image."""
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0 # Rescale
    return img

small_test_images = []
small_test_labels = []
class_indices = {'Cyst': 0, 'Normal': 1, 'Stone': 2, 'Tumor': 3}
print(f"Class indices: {class_indices}")

for class_name, label_idx in class_indices.items():
    class_path = DATASET_PATH / 'test' / class_name
    image_files = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
    
    test_samples_for_class = image_files[:10]
    print(f"Loading 10 test images for class: {class_name}")
    
    for img_path in test_samples_for_class:
        processed_img = load_and_preprocess_test_image(img_path, target_size=(IMG_SIZE, IMG_SIZE))
        small_test_images.append(processed_img)
        small_test_labels.append(label_idx)

# Convert lists to NumPy arrays
x_test_small = np.array(small_test_images)
y_test_small = np.array(small_test_labels)
y_test_small_categorical = tf.keras.utils.to_categorical(y_test_small, num_classes=NUM_CLASSES)

print(f"\nSmall test set created:")
print(f"  Images shape: {x_test_small.shape}")
print(f"  Labels shape: {y_test_small.shape}")


# ============================================================================
# 11. (MODIFIED) MODEL EVALUATION
# ============================================================================

print("\n🎯 MODEL EVALUATION (on 40 test images)")
print("-" * 80)

test_loss, test_acc, test_auc, test_precision, test_recall = model.evaluate(
    x_test_small, 
    y_test_small_categorical, 
    verbose=1
)

print(f"\n📊 SMALL TEST SET RESULTS:")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test AUC: {test_auc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7)
print(f"Test F1-Score: {f1_score:.4f}")

# ============================================================================
# 12. (MODIFIED) PREDICTIONS AND CONFUSION MATRIX
# ============================================================================

print("\n📊 PREDICTIONS AND CONFUSION MATRIX (on 40 test images)")
print("-" * 80)

y_pred_probs = model.predict(x_test_small, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = y_test_small

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
plt.title('Confusion Matrix - Qiskit Classifier (40 Test Images)', fontsize=16, fontweight='bold')
plt.ylabel('True Label'); plt.xlabel('Predicted Label'); plt.show()

print("\n📊 CLASSIFICATION REPORT (on 40 test images)")
print("-" * 80)
print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))

# ============================================================================
# 13. (MODIFIED) ROC CURVE AND AUC
# ============================================================================
print("\n📈 PLOTTING ROC CURVES (on 40 test images)")

def plot_roc_curves(y_true, y_pred_probs, classes):
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(len(classes)))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    
    for i, (class_name, color) in enumerate(zip(classes, colors)):
        if np.sum(y_true_bin[:, i]) > 0: # Check if there are positive samples
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
            roc_auc = auc(fpr, tpr)
            axes[i].plot(fpr, tpr, color=color, lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        else:
            axes[i].plot([0, 1], [0, 1], 'k--', lw=2, label='No positive samples')
            
        axes[i].plot([0, 1], [0, 1], 'k--', lw=2)
        axes[i].set_xlim([0.0, 1.0]); axes[i].set_ylim([0.0, 1.05])
        axes[i].set_xlabel('False Positive Rate'); axes[i].set_ylabel('True Positive Rate')
        axes[i].set_title(f'ROC Curve - {class_name}', fontweight='bold')
        axes[i].legend(loc="lower right"); axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

plot_roc_curves(y_true, y_pred_probs, CLASSES)

# ============================================================================
# 14. (MODIFIED) SAMPLE PREDICTIONS VISUALIZATION
# ============================================================================
print("\n🔍 SAMPLE PREDICTIONS (from 40 test images)")
print("-" * 80)

num_samples_to_show = min(len(x_test_small), 12)
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.ravel()

for i in range(num_samples_to_show):
    axes[i].imshow(x_test_small[i]) # Image is already rescaled 0-1
    true_label = CLASSES[y_true[i]]
    pred_label = CLASSES[y_pred[i]]
    confidence = np.max(y_pred_probs[i]) * 100
    
    color = 'green' if true_label == pred_label else 'red'
    axes[i].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%', 
                      color=color, fontweight='bold')
    axes[i].axis('off')

plt.suptitle('Qiskit Phase Shift Classifier - Small Set Predictions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================================
# 15. PER-CLASS METRICS
# ============================================================================
print("\n📊 PER-CLASS METRICS (on 40 test images)")
print("-" * 80)
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
metrics_df = pd.DataFrame({
    'Class': CLASSES, 'Precision': precision, 'Recall': recall,
    'F1-Score': f1, 'Support': support
})
print(metrics_df.to_string(index=False))

# ============================================================================
# 16. QUANTUM LAYER ANALYSIS
# ============================================================================
print("\n🔬 QUANTUM LAYER ANALYSIS")
print("-" * 80)
for layer in model.layers:
    if isinstance(layer, QiskitQuantumLayer):
        q_weights = layer.get_weights()[0]
        print(f"Quantum Layer: {layer.name}, Weight shape: {q_weights.shape}")
        try:
            q_weights_reshaped = q_weights.reshape((N_LAYERS, N_QUBITS, 3))
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            param_names = ['RY (1st)', 'RZ', 'RY (2nd)']
            for param_idx in range(3):
                im = axes[param_idx].imshow(q_weights_reshaped[:, :, param_idx], cmap='twilight', aspect='auto')
                axes[param_idx].set_title(f'Quantum Parameter: {param_names[param_idx]}', fontweight='bold')
                axes[param_idx].set_xlabel('Qubit'); axes[param_idx].set_ylabel('Layer')
                plt.colorbar(im, ax=axes[param_idx])
            plt.suptitle('Learned Qiskit Phase Shift Parameters', fontsize=14, fontweight='bold')
            plt.tight_layout(); plt.show()
        except ValueError as e:
            print(f"Could not reshape weights for visualization: {e}")

# ============================================================================
# 17. SAVE MODEL
# ============================================================================
print("\n💾 SAVING MODEL")
print("-" * 80)
model.save('qiskit_kidney_classifier_final_fast_test.h5')
print("✅ Model saved as 'qiskit_kidney_classifier_final_fast_test.h5'")

print("\n" + "=" * 80)
print("🎉 QISKIT PHASE SHIFT CLASSIFIER (FAST DEBUG) COMPLETE!")
print("=" * 80)
print(f"📊 Final Test Accuracy (on 40 images): {test_acc:.4f}")
print("=" * 80)