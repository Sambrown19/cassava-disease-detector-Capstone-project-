"""
Fixed Training script for Cassava Disease Classification
Compatible with TensorFlow 2.20+ and Python 3.13
Removes the problematic MobileNetV2 preprocessing layer
"""

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
AUTOTUNE = tf.data.AUTOTUNE

print("="*60)
print("🌿 CASSAVA DISEASE CLASSIFICATION - TRAINING (FIXED)")
print("="*60)

# Load dataset
print("\n📊 Loading dataset...")
(ds_train, ds_validation, ds_test), ds_info = tfds.load(
    'cassava',
    split=['train', 'validation', 'test'],
    with_info=True,
    as_supervised=True
)

# Get class names
class_names = ds_info.features['label'].names
num_classes = len(class_names)

print(f"✅ Dataset loaded!")
print(f"Training samples: {ds_info.splits['train'].num_examples}")
print(f"Validation samples: {ds_info.splits['validation'].num_examples}")
print(f"Test samples: {ds_info.splits['test'].num_examples}")
print(f"Classes: {class_names}")

# Preprocessing function - FIXED to avoid TrueDivide layer
def preprocess(image, label):
    """Resize and normalize images - compatible with TF 2.20"""
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    # Normalize to [-1, 1] range (MobileNetV2 expects this)
    image = tf.cast(image, tf.float32)
    image = (image / 127.5) - 1.0  # Scale to [-1, 1]
    return image, label

def augment(image, label):
    """Data augmentation for training"""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    # Ensure values stay in [-1, 1] range
    image = tf.clip_by_value(image, -1.0, 1.0)
    return image, label

# Prepare datasets
print("\n🔄 Preparing datasets...")

ds_train = (ds_train
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .map(augment, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

ds_validation = (ds_validation
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .cache()
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

ds_test = (ds_test
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE))

print("✅ Datasets prepared!")

# Build model - FIXED without preprocessing layer
print("\n🏗️ Building model...")

base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build model WITHOUT the problematic preprocess_input layer
model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model built!")
print(f"Total parameters: {model.count_params():,}")

# Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        'best_model_fixed.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train
print(f"\n🚀 Starting training for {EPOCHS} epochs...")
print("This will take 1-2 hours...")
print("="*60)

history = model.fit(
    ds_train,
    validation_data=ds_validation,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("\n✅ Training completed!")

# Save final model
model.save('cassava_final_model.h5')
print("💾 Model saved as 'cassava_final_model.h5'")

# Evaluate on test set
print("\n📊 Evaluating on test set...")
test_loss, test_accuracy = model.evaluate(ds_test)
print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Plot training history
print("\n📈 Creating training plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_fixed.png', dpi=300, bbox_inches='tight')
print("📊 Training history saved as 'training_history_fixed.png'")
plt.close()

# Save training summary
with open('training_summary.txt', 'w') as f:
    f.write("Cassava Disease Classification - Training Summary\n")
    f.write("="*60 + "\n\n")
    f.write(f"Model: MobileNetV2 (Transfer Learning) - TF 2.20 Compatible\n")
    f.write(f"Total Parameters: {model.count_params():,}\n")
    f.write(f"Training Samples: {ds_info.splits['train'].num_examples}\n")
    f.write(f"Validation Samples: {ds_info.splits['validation'].num_examples}\n")
    f.write(f"Test Samples: {ds_info.splits['test'].num_examples}\n")
    f.write(f"Epochs Trained: {len(history.history['accuracy'])}\n")
    f.write(f"Final Train Accuracy: {history.history['accuracy'][-1]*100:.2f}%\n")
    f.write(f"Final Val Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%\n")
    f.write(f"Test Accuracy: {test_accuracy*100:.2f}%\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")

# Test loading the model
print("\n🧪 Testing model loading...")
try:
    test_model = keras.models.load_model('cassava_final_model.h5')
    print("✅ Model loads successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")

print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print("\n📁 Files created:")
print("   - cassava_final_model.h5 (trained model)")
print("   - best_model_fixed.h5 (best checkpoint)")
print("   - training_history_fixed.png (plots)")
print("   - training_summary.txt (summary)")
print("\n🎯 Next step:")
print("   Run: python -m streamlit run app_production.py")
print("\n✨ Your model is ready to use!")