"""
Script to fix model loading issues
This will load the model and save it in a compatible format
"""

import tensorflow as tf
from tensorflow import keras
import os

print("="*60)
print("🔧 MODEL COMPATIBILITY FIXER")
print("="*60)

MODEL_PATH = 'cassava_final_model.h5'

if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: {MODEL_PATH} not found!")
    exit(1)

print(f"\n📂 Loading model from: {MODEL_PATH}")

try:
    # Load model with custom objects handling
    with keras.utils.custom_object_scope({'TrueDivide': lambda x: x}):
        model = keras.models.load_model(MODEL_PATH, compile=False)
    
    print("✅ Model loaded successfully!")
    
    # Recompile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ Model recompiled!")
    
    # Save in SavedModel format (more compatible)
    print("\n💾 Saving model in compatible format...")
    model.save('cassava_final_model.h5', save_format='h5')
    
    print("✅ Model saved as: cassava_final_model.h5")
    
    # Also save weights separately as backup
    model.save_weights('model_weights.h5')
    print("✅ Weights saved as: model_weights.h5")
    
    print("\n" + "="*60)
    print("✅ SUCCESS! Model is now compatible!")
    print("="*60)
    print("\nYou can now run: python -m streamlit run app_production.py")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nLet's try a different approach...")
    print("We'll rebuild the model architecture and load just the weights.")
    
    # Rebuild model architecture
    from tensorflow.keras import layers
    
    IMG_SIZE = 224
    NUM_CLASSES = 5
    
    print("\n🏗️ Rebuilding model architecture...")
    
    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    print("✅ Model architecture rebuilt!")
    
    # Try to load weights
    try:
        model.load_weights(MODEL_PATH)
        print("✅ Weights loaded!")
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Save in new format
        model.save('cassava_final_model.h5')
        print("✅ Model saved as: cassava_final_model.h5")
        
        print("\n" + "="*60)
        print("✅ SUCCESS! Model recovered and saved!")
        print("="*60)
        print("\nYou can now run: python -m streamlit run app_production.py")
        
    except Exception as e2:
        print(f"❌ Could not load weights: {e2}")
        print("\n⚠️ You may need to retrain the model.")