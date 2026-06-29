"""
Pneumonia Detection CNN Model
Using Transfer Learning with MobileNetV2 as base
"""

import numpy as np
import os

# TensorFlow/Keras imports (optional - for actual training)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


def build_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Build CNN model using MobileNetV2 transfer learning.
    
    Architecture:
        - MobileNetV2 base (pretrained on ImageNet)
        - Global Average Pooling
        - Dense(256) + BatchNorm + Dropout(0.5)
        - Dense(128) + BatchNorm + Dropout(0.3)
        - Output Dense(1 or 2) with sigmoid/softmax
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not installed. Run: pip install tensorflow")

    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    # Freeze base initially
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)

    # Binary classification
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)
    return model, base_model


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 keras.metrics.AUC(name='auc'),
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    return model


def get_data_generators(train_dir, val_dir, test_dir,
                        img_size=(224, 224), batch_size=32):
    """Create augmented data generators for train/val/test."""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=img_size,
        batch_size=batch_size, class_mode='binary'
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=img_size,
        batch_size=batch_size, class_mode='binary', shuffle=False
    )
    test_gen = val_datagen.flow_from_directory(
        test_dir, target_size=img_size,
        batch_size=batch_size, class_mode='binary', shuffle=False
    )
    return train_gen, val_gen, test_gen


def train(data_dir='data/chest_xray', epochs=20, batch_size=32,
          save_path='models/pneumonia_model.h5'):
    """Full training pipeline with fine-tuning."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not installed.")

    train_dir = os.path.join(data_dir, 'train')
    val_dir   = os.path.join(data_dir, 'val')
    test_dir  = os.path.join(data_dir, 'test')

    train_gen, val_gen, test_gen = get_data_generators(
        train_dir, val_dir, test_dir, batch_size=batch_size
    )

    model, base_model = build_model()
    model = compile_model(model)

    callbacks = [
        keras.callbacks.ModelCheckpoint(save_path, save_best_only=True, monitor='val_auc', mode='max'),
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_auc', mode='max'),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss'),
    ]

    print("Phase 1: Training head layers...")
    history1 = model.fit(
        train_gen, epochs=10,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight={0: 1.0, 1: 1.5}  # Handle class imbalance
    )

    # Fine-tune top layers of base model
    print("Phase 2: Fine-tuning top layers...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc'),
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )

    history2 = model.fit(
        train_gen, epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight={0: 1.0, 1: 1.5}
    )

    # Evaluate
    print("\nEvaluating on test set...")
    results = model.evaluate(test_gen)
    print(f"Test Accuracy: {results[1]:.4f} | AUC: {results[2]:.4f}")

    return model, history1, history2


if __name__ == '__main__':
    train()