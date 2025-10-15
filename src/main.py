import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from src.xai import make_gradcam_heatmap, save_and_display_gradcam

# Set constants
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 32
DATA_DIR = 'COVID-19 Radiography Database'
MODEL_PATH = 'covid_detection_model.h5'

def main():
    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    # Model definition
    base_model = tf.keras.applications.ResNet50(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    predictions = tf.keras.layers.Dense(train_generator.num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=4, min_lr=1e-6),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True)
    ]

    # Training (skipped for testing)
    # history = model.fit(
    #     train_generator,
    #     epochs=5,
    #     validation_data=validation_generator,
    #     callbacks=callbacks
    # )

    # Load model for testing or use the initialized one
    if os.path.exists(MODEL_PATH):
        final_model = load_model(MODEL_PATH)
        print("Loaded pre-existing model.")
    else:
        final_model = model
        print("No pre-existing model found, using initialized model.")

    # Evaluate and save results
    loss, acc = final_model.evaluate(validation_generator, verbose=0)
    print(f"Validation accuracy (using {'loaded' if os.path.exists(MODEL_PATH) else 'initialized'} model): {acc*100:.2f}%")

    # Plot training history (skipped as training is skipped)
    # plot_history(history)

    # XAI: Generate Grad-CAM for a sample image
    # Find a sample image
    sample_img_path = os.path.join(DATA_DIR, 'covid/COVID-19 (122).png')

    # Find the last convolutional layer
    last_conv_layer_name = None
    for layer in reversed(final_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break

    if last_conv_layer_name:
        img_array = tf.keras.preprocessing.image.load_img(sample_img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = tf.keras.preprocessing.image.img_to_array(img_array)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

        heatmap = make_gradcam_heatmap(img_array, final_model, last_conv_layer_name)
        save_and_display_gradcam(sample_img_path, heatmap, cam_path='gradcam_output.jpg')
        print(f"Grad-CAM heatmap saved to gradcam_output.jpg")

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()

    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()

    plt.savefig('training_history.png')
    plt.show()

if __name__ == '__main__':
    main()