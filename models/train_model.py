"""
Train the Waste Classification CNN
------------------------------------
Transfer learning on top of MobileNetV2 (pretrained on ImageNet).

Expected dataset folder structure (put your own images here):

    dataset/
        organic/
            img1.jpg
            img2.jpg
            ...
        recyclable/
            img1.jpg
            ...
        hazardous/
            img1.jpg
            ...

Public datasets you can use to populate `dataset/`:
    - TrashNet (Kaggle)
    - Garbage Classification (Kaggle)
    - Waste Classification Data (Kaggle)

Usage:
    python models/train_model.py --data_dir dataset --epochs 15

After training, the model is saved to models/waste_model.h5 and will be
automatically picked up by waste_classifier.py / the Flask app.
"""

import os
import argparse


def build_model(num_classes, img_size=(224, 224)):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=img_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze base for initial training

    inputs = tf.keras.Input(shape=img_size + (3,))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def fine_tune(model, base_model, unfreeze_from=100):
    """Unfreeze the top layers of the base model for fine-tuning."""
    import tensorflow as tf
    base_model.trainable = True
    for layer in base_model.layers[:unfreeze_from]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train waste classification CNN")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Path to dataset folder")
    parser.add_argument("--epochs", type=int, default=15, help="Initial training epochs")
    parser.add_argument("--fine_tune_epochs", type=int, default=5, help="Fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    import tensorflow as tf

    img_size = (args.img_size, args.img_size)

    if not os.path.isdir(args.data_dir):
        raise SystemExit(
            f"Dataset directory '{args.data_dir}' not found.\n"
            f"Create it with subfolders: organic/, recyclable/, hazardous/ "
            f"each containing images of that class, then re-run this script."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=img_size,
        batch_size=args.batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=img_size,
        batch_size=args.batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    print("Detected classes:", class_names)

    # Data augmentation to reduce overfitting on small datasets
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])
    train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    model, base_model = build_model(num_classes=len(class_names), img_size=img_size)

    print("\n--- Phase 1: training classification head (base frozen) ---")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    print("\n--- Phase 2: fine-tuning top layers of MobileNetV2 ---")
    model = fine_tune(model, base_model)
    model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "waste_model.h5")
    model.save(out_path)
    print(f"\nModel saved to: {out_path}")

    # Save class order so predictions map to the right labels
    labels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_names.txt")
    with open(labels_path, "w") as f:
        f.write("\n".join(class_names))
    print(f"Class names saved to: {labels_path}")

    loss, acc = model.evaluate(val_ds)
    print(f"\nFinal validation accuracy: {acc*100:.2f}%")


if __name__ == "__main__":
    main()
