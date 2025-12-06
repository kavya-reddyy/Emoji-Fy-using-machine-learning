# train_image_emojify.py
import os
import argparse
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

def build_model(num_classes, input_shape=(224,224,3), dropout=0.3):
    base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout)(x)
    preds = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=preds)
    # freeze base
    for layer in base.layers:
        layer.trainable = False
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data", help="data/train and data/val directories")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", type=str, default="image_emojify.h5")
    args = parser.parse_args()
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    # ImageDataGenerators
    train_gen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   horizontal_flip=True)
    val_gen = ImageDataGenerator(rescale=1./255)

    train_it = train_gen.flow_from_directory(train_dir, target_size=(224,224), batch_size=args.batch_size, class_mode='categorical')
    val_it = val_gen.flow_from_directory(val_dir, target_size=(224,224), batch_size=args.batch_size, class_mode='categorical')

    num_classes = len(train_it.class_indices)
    print("Detected classes:", train_it.class_indices)

    model = build_model(num_classes)
    model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        ModelCheckpoint(args.out, save_best_only=True, monitor='val_accuracy', mode='max'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
    ]
    model.fit(train_it, validation_data=val_it, epochs=args.epochs, callbacks=callbacks)
    print("Training finished. Best model saved to", args.out)

if __name__ == "__main__":
    main()
