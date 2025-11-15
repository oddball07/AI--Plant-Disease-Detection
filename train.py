# src/train.py
from src.dataset_txt import make_dataset 
from src.model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import tensorflow as tf

def main():
    train_img_dir = "./train/images"
    train_lbl_dir = "./train/labels"
    valid_img_dir = "./valid/images"
    valid_lbl_dir = "./valid/labels"

    train_ds, label_to_index, index_to_label = make_dataset(train_img_dir, train_lbl_dir)
    valid_ds, _, _ = make_dataset(valid_img_dir, valid_lbl_dir, label_to_index)

    num_classes = len(label_to_index)
    print("Classes detected:", label_to_index)

    model = build_model(num_classes)
    model.summary()

    ckpt = ModelCheckpoint("best_model.h5", save_best_only=True, monitor="val_loss")
    rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
    early = EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)

    history = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=20,
        callbacks=[ckpt, rlrop, early]
    )

    model.save("final_model_20.h5")
    print("Model saved as final_model.h5!")

if __name__ == "__main__":
    main()
