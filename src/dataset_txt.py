import os
import tensorflow as tf
import numpy as np

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def load_image_label_pairs(images_dir, labels_dir):
    """Pairs each image with its corresponding label text file."""
    image_paths, labels = [], []
    for img_name in os.listdir(images_dir):
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            base_name = os.path.splitext(img_name)[0]
            label_file = os.path.join(labels_dir, base_name + ".txt")
            if os.path.exists(label_file):
                with open(label_file, "r") as f:
                    label_line = f.readline().strip()
                    # Extract class ID from YOLO format (first number)
                    if label_line:  # Check if file is not empty
                        class_id = label_line.split()[0]
                        image_paths.append(os.path.join(images_dir, img_name))
                        labels.append(class_id)
                    else:
                        print(f"[Warning] Empty label file for {img_name}")
            else:
                print(f"[Warning] Missing label for {img_name}")
    return image_paths, labels

def make_dataset(images_dir, labels_dir, label_to_index=None):
    """Creates TensorFlow dataset (X, y) from image and label folders."""
    image_paths, labels = load_image_label_pairs(images_dir, labels_dir)
    
    # If no images found, return empty dataset
    if not image_paths:
        print(f"[Warning] No images with labels found in {images_dir}")
        return None, label_to_index, None
    
    unique_labels = sorted(set(labels))
    
    if label_to_index is None:
        label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
    index_to_label = {v: k for k, v in label_to_index.items()}

    y_indices = [label_to_index[label] for label in labels]

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    label_ds = tf.data.Dataset.from_tensor_slices(
        tf.one_hot(y_indices, depth=len(label_to_index))
    )

    def load_and_preprocess(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.keras.applications.efficientnet.preprocess_input(img)
        return img

    image_ds = path_ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = tf.data.Dataset.zip((image_ds, label_ds))
    ds = ds.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return ds, label_to_index, index_to_label
