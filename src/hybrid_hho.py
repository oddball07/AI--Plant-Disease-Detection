import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Add parent directory to path to allow imports from root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import build_model
from src.dataset_txt import make_dataset

print("🚀 Script started!")


# ---------------------------
# STEP 1: FEATURE EXTRACTION
# ---------------------------
def extract_features(img_dir, lbl_dir, label_to_index):
    print("🔹 Extracting CNN features...")
    ds, _, _ = make_dataset(img_dir, lbl_dir, label_to_index)

    # Load pre-trained EfficientNetB0 as feature extractor
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Add pooling to convert spatial features to vector
    feature_extractor = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D()
    ])

    features, labels = [], []
    for imgs, lbls in ds:
        feats = feature_extractor.predict(imgs, verbose=0)
        features.append(feats)
        labels.append(lbls)

    X = np.vstack(features)
    y = np.vstack(labels)
    print(f"✅ Extracted features shape: {X.shape}")
    return X, y


# -----------------------------------
# STEP 2: HARRIS HAWKS OPTIMIZATION
# -----------------------------------
def hho_feature_selection(X, y, num_agents=6, max_iter=10):
    print("🦅 Starting Harris Hawks Optimization...")
    num_features = X.shape[1]
    hawks = np.random.randint(0, 2, (num_agents, num_features))
    fitness = np.zeros(num_agents)

    def evaluate(agent):
        selected = np.where(agent == 1)[0]
        if len(selected) == 0:
            return 1.0  # bad fitness
        X_sel = X[:, selected]
        X_train, X_val, y_train, y_val = train_test_split(X_sel, np.argmax(y, axis=1), test_size=0.2)
        clf = SVC(kernel='linear')
        clf.fit(X_train, y_train)
        acc = clf.score(X_val, y_val)
        return 1 - acc  # minimize error

    for i in range(num_agents):
        fitness[i] = evaluate(hawks[i])

    for t in range(max_iter):
        best_idx = np.argmin(fitness)
        best_agent = hawks[best_idx].copy()

        for i in range(num_agents):
            E = 2 * (1 - t / max_iter) * (np.random.rand() - 0.5)
            if abs(E) >= 1:
                rand_agent = hawks[np.random.randint(num_agents)]
                hawks[i] = np.logical_xor(rand_agent, np.random.rand(num_features) < 0.05).astype(int)
            else:
                hawks[i] = np.logical_xor(best_agent, np.random.rand(num_features) < 0.05).astype(int)

            fitness[i] = evaluate(hawks[i])

        print(f"Iter {t+1}/{max_iter} | Best acc so far: {1 - np.min(fitness):.4f}")

    best_agent = hawks[np.argmin(fitness)]
    best_features = np.where(best_agent == 1)[0]
    print(f"✅ Selected {len(best_features)} / {num_features} features")
    return best_features


# -------------------------------
# STEP 3: FINAL CLASSIFIER (SVM)
# -------------------------------
def train_final_classifier(X, y, selected_features):
    print("🎯 Training final SVM classifier...")
    X_sel = X[:, selected_features]
    clf = SVC(kernel='rbf')
    clf.fit(X_sel, np.argmax(y, axis=1))
    print("✅ Final classifier trained!")
    return clf


# -------------------------------
# STEP 4: MAIN PIPELINE
# -------------------------------
def main():
    train_img_dir = "./train/images"
    train_lbl_dir = "./train/labels"

    # 1️⃣ Load dataset and labels
    train_ds, label_to_index, index_to_label = make_dataset(train_img_dir, train_lbl_dir)

    # 2️⃣ Extract CNN features
    X, y = extract_features(train_img_dir, train_lbl_dir, label_to_index)

    # 3️⃣ Optimize features with HHO
    selected_features = hho_feature_selection(X, y, num_agents=6, max_iter=8)

    # 4️⃣ Train final classifier
    clf = train_final_classifier(X, y, selected_features)

    # 5️⃣ Save everything
    os.makedirs("models", exist_ok=True)
    np.save("models/selected_features.npy", selected_features)
    import joblib
    joblib.dump(clf, "models/hybrid_svm.pkl")

    print("\n✅ Hybrid CNN + HHO model built successfully!")
    print("Saved in /models folder.")


if __name__ == "__main__":
    main()
