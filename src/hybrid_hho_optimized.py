import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import build_model
from src.dataset_txt import make_dataset

print("🚀 Hybrid CNN + Random Forest Model started!")


# ---------------------------
# STEP 1: FEATURE EXTRACTION (Batch-wise)
# ---------------------------
def extract_features_batched(img_dir, lbl_dir, label_to_index, max_samples=2000):
    """Extract CNN features in batches to avoid memory overflow"""
    print("🔹 Extracting CNN features in batches...")
    ds, _, _ = make_dataset(img_dir, lbl_dir, label_to_index)

    # Load pre-trained EfficientNetB0 as feature extractor
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    feature_extractor = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D()
    ])

    features, labels = [], []
    sample_count = 0
    
    for imgs, lbls in ds:
        if sample_count >= max_samples:
            print(f"⚠️  Reached max samples limit ({max_samples}). Stopping feature extraction.")
            break
            
        feats = feature_extractor.predict(imgs, verbose=0)
        features.append(feats)
        labels.append(lbls)
        sample_count += len(imgs)
        print(f"   Processed {sample_count} samples...")

    X = np.vstack(features)
    y = np.vstack(labels)
    print(f"✅ Extracted features shape: {X.shape}")
    return X, y


# -----------------------------------
# STEP 2: HARRIS HAWKS OPTIMIZATION (Feature Selection)
# -----------------------------------
def hho_feature_selection(X, y, num_agents=5, max_iter=5):
    """
    Simplified Harris Hawks Optimization for feature selection.
    Selects best features using SVM evaluation.
    """
    print("🦅 Starting Harris Hawks Optimization for feature selection...")
    num_features = X.shape[1]
    hawks = np.random.randint(0, 2, (num_agents, num_features))
    
    # Ensure at least one feature per hawk
    for i in range(num_agents):
        if np.sum(hawks[i]) == 0:
            hawks[i][np.random.randint(num_features)] = 1
    
    fitness = np.zeros(num_agents)

    def evaluate_features(agent):
        """Evaluate feature selection using Random Forest"""
        selected = np.where(agent == 1)[0]
        if len(selected) == 0:
            return 1.0  # bad fitness
        
        X_sel = X[:, selected]
        X_train, X_val, y_train, y_val = train_test_split(
            X_sel, np.argmax(y, axis=1), test_size=0.2, random_state=42
        )
        
        clf = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)
        acc = clf.score(X_val, y_val)
        
        return 1 - acc  # minimize error

    # Evaluate initial population
    print("Evaluating initial population...")
    for i in range(num_agents):
        fitness[i] = evaluate_features(hawks[i])
        print(f"  Agent {i+1}: {len(np.where(hawks[i] == 1)[0])} features, accuracy: {1 - fitness[i]:.4f}")

    # Main HHO loop
    for t in range(max_iter):
        print(f"\n🔄 Iteration {t+1}/{max_iter}")
        best_idx = np.argmin(fitness)
        best_agent = hawks[best_idx].copy()
        best_acc = 1 - fitness[best_idx]
        
        print(f"   Best accuracy: {best_acc:.4f} | Selected features: {len(np.where(best_agent == 1)[0])}")

        for i in range(num_agents):
            # Harris Hawks exploration/exploitation
            E = 2 * (1 - t / max_iter) * (np.random.rand() - 0.5)
            
            if abs(E) >= 1:
                # Exploration phase
                rand_agent = hawks[np.random.randint(num_agents)]
                hawks[i] = np.logical_xor(rand_agent, np.random.rand(num_features) < 0.1).astype(int)
            else:
                # Exploitation phase
                hawks[i] = np.logical_xor(best_agent, np.random.rand(num_features) < 0.1).astype(int)
            
            # Ensure at least one feature selected
            if np.sum(hawks[i]) == 0:
                hawks[i][np.random.randint(num_features)] = 1
            
            fitness[i] = evaluate_features(hawks[i])

    best_agent = hawks[np.argmin(fitness)]
    best_features = np.where(best_agent == 1)[0]
    best_acc = 1 - np.min(fitness)
    
    print(f"\n✅ HHO Complete!")
    print(f"   Selected {len(best_features)} / {num_features} features")
    print(f"   Best Accuracy: {best_acc:.4f}")
    return best_features


# ------------------------------------
# STEP 3: FINAL CLASSIFIER (Random Forest)
# ------------------------------------
def train_final_classifier(X, y, selected_features):
    """Train final Random Forest classifier on selected features"""
    print("🎯 Training final Random Forest classifier...")
    X_sel = X[:, selected_features]
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=15)
    clf.fit(X_sel, np.argmax(y, axis=1))
    
    # Evaluate on training data
    train_acc = clf.score(X_sel, np.argmax(y, axis=1))
    print(f"✅ Final classifier trained! Training Accuracy: {train_acc:.4f}")
    return clf


# ------------------------------------
# STEP 4: MAIN PIPELINE
# ------------------------------------
def main():
    train_img_dir = "./train/images"
    train_lbl_dir = "./train/labels"

    # 1️⃣ Load dataset and labels
    train_ds, label_to_index, index_to_label = make_dataset(train_img_dir, train_lbl_dir)
    
    if train_ds is None:
        print("❌ No training data found!")
        return

    # 2️⃣ Extract CNN features (limited to avoid memory issues)
    X, y = extract_features_batched(train_img_dir, train_lbl_dir, label_to_index, max_samples=1500)

    # 3️⃣ Optimize features with HHO
    selected_features = hho_feature_selection(X, y, num_agents=5, max_iter=4)

    # 4️⃣ Train final classifier
    clf = train_final_classifier(X, y, selected_features)

    # 5️⃣ Save everything
    os.makedirs("models", exist_ok=True)
    np.save("models/selected_features.npy", selected_features)
    joblib.dump(clf, "models/hybrid_rf_hho.pkl")
    
    with open("models/label_to_index.txt", "w") as f:
        for label, idx in label_to_index.items():
            f.write(f"{idx}: {label}\n")

    print("\n" + "="*60)
    print("✅ Hybrid CNN + HHO + Random Forest Model Built Successfully!")
    print("="*60)
    print(f"📊 Model Configuration:")
    print(f"   - Base Feature Extractor: EfficientNetB0")
    print(f"   - Feature Selection: Harris Hawks Optimization")
    print(f"   - Classifier: Random Forest (100 trees)")
    print(f"   - Selected Features: {len(selected_features)}")
    print(f"   - Number of Classes: {len(label_to_index)}")
    print(f"\n💾 Models saved in /models folder:")
    print(f"   - hybrid_rf_hho.pkl (classifier)")
    print(f"   - selected_features.npy (feature indices)")
    print(f"   - label_to_index.txt (label mapping)")


if __name__ == "__main__":
    main()
