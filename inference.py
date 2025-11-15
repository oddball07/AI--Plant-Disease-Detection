import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
import joblib
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("="*70)
print("🌾 PLANT DISEASE DETECTION - INFERENCE")
print("="*70)


# ==========================================
# MODEL 1: CNN-ONLY (EfficientNetB0)
# ==========================================
class CNNPredictor:
    def __init__(self, model_path="best_model.h5"):
        print("\n📦 Loading CNN Model...")
        self.model = tf.keras.models.load_model(model_path)
        print(f"✅ CNN Model loaded from {model_path}")
        
    def predict(self, image_path):
        """Predict using CNN model"""
        # Read and preprocess image
        img = cv2.imread(image_path)
        if img is None:
            return None, None, "Error: Could not read image"
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (224, 224))
        img_preprocessed = preprocess_input(np.expand_dims(img_resized, axis=0).astype('float32'))
        
        # Predict
        predictions = self.model.predict(img_preprocessed, verbose=0)
        confidence = np.max(predictions[0])
        class_idx = np.argmax(predictions[0])
        
        return class_idx, confidence, predictions[0]


# ==========================================
# MODEL 2: HYBRID CNN + HHO + RF
# ==========================================
class HybridPredictor:
    def __init__(self, 
                 clf_path="models/hybrid_rf_hho.pkl",
                 features_path="models/selected_features.npy",
                 labels_path="models/label_to_index.txt"):
        print("\n📦 Loading Hybrid Model (CNN + HHO + Random Forest)...")
        
        # Load classifier
        self.clf = joblib.load(clf_path)
        print(f"✅ Random Forest classifier loaded")
        
        # Load selected features
        self.selected_features = np.load(features_path)
        print(f"✅ Selected features loaded ({len(self.selected_features)} features)")
        
        # Load label mapping
        self.label_to_index = {}
        self.index_to_label = {}
        with open(labels_path, 'r') as f:
            for line in f:
                idx, label = line.strip().split(': ')
                self.label_to_index[label] = int(idx)
                self.index_to_label[int(idx)] = label
        print(f"✅ Label mapping loaded ({len(self.label_to_index)} classes)")
        
        # Load feature extractor (EfficientNetB0)
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        self.feature_extractor = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D()
        ])
        print(f"✅ Feature extractor (EfficientNetB0) loaded")
    
    def predict(self, image_path):
        """Predict using Hybrid model"""
        # Read and preprocess image
        img = cv2.imread(image_path)
        if img is None:
            return None, None, "Error: Could not read image"
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (224, 224))
        img_preprocessed = preprocess_input(np.expand_dims(img_resized, axis=0).astype('float32'))
        
        # Extract features
        features = self.feature_extractor.predict(img_preprocessed, verbose=0)[0]
        selected_features = features[self.selected_features]
        
        # Predict
        class_idx = self.clf.predict(np.expand_dims(selected_features, axis=0))[0]
        confidence = np.max(self.clf.predict_proba(np.expand_dims(selected_features, axis=0))[0])
        
        return class_idx, confidence, self.clf.predict_proba(np.expand_dims(selected_features, axis=0))[0]


# ==========================================
# INFERENCE PIPELINE
# ==========================================
def predict_disease(image_path, use_hybrid=True):
    """Predict plant disease from image"""
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return
    
    print(f"\n{'='*70}")
    print(f"🖼️  Analyzing image: {os.path.basename(image_path)}")
    print(f"{'='*70}")
    
    try:
        # Load model on first use
        if not hasattr(predict_disease, 'cnn_model'):
            predict_disease.cnn_model = CNNPredictor("best_model.h5")
        if not hasattr(predict_disease, 'hybrid_model'):
            predict_disease.hybrid_model = HybridPredictor()
        
        # CNN Prediction
        print("\n🔍 CNN Model Prediction:")
        print("-" * 50)
        cnn_class, cnn_conf, cnn_probs = predict_disease.cnn_model.predict(image_path)
        
        if cnn_class is not None:
            print(f"   Class Index: {cnn_class}")
            print(f"   Confidence: {cnn_conf*100:.2f}%")
            
            # Show top 3 predictions
            top_3_indices = np.argsort(cnn_probs)[-3:][::-1]
            print(f"\n   Top 3 Predictions:")
            for rank, idx in enumerate(top_3_indices, 1):
                print(f"      {rank}. Class {idx}: {cnn_probs[idx]*100:.2f}%")
        
        # Hybrid Model Prediction
        if use_hybrid:
            print("\n🎯 Hybrid Model (CNN + HHO + RF) Prediction:")
            print("-" * 50)
            hybrid_class, hybrid_conf, hybrid_probs = predict_disease.hybrid_model.predict(image_path)
            
            if hybrid_class is not None:
                disease_name = predict_disease.hybrid_model.index_to_label.get(
                    hybrid_class, f"Class {hybrid_class}"
                )
                print(f"   Disease: {disease_name}")
                print(f"   Class Index: {hybrid_class}")
                print(f"   Confidence: {hybrid_conf*100:.2f}%")
                
                # Show top 3 predictions
                top_3_indices = np.argsort(hybrid_probs)[-3:][::-1]
                print(f"\n   Top 3 Predictions:")
                for rank, idx in enumerate(top_3_indices, 1):
                    disease_name = predict_disease.hybrid_model.index_to_label.get(
                        idx, f"Class {idx}"
                    )
                    print(f"      {rank}. {disease_name}: {hybrid_probs[idx]*100:.2f}%")
        
        print(f"\n{'='*70}\n")
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()


def batch_predict(image_dir, use_hybrid=True):
    """Predict on all images in a directory"""
    print(f"\n📁 Batch Prediction on directory: {image_dir}")
    print("="*70)
    
    if not os.path.isdir(image_dir):
        print(f"❌ Error: Directory not found at {image_dir}")
        return
    
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(Path(image_dir).glob(ext))
    
    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images\n")
    
    for image_path in image_files[:5]:  # Limit to first 5 images
        predict_disease(str(image_path), use_hybrid)


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Plant Disease Detection Inference")
    parser.add_argument(
        "--image", 
        type=str, 
        default="test/CommonRust1.JPG",
        help="Path to image file for prediction"
    )
    parser.add_argument(
        "--batch", 
        type=str,
        help="Path to directory for batch prediction"
    )
    parser.add_argument(
        "--cnn-only",
        action="store_true",
        help="Use only CNN model (skip hybrid model)"
    )
    
    args = parser.parse_args()
    
    # Batch or Single prediction
    if args.batch:
        batch_predict(args.batch, use_hybrid=not args.cnn_only)
    else:
        predict_disease(args.image, use_hybrid=not args.cnn_only)
