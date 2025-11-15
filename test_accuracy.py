"""
Test Model Accuracy on Validation Dataset
Shows: Accuracy, Precision, Recall, F1-Score
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from src.dataset_txt import make_dataset
import yaml

def load_label_mapping():
    """Load class names from data.yaml"""
    with open('data.yaml', 'r') as f:
        data = yaml.safe_load(f)
    names = data.get('names', [])
    # Convert list to dict if needed
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return names

def test_model(model_path, img_dir, lbl_dir):
    """Test model on validation/test dataset"""
    print(f"\n{'='*60}")
    print(f"Testing Model: {model_path}")
    print(f"{'='*60}\n")
    
    # Load model
    try:
        if model_path.endswith('.h5'):
            model = tf.keras.models.load_model(model_path)
        else:
            model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded: {model_path}\n")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Load dataset
    print(f"🔹 Loading validation data from: {img_dir}")
    ds, label_to_index, index_to_label = make_dataset(img_dir, lbl_dir)
    
    # Get class names
    class_names = load_label_mapping()
    print(f"✅ Loaded {len(label_to_index)} classes\n")
    
    # Collect predictions and ground truth
    all_predictions = []
    all_ground_truth = []
    sample_count = 0
    
    print("🔹 Making predictions on validation set...")
    for images, labels in ds:
        predictions = model.predict(images, verbose=0)
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(labels.numpy(), axis=1)
        
        all_predictions.extend(pred_classes)
        all_ground_truth.extend(true_classes)
        sample_count += len(images)
        print(f"   Processed {sample_count} samples...", end='\r')
    
    print(f"\n✅ Processed {sample_count} samples total\n")
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_ground_truth = np.array(all_ground_truth)
    
    # Calculate metrics
    accuracy = accuracy_score(all_ground_truth, all_predictions)
    precision = precision_score(all_ground_truth, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_ground_truth, all_predictions, average='weighted', zero_division=0)
    f1 = f1_score(all_ground_truth, all_predictions, average='weighted', zero_division=0)
    
    # Print results
    print(f"{'='*60}")
    print(f"📊 ACCURACY RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall:    {recall*100:.2f}%")
    print(f"F1-Score:  {f1*100:.2f}%")
    print(f"{'='*60}\n")
    
    # Detailed classification report
    print("📋 DETAILED CLASSIFICATION REPORT:\n")
    report = classification_report(
        all_ground_truth, 
        all_predictions,
        target_names=[class_names.get(i, f"Class_{i}") for i in range(len(label_to_index))],
        zero_division=0
    )
    print(report)
    
    # Per-class accuracy
    print(f"\n{'='*60}")
    print("📈 PER-CLASS ACCURACY:")
    print(f"{'='*60}\n")
    
    for class_id in sorted(label_to_index.values()):
        class_mask = all_ground_truth == class_id
        if np.sum(class_mask) > 0:
            class_accuracy = accuracy_score(
                all_ground_truth[class_mask], 
                all_predictions[class_mask]
            )
            class_name = class_names.get(class_id, f"Class_{class_id}")
            print(f"{class_name:30s}: {class_accuracy*100:6.2f}% ({np.sum(class_mask)} samples)")
    
    print(f"\n{'='*60}\n")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def main():
    print("\n🚀 MODEL ACCURACY TEST SUITE\n")
    
    # Test data paths
    valid_img_dir = "./valid/images"
    valid_lbl_dir = "./valid/labels"
    
    # Check if validation data exists
    if not os.path.exists(valid_img_dir):
        print(f"❌ Validation images not found at: {valid_img_dir}")
        return
    
    # Test models
    models_to_test = [
        "best_model.h5",
        "final_model.h5",
        "best_model_fast.h5",
        "best_model_improved.h5"
    ]
    
    results = {}
    
    for model_path in models_to_test:
        if os.path.exists(model_path):
            print(f"\n🔍 Found: {model_path}")
            result = test_model(model_path, valid_img_dir, valid_lbl_dir)
            if result:
                results[model_path] = result
        else:
            print(f"⏭️  Skipping (not found): {model_path}")
    
    # Summary comparison
    if len(results) > 1:
        print(f"\n{'='*60}")
        print("📊 MODEL COMPARISON SUMMARY")
        print(f"{'='*60}\n")
        print(f"{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print(f"{'-'*78}")
        
        for model_name, metrics in results.items():
            print(f"{model_name:<30} {metrics['accuracy']*100:>10.2f}% {metrics['precision']*100:>10.2f}% {metrics['recall']*100:>10.2f}% {metrics['f1']*100:>10.2f}%")
        
        print(f"\n{'='*60}\n")
        
        # Find best model
        best_model = max(results, key=lambda x: results[x]['accuracy'])
        best_accuracy = results[best_model]['accuracy']
        print(f"🏆 BEST MODEL: {best_model} with {best_accuracy*100:.2f}% accuracy\n")

if __name__ == "__main__":
    main()
