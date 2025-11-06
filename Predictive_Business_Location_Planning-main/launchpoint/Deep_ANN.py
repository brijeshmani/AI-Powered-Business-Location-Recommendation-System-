import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_enhanced_ann_model():
    print("Starting enhanced ANN model training...")
    
    try:
        # Load prepared data
        print("Loading prepared data...")
        X = pd.read_csv("X_features.csv")
        y = pd.read_csv("y_labels.csv").values.ravel()
        
        print(f"Features loaded: {X.shape}")
        print(f"Labels loaded: {y.shape}")
        
        # Check for class imbalance
        unique, counts = np.unique(y, return_counts=True)
        print(f"\n Class distribution:")
        for i, (class_val, count) in enumerate(zip(unique, counts)):
            print(f"  Class {class_val}: {count} ({count/len(y)*100:.1f}%)")
        
        # Calculate class weights for imbalanced dataset
        class_weight = {0: len(y)/(2*counts[0]), 1: len(y)/(2*counts[1])} if len(counts) > 1 else None
        print(f" Class weights: {class_weight}")
        
        # Feature scaling
        print("\n Scaling features...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Save scaler for later use
        joblib.dump(scaler, 'feature_scaler.pkl')
        print("Feature scaler saved as feature_scaler.pkl")
        
        # Train-validation-test split
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        print(f"\n Data split:")
        print(f"  Training: {X_train.shape[0]} samples")
        print(f"  Validation: {X_val.shape[0]} samples")
        print(f"  Test: {X_test.shape[0]} samples")
        
        # Build enhanced ANN model
        print("\n Building enhanced ANN architecture...")
        model = Sequential([
            # Input layer with batch normalization
            Dense(256, input_dim=X_train.shape[1], activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Hidden layers with decreasing neurons
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.1),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        # Compile with custom optimizer
        optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print("Model compiled successfully")
        print(f"Total parameters: {model.count_params():,}")
        
        # Model summary
        print("\n Model Architecture:")
        model.summary()
        
        # Enhanced callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_model.keras',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Training
        print("\n Training model...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=64,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1
        )
        
        # Load best model
        model.load_weights('best_model.keras')
        
        # Evaluation
        print("\n Evaluating model performance...")
        
        # Predictions
        y_pred_proba = model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).ravel()
        
        # Metrics
        test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\n Test Results:")
        print(f"  Accuracy: {test_accuracy:.4f}")
        print(f"  Precision: {test_precision:.4f}")
        print(f"  Recall: {test_recall:.4f}")
        print(f"  F1-Score: {2 * (test_precision * test_recall) / (test_precision + test_recall):.4f}")
        
        # ROC-AUC Score
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            print(f"  ROC-AUC: {roc_auc:.4f}")
        except:
            print("  ROC-AUC: Unable to calculate")
        
        # Detailed classification report
        print("\n Detailed Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n Confusion Matrix:")
        print(cm)
        
        # Plot training history
        plot_training_history(history)
        
        # Plot confusion matrix
        plot_confusion_matrix(cm, ['Failure', 'Success'])
        
        # Plot ROC curve
        if len(np.unique(y_test)) > 1:
            plot_roc_curve(y_test, y_pred_proba)
        
        # Save final model and metadata
        model.save("business_location_ann_enhanced.keras")
        print("\n Model saved as business_location_ann_enhanced.keras")
        
        # Save model metadata
        metadata = {
            'model_type': 'Enhanced ANN',
            'input_features': X.shape[1],
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'roc_auc': float(roc_auc) if 'roc_auc' in locals() else None,
            'training_samples': X_train.shape[0],
            'feature_names': list(X.columns)
        }
        
        pd.DataFrame([metadata]).to_csv('model_metadata.csv', index=False)
        print(" Model metadata saved as model_metadata.csv")
        
        return model, history, scaler
        
    except Exception as e:
        print(f"Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

def plot_training_history(history):
    """Plot training history"""
    plt.figure(figsize=(15, 5))
    
    # Plot accuracy
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Plot loss
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot learning rate
    plt.subplot(1, 3, 3)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], label='Learning Rate')
        plt.title('Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(cm, class_names):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curve(y_true, y_pred_proba):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    model, history, scaler = train_enhanced_ann_model()
    
    if model is not None:
        print("\n Training completed successfully!")
        print("\n Generated files:")
        print("  - business_location_ann_enhanced.keras: Trained model")
        print("  - feature_scaler.pkl: Feature scaler")
        print("  - model_metadata.csv: Model performance metrics")
        print("  - training_history.png: Training progress plots")
        print("  - confusion_matrix.png: Confusion matrix visualization")
        print("  - roc_curve.png: ROC curve visualization")
    else:
        print("\n Training failed! Please check the error messages above.")
