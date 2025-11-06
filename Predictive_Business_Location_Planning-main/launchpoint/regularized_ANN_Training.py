import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l1, l2, l1_l2
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_regularized_ann_model():
    
    print("Starting regularized ANN model training...")
    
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
        
        # Feature scaling
        print("\n Scaling features...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Save scaler for later use
        joblib.dump(scaler, 'regularized_feature_scaler.pkl')
        print("Feature scaler saved as regularized_feature_scaler.pkl")
        
        # Train-validation-test split
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        print(f"\n Data split:")
        print(f"Training: {X_train.shape[0]} samples")
        print(f"Validation: {X_val.shape[0]} samples")
        print(f"Test: {X_test.shape[0]} samples")
        
        # Build regularized ANN model
        print("\n Building regularized ANN architecture...")
        model = Sequential([
            # Input layer with L2 regularization
            Dense(128, 
                  input_dim=X_train.shape[1], 
                  activation='relu',
                  kernel_regularizer=l2(0.001),
                  bias_regularizer=l2(0.001)),
            Dropout(0.3),
            
            # First hidden layer with L1-L2 regularization
            Dense(64, 
                  activation='relu',
                  kernel_regularizer=l1_l2(l1=0.0005, l2=0.0005),
                  bias_regularizer=l2(0.001)),
            Dropout(0.4),
            
            # Second hidden layer with L2 regularization
            Dense(32, 
                  activation='relu',
                  kernel_regularizer=l2(0.001),
                  bias_regularizer=l2(0.001)),
            Dropout(0.3),
            
            # Third hidden layer with L1 regularization
            Dense(16, 
                  activation='relu',
                  kernel_regularizer=l1(0.0005)),
            Dropout(0.2),
            
            # Output layer with light regularization
            Dense(1, 
                  activation='sigmoid',
                  kernel_regularizer=l2(0.0001))
        ])
        
        # Compile with optimizer
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print("Model compiled successfully")
        print(f"Total parameters: {model.count_params():,}")
        
        # Model summary
        print("\nModel Architecture:")
        model.summary()
        
        # Print regularization details
        print("\n Regularization Configuration:")
        print("  - Layer 1: L2 regularization (0.001)")
        print("  - Layer 2: L1-L2 regularization (L1=0.0005, L2=0.0005)")
        print("  - Layer 3: L2 regularization (0.001)")
        print("  - Layer 4: L1 regularization (0.0005)")
        print("  - Output: L2 regularization (0.0001)")
        print("  - Dropout rates: 0.3, 0.4, 0.3, 0.2")
        
        # Callbacks for regularized training
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        # Training
        print("\n Training regularized model...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=80,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluation
        print("\n Evaluating model performance...")
        
        # Predictions
        y_pred_proba = model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).ravel()
        
        # Metrics
        test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)
        
        # Calculate F1 score
        f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall) if (test_precision + test_recall) > 0 else 0
        
        print(f"\n Test Results:")
        print(f"  Accuracy: {test_accuracy:.4f}")
        print(f"  Precision: {test_precision:.4f}")
        print(f"  Recall: {test_recall:.4f}")
        print(f"  F1-Score: {f1_score:.4f}")
        print(f"  Loss: {test_loss:.4f}")
        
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
        
        # Check for overfitting
        final_train_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        overfitting_indicator = final_val_loss - final_train_loss
        
        print(f"\n Overfitting Analysis:")
        print(f"  Final training loss: {final_train_loss:.4f}")
        print(f"  Final validation loss: {final_val_loss:.4f}")
        print(f"  Difference: {overfitting_indicator:.4f}")
        if overfitting_indicator > 0.1:
            print("Potential overfitting detected")
        elif overfitting_indicator < -0.05:
            print("Potential underfitting detected")
        else:
            print("Good generalization achieved")
        
        # Plot training history
        plot_training_history_regularized(history)
        
        # Plot confusion matrix
        plot_confusion_matrix_regularized(cm, ['Failure', 'Success'])
        
        # Plot ROC curve
        if len(np.unique(y_test)) > 1:
            plot_roc_curve_regularized(y_test, y_pred_proba)
        
        # Plot regularization effects
        plot_regularization_effects(history)
        
        # Save final model and metadata
        model.save("business_location_ann_regularized.keras")
        print("\n Model saved as business_location_ann_regularized.keras")
        
        # Save model metadata
        metadata = {
            'model_type': 'Regularized ANN',
            'input_features': X.shape[1],
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1_score': float(f1_score),
            'roc_auc': float(roc_auc) if 'roc_auc' in locals() else None,
            'training_samples': X_train.shape[0],
            'feature_names': list(X.columns),
            'architecture': 'Input(128) -> Hidden(64,32,16) -> Output(1)',
            'regularization': 'L1, L2, L1-L2, Dropout',
            'dropout_rates': '0.3, 0.4, 0.3, 0.2',
            'total_parameters': model.count_params(),
            'overfitting_indicator': float(overfitting_indicator)
        }
        
        pd.DataFrame([metadata]).to_csv('regularized_model_metadata.csv', index=False)
        print("Model metadata saved as regularized_model_metadata.csv")
        
        return model, history, scaler
        
    except Exception as e:
        print(f"Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

def plot_training_history_regularized(history):

    plt.figure(figsize=(15, 5))
    
    # Plot accuracy
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', marker='o', alpha=0.8)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s', alpha=0.8)
    plt.title('Regularized ANN - Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Training Loss', marker='o', alpha=0.8)
    plt.plot(history.history['val_loss'], label='Validation Loss', marker='s', alpha=0.8)
    plt.title('Regularized ANN - Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot precision and recall
    plt.subplot(1, 3, 3)
    plt.plot(history.history['precision'], label='Training Precision', marker='o', alpha=0.8)
    plt.plot(history.history['val_precision'], label='Validation Precision', marker='s', alpha=0.8)
    plt.plot(history.history['recall'], label='Training Recall', marker='^', alpha=0.8)
    plt.plot(history.history['val_recall'], label='Validation Recall', marker='v', alpha=0.8)
    plt.title('Regularized ANN - Precision & Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regularized_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_regularization_effects(history):

    plt.figure(figsize=(12, 4))
    
    # Plot training vs validation loss gap
    plt.subplot(1, 2, 1)
    loss_gap = np.array(history.history['val_loss']) - np.array(history.history['loss'])
    plt.plot(loss_gap, label='Validation - Training Loss', color='red', marker='o', alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='Overfitting threshold')
    plt.title('Regularization Effect - Loss Gap')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Difference')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot accuracy gap
    plt.subplot(1, 2, 2)
    acc_gap = np.array(history.history['accuracy']) - np.array(history.history['val_accuracy'])
    plt.plot(acc_gap, label='Training - Validation Accuracy', color='blue', marker='s', alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.axhline(y=0.05, color='orange', linestyle='--', alpha=0.5, label='Overfitting threshold')
    plt.title('Regularization Effect - Accuracy Gap')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy Difference')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regularization_effects.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix_regularized(cm, class_names):
    """Plot confusion matrix for regularized model"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Regularized ANN - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add accuracy and other metrics
    accuracy = np.trace(cm) / np.sum(cm)
    precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
    recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
    
    plt.figtext(0.15, 0.02, f'Accuracy: {accuracy:.3f}', ha='left', fontsize=10, weight='bold')
    plt.figtext(0.5, 0.02, f'Precision: {precision:.3f}', ha='center', fontsize=10, weight='bold')
    plt.figtext(0.85, 0.02, f'Recall: {recall:.3f}', ha='right', fontsize=10, weight='bold')
    
    plt.savefig('regularized_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curve_regularized(y_true, y_pred_proba):
    """Plot ROC curve for regularized model"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='forestgreen', lw=3, 
             label=f'Regularized ANN ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Regularized ANN - Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # Add AUC text box with additional info
    textstr = f'AUC = {roc_auc:.3f}\nRegularized Model'
    plt.text(0.6, 0.15, textstr, 
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
             fontsize=12, weight='bold')
    
    plt.savefig('regularized_roc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    model, history, scaler = train_regularized_ann_model()
    
    if model is not None:
        print("\n Regularized ANN training completed successfully!")
        print("\n Generated files:")
        print("  - business_location_ann_regularized.keras: Trained regularized model")
        print("  - regularized_feature_scaler.pkl: Feature scaler")
        print("  - regularized_model_metadata.csv: Model performance metrics")
        print("  - regularized_training_history.png: Training progress plots")
        print("  - regularized_confusion_matrix.png: Confusion matrix visualization")
        print("  - regularized_roc_curve.png: ROC curve visualization")
        print("  - regularization_effects.png: Regularization analysis plots")
        print("\n Model Characteristics:")
        print("  - Architecture: 5-layer network with regularization")
        print("  - Regularization: L1, L2, L1-L2 penalties + Dropout")
        print("  - Dropout rates: 0.3, 0.4, 0.3, 0.2")
        print("  - Early stopping: Enabled with patience=15")
        print("  - Designed to prevent overfitting")
    else:
        print("\n Training failed! Please check the error messages above.")