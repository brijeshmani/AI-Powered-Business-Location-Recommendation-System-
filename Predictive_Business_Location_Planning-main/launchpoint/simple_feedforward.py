import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam, SGD
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
import os

# Suppress TensorFlow info messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
import tensorflow as tf
warnings.filterwarnings('ignore')

def train_minimal_ann_model():
    """
    Minimal ANN model - Very simple architecture for lower accuracy
    Expected accuracy: 65-75%
    """
    print("Starting minimal ANN model training...")
    
    try:
        # Check if data files exist
        if not os.path.exists("X_features.csv"):
            print("Error: X_features.csv not found!")
            print("Please ensure your feature data is saved as 'X_features.csv'")
            return None, None, None, 0
            
        if not os.path.exists("y_labels.csv"):
            print("Error: y_labels.csv not found!")
            print("Please ensure your target labels are saved as 'y_labels.csv'")
            return None, None, None, 0
        
        # Load prepared data
        print("Loading prepared data...")
        X = pd.read_csv("X_features.csv")
        y = pd.read_csv("y_labels.csv").values.ravel()
        
        print(f"Features loaded: {X.shape}")
        print(f"Labels loaded: {y.shape}")
        
        # Basic data validation
        if X.isnull().sum().sum() > 0:
            print("Warning: Missing values detected in features")
            X = X.fillna(X.mean())  # Simple imputation
            
        if len(np.unique(y)) != 2:
            print("Error: This is designed for binary classification")
            return None, None, None, 0
        
        print(f"Class distribution: {np.bincount(y)}")
        
        # Feature scaling
        print("Scaling features...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Simple train-test split (no validation set)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"\n Data split:")
        print(f"  Training: {X_train.shape[0]} samples")
        print(f"  Test: {X_test.shape[0]} samples")
        print(f"  Features: {X_train.shape[1]}")
        
        # Build minimal ANN model - very simple
        print("\n Building minimal ANN architecture...")
        model = Sequential([
            # Single hidden layer with few neurons
            Dense(8, input_dim=X_train.shape[1], activation='relu', name='hidden_layer'),
            
            # Output layer
            Dense(1, activation='sigmoid', name='output_layer')
        ])
        
        # Compile with basic settings
        model.compile(
            optimizer=SGD(learning_rate=0.01),  # Basic SGD optimizer
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print("Model compiled successfully")
        print(f"Total parameters: {model.count_params():,}")
        print("\n Model Summary:")
        model.summary()
        
        # Training with minimal epochs
        print("\n Training minimal model...")
        history = model.fit(
            X_train, y_train,
            epochs=20,  # Few epochs
            batch_size=128,  # Large batch size
            verbose=1,
            validation_split=0.2  # Use some training data for validation
        )
        
        # Evaluation
        print("\n Evaluating model...")
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).ravel()
        
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        # Calculate additional metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        try:
            auc_score = roc_auc_score(y_test, y_pred_proba)
        except:
            auc_score = 0.0
        
        print(f"\n Minimal Model Results:")
        print(f"  Accuracy: {test_accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUC: {auc_score:.4f}")
        print(f"  Loss: {test_loss:.4f}")
        
        # Classification report
        print(f"\n Detailed Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        print(f"\n Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Save model and scaler
        print("\n Saving model...")
        model.save("simple_feedforward.keras")
        joblib.dump(scaler, 'simple_feedforward_scaler.pkl')
        
        # Save metadata
        metadata = {
            'model_type': 'Simple Feedforward ANN',
            'input_features': X.shape[1],
            'test_accuracy': float(test_accuracy),
            'test_precision': float(precision),
            'test_recall': float(recall),
            'test_f1_score': float(f1),
            'test_auc': float(auc_score),
            'training_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'architecture': f'Input({X_train.shape[1]}) -> Hidden(8) -> Output(1)',
            'total_parameters': model.count_params(),
            'epochs_trained': 20,
            'optimizer': 'SGD',
            'learning_rate': 0.01
        }
        
        # Save metadata as CSV
        pd.DataFrame([metadata]).to_csv('simple_feedforward_metadata.csv', index=False)
        
        # Plot training history if available
        try:
            plt.figure(figsize=(12, 4))
            
            # Plot accuracy
            plt.subplot(1, 2, 1)
            plt.plot(history.history['accuracy'], label='Training Accuracy')
            if 'val_accuracy' in history.history:
                plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            # Plot loss
            plt.subplot(1, 2, 2)
            plt.plot(history.history['loss'], label='Training Loss')
            if 'val_loss' in history.history:
                plt.plot(history.history['val_loss'], label='Validation Loss')
            plt.title('Model Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Could not plot training history: {e}")
        
        print("Minimal model training completed successfully!")
        print(f"Files saved:")
        print(f"  - simple_feedforward.keras (model)")
        print(f"  - simple_feedforward_scaler.pkl (scaler)")
        print(f"  - simple_feedforward_metadata.csv (metrics)")
        print(f"  - training_history.png (plots)")
        
        return model, history, scaler, test_accuracy
        
    except FileNotFoundError as e:
        print(f"File not found error: {str(e)}")
        print("Please ensure X_features.csv and y_labels.csv exist in the current directory")
        return None, None, None, 0
        
    except Exception as e:
        print(f"Error during minimal model training: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        return None, None, None, 0


def load_and_predict(new_data_path=None):
   
    try:
        # Load model and scaler
        model = tf.keras.models.load_model("simple_feedforward.keras")
        scaler = joblib.load('simple_feedforward_scaler.pkl')
        
        print("Model and scaler loaded successfully")
        
        if new_data_path:
            # Load new data
            new_data = pd.read_csv(new_data_path)
            new_data_scaled = scaler.transform(new_data)
            
            # Make predictions
            predictions_proba = model.predict(new_data_scaled)
            predictions = (predictions_proba > 0.5).astype(int).ravel()
            
            print(f"Predictions for {len(predictions)} samples:")
            print(f"Class 0: {np.sum(predictions == 0)} samples")
            print(f"Class 1: {np.sum(predictions == 1)} samples")
            
            return predictions, predictions_proba
        else:
            print("Model loaded and ready for predictions")
            return model, scaler
            
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None, None


def main():

    print("=" * 50)
    print("SIMPLE FEEDFORWARD NEURAL NETWORK TRAINER")
    print("=" * 50)
    
    # Train the model
    model, history, scaler, accuracy = train_minimal_ann_model()
    
    if model is not None:
        print(f"\n Training completed with accuracy: {accuracy:.4f}")
        
        # Optionally test loading the model
        print("\n Testing model loading...")
        loaded_model, loaded_scaler = load_and_predict()
        
        if loaded_model is not None:
            print(" Model can be loaded successfully for future predictions")
    else:
        print("\n Training failed. Please check your data files and try again.")


# Run the main function when script is executed
if __name__ == "__main__":
    main()