import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def create_sample_vancouver_data(n_samples=1000):
    print(f"Creating sample Vancouver business dataset ({n_samples} records)...")
    
    np.random.seed(42)
    
    # Vancouver geographical boundaries
    lat_center, lon_center = 49.2827, -123.1207
    lat_std, lon_std = 0.1, 0.1
    
    # Generate coordinates around Vancouver
    latitudes = np.random.normal(lat_center, lat_std, n_samples)
    longitudes = np.random.normal(lon_center, lon_std, n_samples)
    
    # Ensure coordinates are within Vancouver area
    latitudes = np.clip(latitudes, 49.0, 49.5)
    longitudes = np.clip(longitudes, -123.5, -122.8)
    
    # Business attributes
    business_types = np.random.choice(['Restaurant', 'Retail', 'Service', 'Technology', 'Health'], n_samples)
    employees = np.random.randint(1, 50, n_samples)
    fees = np.random.uniform(100, 1000, n_samples)
    
    # Create realistic success patterns
    # Success probability based on location (closer to downtown = higher success)
    distance_from_center = np.sqrt((latitudes - lat_center)**2 + (longitudes - lon_center)**2)
    base_success_prob = 0.8 - (distance_from_center * 3)  # Closer = higher probability
    base_success_prob = np.clip(base_success_prob, 0.2, 0.9)
    
    # Adjust for business type
    type_multipliers = {
        'Restaurant': 1.0, 'Retail': 0.9, 'Service': 0.85,
        'Technology': 1.15, 'Health': 0.95
    }
    
    for i, btype in enumerate(business_types):
        base_success_prob[i] *= type_multipliers[btype]
    
    # Adjust for employee count (small businesses slight advantage)
    base_success_prob += (employees <= 10) * 0.05
    base_success_prob -= (employees > 30) * 0.1
    
    # Adjust for fees (moderate fees = better success)
    base_success_prob += ((fees >= 200) & (fees <= 600)) * 0.05
    
    # Clip final probabilities
    base_success_prob = np.clip(base_success_prob, 0.1, 0.95)
    
    # Generate actual success labels
    success_labels = np.random.binomial(1, base_success_prob)
    
    # Create DataFrame
    data = pd.DataFrame({
        'geo_point_2d': [f"{lat:.4f},{lon:.4f}" for lat, lon in zip(latitudes, longitudes)],
        'Status': ['Issued' if success else 'Cancelled' for success in success_labels],
        'NumberofEmployees': employees,
        'FeePaid': fees,
        'BusinessType': business_types,
        'BusinessSubType': ['General'] * n_samples,
        'Success': success_labels
    })
    
    # Save dataset
    data.to_csv('cleaned_business_data.csv', index=False)
    
    print(f"Sample dataset created and saved!")
    print(f"Success rate: {success_labels.mean():.1%}")
    print(f"Coordinate range: Lat {latitudes.min():.3f}-{latitudes.max():.3f}, Lon {longitudes.min():.3f}-{longitudes.max():.3f}")
    print(f"Business types: {list(np.unique(business_types))}")
    
    return data

def prepare_data_inline(data_file="cleaned_business_data.csv"):
    """Inline data preparation - no external imports"""
    print("Preparing data for model training...")
    
    try:
        # Load or create data
        if not os.path.exists(data_file):
            print(f"{data_file} not found. Creating sample data...")
            create_sample_vancouver_data()
        
        df = pd.read_csv(data_file)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Parse coordinates
        print("Processing coordinates...")
        def parse_coord(coord_str):
            try:
                if pd.isna(coord_str):
                    return 49.2827, -123.1207  # Default to Vancouver downtown
                parts = str(coord_str).replace('[', '').replace(']', '').split(',')
                if len(parts) >= 2:
                    lat, lon = float(parts[0]), float(parts[1])
                    if 48.5 <= lat <= 50.0 and -124.0 <= lon <= -122.0:
                        return lat, lon
                return 49.2827, -123.1207
            except:
                return 49.2827, -123.1207
        
        coords = df['geo_point_2d'].apply(parse_coord)
        df['Latitude'] = [c[0] for c in coords]
        df['Longitude'] = [c[1] for c in coords]
        
        # Create success labels
        print("Creating success labels...")
        if 'Success' in df.columns:
            df['Label'] = df['Success']
        elif 'Status' in df.columns:
            df['Label'] = df['Status'].apply(lambda x: 1 if 'issued' in str(x).lower() else 0)
        else:
            df['Label'] = np.random.randint(0, 2, len(df))
        
        # Process numeric features
        print("Processing numeric features...")
        for col in ['NumberofEmployees', 'FeePaid']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].fillna(df[col].median())
                # Remove outliers
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR = Q3 - Q1
                df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
        
        # Handle business types
        print("Processing business types...")
        if 'BusinessType' not in df.columns:
            df['BusinessType'] = 'General'
        if 'BusinessSubType' not in df.columns:
            df['BusinessSubType'] = 'Other'
        
        df['BusinessType'] = df['BusinessType'].fillna('Other')
        df['BusinessSubType'] = df['BusinessSubType'].fillna('Other')
        
        # Create additional features
        print("Creating additional features...")
        vancouver_center_lat, vancouver_center_lon = 49.2827, -123.1207
        df['DistanceFromCenter'] = np.sqrt(
            (df['Latitude'] - vancouver_center_lat)**2 + 
            (df['Longitude'] - vancouver_center_lon)**2
        )
        
        # Business size categories
        df['BusinessSize'] = pd.cut(df['NumberofEmployees'], 
                                bins=[0, 1, 10, 50, float('inf')], 
                                labels=['Solo', 'Small', 'Medium', 'Large'])
        
        # Fee categories
        df['FeeCategory'] = pd.cut(df['FeePaid'], 
                            bins=[0, 200, 500, 1000, float('inf')], 
                            labels=['Low', 'Medium', 'High', 'Premium'])
        
        # Prepare final features
        print("Preparing final feature matrix...")
        numeric_features = ['NumberofEmployees', 'FeePaid', 'Latitude', 'Longitude', 'DistanceFromCenter']
        categorical_features = ['BusinessType', 'BusinessSubType', 'BusinessSize', 'FeeCategory']
        
        # Start with numeric features
        features_df = df[numeric_features].copy()
        
        # Add one-hot encoded categorical features
        for cat_col in categorical_features:
            if cat_col in df.columns:
                dummies = pd.get_dummies(df[cat_col], prefix=cat_col)
                features_df = pd.concat([features_df, dummies], axis=1)
        
        # Labels
        labels_df = df['Label'].copy()
        
        # Remove any NaN values
        features_df = features_df.fillna(0)
        
        # Ensure same length
        min_length = min(len(features_df), len(labels_df))
        features_df = features_df.iloc[:min_length]
        labels_df = labels_df.iloc[:min_length]
        
        # Save processed data
        features_df.to_csv("X_features.csv", index=False)
        labels_df.to_csv("y_labels.csv", index=False)
        
        # Save feature names
        pd.DataFrame({'feature_names': list(features_df.columns)}).to_csv("feature_names.csv", index=False)
        
        print(f"Data preparation completed!")
        print(f"Features: {features_df.shape}")
        print(f"Labels: {labels_df.shape}")
        print(f"Files saved: X_features.csv, y_labels.csv, feature_names.csv")
        
        return True
        
    except Exception as e:
        print(f"Error in data preparation: {e}")
        import traceback
        traceback.print_exc()
        return False

def train_model_inline():
    print("Training model...")
    
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.callbacks import EarlyStopping
        import joblib
        
        # Load data
        X = pd.read_csv("X_features.csv")
        y = pd.read_csv("y_labels.csv").values.ravel()
        
        print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Build model
        model = Sequential([
            Dense(128, input_dim=X_train_scaled.shape[1], activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        # Train
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        print("Training neural network...")
        history = model.fit(
            X_train_scaled, y_train,
            validation_data=(X_test_scaled, y_test),
            epochs=30,
            batch_size=32,
            callbacks=[early_stop],
            verbose=1
        )
        
        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
        
        print(f"\n Training completed!")
        print(f"    Test Accuracy: {test_accuracy:.3f}")
        print(f"    Test Loss: {test_loss:.3f}")
        
        # Save model and scaler
        model.save("business_location_ann_enhanced.keras")
        joblib.dump(scaler, "feature_scaler.pkl")
        
        # Save metadata
        metadata = {
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'training_samples': len(X_train),
            'features': X.shape[1]
        }
        pd.DataFrame([metadata]).to_csv('model_metadata.csv', index=False)
        
        print(f"    Model saved: business_location_ann_enhanced.keras")
        print(f"    Scaler saved: feature_scaler.pkl")
        
        return True
        
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def evaluate_model_inline():
    """Inline model evaluation - no external imports"""
    print("Evaluating model...")
    
    try:
        from tensorflow.keras.models import load_model
        import joblib
        
        # Load model and data
        model = load_model("business_location_ann_enhanced.keras")
        scaler = joblib.load("feature_scaler.pkl")
        X = pd.read_csv("X_features.csv")
        y = pd.read_csv("y_labels.csv").values.ravel()
        
        # Use subset for evaluation (faster)
        max_samples = 1000
        if len(X) > max_samples:
            indices = np.random.choice(len(X), max_samples, replace=False)
            X = X.iloc[indices]
            y = y[indices]
        
        print(f"Evaluating {len(X)} samples...")
        
        # Make predictions
        X_scaled = scaler.transform(X)
        predictions_prob = model.predict(X_scaled, verbose=0)
        predictions = (predictions_prob > 0.5).astype(int).ravel()
        
        # Calculate metrics
        accuracy = np.mean(predictions == y)
        
        print(f"\nEvaluation completed!")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Samples: {len(y)}")
        
        # Save results
        results_df = pd.DataFrame({
            'actual': y,
            'predicted': predictions,
            'probability': predictions_prob.ravel()
        })
        results_df.to_csv('evaluation_results.csv', index=False)
        print(f"Results saved: evaluation_results.csv")
        
        return True
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main execution - no external file imports"""
    print("Business Location Prediction System")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    success = True
    
    # Step 1: Data Preparation
    print("\n STEP 1: DATA PREPARATION")
    print("-" * 40)
    if not prepare_data_inline():
        success = False
    
    # Step 2: Model Training
    if success:
        print("\n STEP 2: MODEL TRAINING")
        print("-" * 40)
        if not train_model_inline():
            success = False
    
    # Step 3: Model Evaluation
    if success:
        print("\n STEP 3: MODEL EVALUATION")
        print("-" * 40)
        if not evaluate_model_inline():
            success = False
    
    # Final results
    if success:
        print("\n SUCCESS! All steps completed!")
        print("=" * 60)
        
        # Show generated files
        print("\n Generated Files:")
        files = [
            "cleaned_business_data.csv", "X_features.csv", "y_labels.csv",
            "feature_names.csv", "business_location_ann_enhanced.keras",
            "feature_scaler.pkl", "model_metadata.csv", "evaluation_results.csv"
        ]
        
        for file in files:
            if os.path.exists(file):
                size = os.path.getsize(file) / 1024
                print(f"  {file} ({size:.1f} KB)")
        
        print("\n Next Steps:")
        print("  1. Test predictions: python simple_test.py")
        print("  2. Start web interface: python flask_api.py")
        print("  3. Open index.html in browser")
        
    else:
        print("\n FAILED! Check error messages above.")
        print("\n Try these solutions:")
        print("  1. pip install pandas numpy scikit-learn tensorflow")
        print("  2. python standalone_solution.py")
        print("  3. Check you have write permissions in current directory")
    
    return success

if __name__ == "__main__":
    main()