import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
import os
import sys

warnings.filterwarnings('ignore')

def prepare_ann_data(data_file="cleaned_business_data.csv"):

    print("Loading and preparing business licensing data...")
    
    try:
        # Check if file exists
        if not os.path.exists(data_file):
            print(f"Error: {data_file} not found!")
            print("Available files in current directory:")
            for file in os.listdir('.'):
                if file.endswith('.csv'):
                    print(f"  - {file}")
            return None
        
        # Load dataset
        print(f"Loading data from {data_file}...")
        df = pd.read_csv(data_file)
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Display basic info
        print("\n Dataset Info:")
        print(f"  - Columns: {list(df.columns)}")
        print(f"  - Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        
        # Check for required columns with flexible naming
        potential_coord_cols = ['geo_point_2d', 'coordinates', 'location', 'lat_lon']
        potential_status_cols = ['Status', 'status', 'LicenceStatus', 'BusinessStatus']
        potential_employee_cols = ['NumberofEmployees', 'employees', 'EmployeeCount', 'NumEmployees']
        potential_fee_cols = ['FeePaid', 'fee', 'LicenceFee', 'Fee']
        
        # Find actual column names
        coord_col = None
        status_col = None
        employee_col = None
        fee_col = None
        
        for col in df.columns:
            if any(potential in col for potential in potential_coord_cols):
                coord_col = col
            elif any(potential in col for potential in potential_status_cols):
                status_col = col
            elif any(potential in col for potential in potential_employee_cols):
                employee_col = col
            elif any(potential in col for potential in potential_fee_cols):
                fee_col = col
        
        print(f"\n Identified columns:")
        print(f"  - Coordinates: {coord_col}")
        print(f"  - Status: {status_col}")
        print(f"  - Employees: {employee_col}")
        print(f"  - Fee: {fee_col}")
        
        # Handle coordinates
        if coord_col and coord_col in df.columns:
            print(f"\n Processing coordinates from '{coord_col}'...")
            df = parse_coordinates(df, coord_col)
        else:
            print("No coordinate column found. Using default Vancouver coordinates.")
            df['Latitude'] = 49.2827
            df['Longitude'] = -123.1207
        
        # Handle status column
        if status_col and status_col in df.columns:
            print(f"\n Creating labels from '{status_col}'...")
            df['Label'] = create_success_labels(df, status_col)
        else:
            print("No status column found. Creating random labels for testing.")
            df['Label'] = np.random.randint(0, 2, size=len(df))
        
        # Handle numeric columns
        print(f"\n Processing numeric features...")
        
        # Employee count
        if employee_col and employee_col in df.columns:
            df['NumberofEmployees'] = process_numeric_column(df[employee_col], 'employees')
        else:
            print("No employee column found. Using default values.")
            df['NumberofEmployees'] = np.random.randint(1, 20, size=len(df))
        
        # Fee
        if fee_col and fee_col in df.columns:
            df['FeePaid'] = process_numeric_column(df[fee_col], 'fee')
        else:
            print("No fee column found. Using default values.")
            df['FeePaid'] = np.random.uniform(100, 1000, size=len(df))
        
        # Handle business type columns
        business_type_cols = [col for col in df.columns if 'business' in col.lower() or 'type' in col.lower()]
        if business_type_cols:
            print(f"\n Processing business types from: {business_type_cols}")
            df = process_business_types(df, business_type_cols)
        else:
            print("No business type columns found. Creating default categories.")
            df['BusinessType'] = np.random.choice(['Restaurant', 'Retail', 'Service'], size=len(df))
            df['BusinessSubType'] = np.random.choice(['Food', 'General', 'Professional'], size=len(df))
        
        # Create additional features
        print(f"\n Engineering additional features...")
        df = create_additional_features(df)
        
        # Select and prepare final features
        print(f"\n Preparing final feature set...")
        features_df, labels_df = prepare_final_features(df)
        
        if features_df is None or labels_df is None:
            print("Failed to prepare final features")
            return None
        
        # Save processed data
        print(f"\n Saving processed data...")
        features_df.to_csv("X_features.csv", index=False)
        labels_df.to_csv("y_labels.csv", index=False)
        
        # Save feature names
        feature_names = list(features_df.columns)
        pd.DataFrame({'feature_names': feature_names}).to_csv("feature_names.csv", index=False)
        
        print(f" Data preparation completed successfully!")
        print(f"  - Features shape: {features_df.shape}")
        print(f"  - Labels shape: {labels_df.shape}")
        print(f"  - Files saved: X_features.csv, y_labels.csv, feature_names.csv")
        
        return features_df, labels_df
        
    except Exception as e:
        print(f" Error during data preparation: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def parse_coordinates(df, coord_col):
    """Parse coordinate column into latitude and longitude"""
    def safe_parse_coordinates(coord_str):
        try:
            if pd.isna(coord_str) or coord_str == '':
                return None, None
            
            # Handle different coordinate formats
            coord_str = str(coord_str).strip()
            
            # Remove common brackets and parentheses
            coord_str = coord_str.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
            
            # Split by comma
            parts = coord_str.split(',')
            
            if len(parts) >= 2:
                try:
                    lat = float(parts[0].strip())
                    lon = float(parts[1].strip())
                    
                    # Basic validation for Vancouver area
                    if 48.0 <= lat <= 50.5 and -125.0 <= lon <= -121.0:
                        return lat, lon
                except ValueError:
                    pass
            
            return None, None
        except:
            return None, None
    
    print("Parsing coordinate strings...")
    coords = df[coord_col].apply(safe_parse_coordinates)
    df['Latitude'] = coords.apply(lambda x: x[0] if x[0] is not None else np.nan)
    df['Longitude'] = coords.apply(lambda x: x[1] if x[1] is not None else np.nan)
    
    # Remove rows with invalid coordinates
    initial_rows = len(df)
    df = df.dropna(subset=['Latitude', 'Longitude'])
    removed_rows = initial_rows - len(df)
    
    print(f"Parsed coordinates: {removed_rows} rows removed due to invalid coordinates")
    return df

def create_success_labels(df, status_col):
    """Create binary success labels from status column"""
    def categorize_status(status):
        if pd.isna(status):
            return 0
        
        status_str = str(status).strip().lower()
        
        # Success indicators
        success_keywords = ['issued', 'active', 'approved', 'valid', 'current', 'operating']
        # Failure indicators
        failure_keywords = ['cancelled', 'expired', 'rejected', 'revoked', 'suspended', 'inactive']
        
        if any(keyword in status_str for keyword in success_keywords):
            return 1
        elif any(keyword in status_str for keyword in failure_keywords):
            return 0
        else:
            return 0  # Default to failure for unknown statuses
    
    labels = df[status_col].apply(categorize_status)
    
    # Display label distribution
    label_counts = labels.value_counts()
    total = len(labels)
    print(f"    Label distribution:")
    print(f"    Success (1): {label_counts.get(1, 0)} ({label_counts.get(1, 0)/total*100:.1f}%)")
    print(f"    Failure (0): {label_counts.get(0, 0)} ({label_counts.get(0, 0)/total*100:.1f}%)")
    
    return labels

def process_numeric_column(series, column_name):
    """Process numeric column with outlier handling"""
    # Convert to numeric, coercing errors to NaN
    numeric_series = pd.to_numeric(series, errors='coerce')
    
    # Fill NaN values with median
    median_val = numeric_series.median()
    if pd.isna(median_val):
        median_val = 5 if column_name == 'employees' else 250
    
    numeric_series = numeric_series.fillna(median_val)
    
    # Handle outliers using IQR method
    Q1 = numeric_series.quantile(0.25)
    Q3 = numeric_series.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = max(0, Q1 - 1.5 * IQR)  # Ensure non-negative
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap outliers
    numeric_series = numeric_series.clip(lower=lower_bound, upper=upper_bound)
    
    print(f" {column_name}: median={median_val:.1f}, range=[{lower_bound:.1f}, {upper_bound:.1f}]")
    
    return numeric_series

def process_business_types(df, type_columns):
    """Process business type columns"""
    # Use the first available business type column
    main_type_col = type_columns[0]
    
    # Fill missing values
    df['BusinessType'] = df[main_type_col].fillna('Unknown')
    
    # Create simplified sub-type
    if len(type_columns) > 1:
        df['BusinessSubType'] = df[type_columns[1]].fillna('General')
    else:
        df['BusinessSubType'] = 'General'
    
    # Group rare categories
    type_counts = df['BusinessType'].value_counts()
    rare_threshold = len(df) * 0.01  # Less than 1% of data
    rare_categories = type_counts[type_counts < rare_threshold].index
    df['BusinessType'] = df['BusinessType'].replace(rare_categories, 'Other')
    
    print(f" Business types: {len(df['BusinessType'].unique())} categories")
    
    return df

def create_additional_features(df):
    """Create additional engineered features"""
    # Business size based on employees
    if 'NumberofEmployees' in df.columns:
        df['BusinessSize'] = pd.cut(df['NumberofEmployees'], 
                                  bins=[0, 1, 10, 50, float('inf')], 
                                  labels=['Solo', 'Small', 'Medium', 'Large'])
    
    # Fee category
    if 'FeePaid' in df.columns:
        df['FeeCategory'] = pd.cut(df['FeePaid'], 
                                 bins=[0, 100, 500, 1000, float('inf')], 
                                 labels=['Low', 'Medium', 'High', 'Premium'])
    
    # Distance from Vancouver downtown
    vancouver_center_lat, vancouver_center_lon = 49.2827, -123.1207
    if 'Latitude' in df.columns and 'Longitude' in df.columns:
        df['DistanceFromCenter'] = np.sqrt(
            (df['Latitude'] - vancouver_center_lat)**2 + 
            (df['Longitude'] - vancouver_center_lon)**2
        )
    else:
        df['DistanceFromCenter'] = 0.0
    
    print(f" Created additional features: BusinessSize, FeeCategory, DistanceFromCenter")
    
    return df

def prepare_final_features(df):
    """Prepare final feature set for model training"""
    try:
        # Select numeric features
        numeric_features = ['NumberofEmployees', 'FeePaid', 'Latitude', 'Longitude', 'DistanceFromCenter']
        available_numeric = [col for col in numeric_features if col in df.columns]
        
        # Select categorical features
        categorical_features = ['BusinessType', 'BusinessSubType', 'BusinessSize', 'FeeCategory']
        available_categorical = [col for col in categorical_features if col in df.columns]
        
        # Create features dataframe
        feature_cols = available_numeric + available_categorical
        features_df = df[feature_cols].copy()
        
        # One-hot encode categorical features
        if available_categorical:
            features_encoded = pd.get_dummies(features_df, columns=available_categorical, 
                                            prefix=available_categorical)
        else:
            features_encoded = features_df
        
        # Ensure we have labels
        if 'Label' not in df.columns:
            print("No labels found, creating random labels for testing")
            df['Label'] = np.random.randint(0, 2, size=len(df))
        
        labels_df = df['Label'].copy()
        
        # Remove any remaining NaN values
        features_encoded = features_encoded.fillna(0)
        
        # Align features and labels
        min_length = min(len(features_encoded), len(labels_df))
        features_encoded = features_encoded.iloc[:min_length]
        labels_df = labels_df.iloc[:min_length]
        
        print(f" Final dataset: {len(features_encoded)} samples, {len(features_encoded.columns)} features")
        
        return features_encoded, labels_df
        
    except Exception as e:
        print(f"Error preparing final features: {e}")
        return None, None

# Make the function available for import
__all__ = ['prepare_ann_data']

if __name__ == "__main__":
    # Test the function when run directly
    print("Testing data preparation module...")
    result = prepare_ann_data()
    if result:
        print("Test completed successfully!")
    else:
        print("Test failed!")
