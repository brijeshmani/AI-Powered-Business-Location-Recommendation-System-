import os
import sys
import subprocess
import time
import webbrowser
import threading
from datetime import datetime

    

def check_requirements():
    print("Checking system requirements...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 7):
        print(f"Python 3.7+ required, found {python_version.major}.{python_version.minor}")
        return False
    
    print(f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check required packages
    required_packages = [
        'flask', 'flask_cors', 'pandas', 'numpy', 
        'tensorflow', 'sklearn', 'joblib', 'matplotlib'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == 'flask_cors':
                __import__('flask_cors')
            elif package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"  {package}")
        except ImportError:
            print(f"  {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n Installing missing packages...")
        try:
            for package in missing_packages:
                print(f"  Installing {package}...")
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package], 
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("All packages installed successfully!")
        except subprocess.CalledProcessError:
            print("Failed to install some packages. Please install manually:")
            print(f"pip install {' '.join(missing_packages)}")
            return False
    
    return True

def check_model_files():

    print("\n Checking AI model files...")
    
    required_files = {
        "business_location_ann_enhanced.keras": "Trained Neural Network Model",
        "feature_scaler.pkl": "Feature Scaling Component",
        "X_features.csv": "Training Features Reference",
        "y_labels.csv": "Training Labels Reference",
        "feature_names.csv": "Feature Name Mapping"
    }
    
    missing_files = []
    total_size = 0
    
    for filename, description in required_files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename) / 1024  # KB
            total_size += size
            print(f"  {filename} ({size:.1f} KB) - {description}")
        else:
            print(f"  {filename} - {description}")
            missing_files.append(filename)
    
    print(f"\n Total model size: {total_size/1024:.1f} MB")
    
    if missing_files:
        print(f"\n Missing {len(missing_files)} critical files:")
        for filename in missing_files:
            print(f"    • {filename}")
        
        print("\n Solutions:")
        print("1. Run training pipeline: python no_import_solution.py")
        print("2. Use standalone solution: python standalone_solution.py")
        print("3. Check if files are in correct directory")
        
        choice = input("\n Auto-run training to create missing files? (y/n): ").lower()
        if choice == 'y':
            return run_training_pipeline()
        else:
            return False
    
    return True

def run_training_pipeline():

    print("\n Running AI model training pipeline...")
    
    training_scripts = [
        "no_import_solution.py",
        "standalone_solution.py", 
        "main_execution.py"
    ]
    
    for script in training_scripts:
        if os.path.exists(script):
            print(f"  Using training script: {script}")
            try:
                result = subprocess.run([sys.executable, script],
                                capture_output=True, text=True, timeout=600)
                
                if result.returncode == 0:
                    print("Training completed successfully!")
                    return True
                else:
                    print(f"Training script returned error code {result.returncode}")
                    if result.stderr:
                        print(f"Error output: {result.stderr[:500]}...")
                    
            except subprocess.TimeoutExpired:
                print("Training timed out (10 minutes). Continuing anyway...")
                return True
            except Exception as e:
                print(f"Error running {script}: {e}")
                continue
    
    print("No suitable training script found or all failed!")
    return False

def start_web_application():
    print("\n Starting multi-page web application...")
    
    # Check if the multi-page app exists
    app_script = "Flask_API_backend.py"
    if not os.path.exists(app_script):
        print(f" Application script not found: {app_script}")
        print(" Make sure the multi-page Flask app file is in the current directory")
        return False
    
    print(f"  Application script: {app_script}")
    print(f"  Server URL: http://localhost:5000")
    print(f"  Starting at: {datetime.now().strftime('%H:%M:%S')}")
    
    # Show available pages
    pages = [
        ("Home", "http://localhost:5000/", "Main prediction interface with interactive map"),
        ("Dashboard", "http://localhost:5000/dashboard", "Overview statistics and recent predictions"),
        ("Analytics", "http://localhost:5000/analytics", "Deep dive into prediction patterns and insights"),
        ("Predictions", "http://localhost:5000/predictions", "Batch predictions and prediction history"),
        ("About", "http://localhost:5000/about", "Project information and technical details"),
        ("Contact", "http://localhost:5000/contact", "Support, feedback, and collaboration")
    ]
    
    print("\n Available Pages:")
    for icon_name, url, description in pages:
        print(f"  {icon_name:<12} {url:<35} - {description}")
    
    # Auto-open browser after delay
    def open_browser_tabs():
        time.sleep(3)  # Wait for server to start
        try:
            print(f"\n Opening browser tabs...")
            
            # Open main page
            webbrowser.open('http://localhost:5000/')
            time.sleep(1)
            
            # Optionally open dashboard in new tab
            # webbrowser.open('http://localhost:5000/dashboard')
            
            print("Browser opened successfully!")
            print("If tabs didn't open automatically, manually visit: http://localhost:5000")
            
        except Exception as e:
            print(f"Could not auto-open browser: {e}")
            print("Please manually open: http://localhost:5000")
    
    # Start browser opening in background
    browser_thread = threading.Thread(target=open_browser_tabs)
    browser_thread.daemon = True
    browser_thread.start()
    
    print("\n Starting server... (Press Ctrl+C to stop)")
    print("=" * 70)
    
    try:
        # Start the Flask application
        subprocess.run([sys.executable, app_script])
        return True
        
    except KeyboardInterrupt:
        print("\n\n Server stopped by user")
        return True
    except Exception as e:
        print(f"\n Server error: {e}")
        return False


def run_system_diagnostics():
    """Run comprehensive system diagnostics"""
    print("\n Running system diagnostics...")
    
    print("\n System Information:")
    print(f"  Python: {sys.version}")
    print(f"  Platform: {sys.platform}")
    print(f"  Working Directory: {os.getcwd()}")
    
    print("\n File System Check:")
    files_to_check = [
        "multi_page_flask_app.py",
        "business_location_ann_enhanced.keras",
        "feature_scaler.pkl",
        "X_features.csv",
        "y_labels.csv"
    ]
    
    for file in files_to_check:
        if os.path.exists(file):
            size = os.path.getsize(file)
            print(f"  {file} ({size:,} bytes)")
        else:
            print(f"  {file} (missing)")
    
    print("\n3️ Network Check:")
    try:
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(('localhost', 5000))
        if result == 0:
            print("Port 5000 is already in use")
        else:
            print("Port 5000 is available")
        sock.close()
    except Exception as e:
        print(f"Network check failed: {e}")
    
    print("\n Memory Check:")
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"  Total Memory: {memory.total / (1024**3):.1f} GB")
        print(f"  Available Memory: {memory.available / (1024**3):.1f} GB")
        print(f"  Memory Usage: {memory.percent}%")
        
        if memory.percent > 85:
            print("High memory usage detected - may affect performance")
        else:
            print("Memory usage is healthy")
            
    except ImportError:
        print("Install psutil for detailed memory info: pip install psutil")
    
    print("\n AI Model Validation:")
    try:
        import tensorflow as tf
        print(f"  TensorFlow Version: {tf.__version__}")
        
        # Check if GPU is available
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  GPU Available: {len(gpus)} device(s)")
        else:
            print("  GPU: Not available (using CPU)")
            
        # Quick model load test
        if os.path.exists("business_location_ann_enhanced.keras"):
            model = tf.keras.models.load_model("business_location_ann_enhanced.keras")
            print(f"  Model Parameters: {model.count_params():,}")
            print("   Model loads successfully")
        else:
            print("   Model file not found")
            
    except Exception as e:
        print(f"  AI model validation failed: {e}")

def main():

    
    print(f" Launched at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Check requirements
    print("\n" + "="*50)
    print("STEP 1: SYSTEM REQUIREMENTS CHECK")
    print("="*50)
    if not check_requirements():
        print("Requirements check failed!")
        sys.exit(1)
    
    # Step 2: Check model files
    print("\n" + "="*50)
    print("STEP 2: AI MODEL FILES CHECK")
    print("="*50)
    if not check_model_files():
        print("Model files check failed!")
        choice = input("\nContinue anyway? (y/n): ").lower()
        if choice != 'y':
            sys.exit(1)
    
    # Step 3: Show usage guide
    print("\n" + "="*50)
    print("STEP 3: APPLICATION OVERVIEW")
    print("="*50)
    
    # Step 4: Optional diagnostics
    run_diagnostics = input("\n Run system diagnostics? (y/n): ").lower()
    if run_diagnostics == 'y':
        run_system_diagnostics()
    
    # Step 5: Final confirmation
    print("\n" + "="*50)
    print("STEP 4: APPLICATION LAUNCH")
    print("="*50)
    print("System ready to launch multi-page web application!")
    print("\n Features ready:")
    print("  •  Interactive prediction interface")
    print("  •  Real-time dashboard and monitoring")
    print("  •  Advanced analytics and insights")
    print("  •  Batch prediction capabilities")
    print("  •  Comprehensive project documentation")
    print("  •  Support and feedback system")
    
    input("\n Press Enter to launch the application...")
    
    # Step 6: Launch application
    if start_web_application():
        print("\n Application session completed successfully!")
        print("Thank you for using the Vancouver Business Location Predictor!")
    else:
        print("\n Application failed to start properly.")
        print("Please check the error messages above and try again.")
        sys.exit(1)


if __name__ == "__main__":
    # Handle command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--help' or sys.argv[1] == '-h':
            sys.exit(0)
        elif sys.argv[1] == '--quick' or sys.argv[1] == '-q':
            print("Quick launch mode - starting application directly...")
            start_web_application()
            sys.exit(0)
    
    # Normal interactive launch
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Launch cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)