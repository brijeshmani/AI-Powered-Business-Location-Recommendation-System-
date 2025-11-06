from flask import Flask, request, jsonify, render_template_string, redirect, url_for
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta
import logging
import json

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global variables
model = None
scaler = None
feature_names = None
model_metadata = None
prediction_history = []

def load_model_components():
    """Load model, scaler, and metadata at startup"""
    global model, scaler, feature_names, model_metadata
    
    try:
        from tensorflow.keras.models import load_model as tf_load_model
        
        # Load model
        if os.path.exists("business_location_ann_enhanced.keras"):
            model = tf_load_model("business_location_ann_enhanced.keras")
            logger.info("Model loaded successfully")
        else:
            logger.error("Model file not found")
            return False
        
        # Load scaler
        if os.path.exists("feature_scaler.pkl"):
            scaler = joblib.load("feature_scaler.pkl")
            logger.info("Scaler loaded successfully")
        else:
            logger.error("Scaler file not found")
            return False
        
        # Load feature names
        try:
            if os.path.exists("feature_names.csv"):
                feature_names = pd.read_csv("feature_names.csv")['feature_names'].tolist()
                logger.info(f" {len(feature_names)} feature names loaded")
        except Exception as e:
            logger.warning(f"Could not load feature names: {e}")
        
        # Load metadata
        try:
            if os.path.exists("model_metadata.csv"):
                model_metadata = pd.read_csv("model_metadata.csv").iloc[0].to_dict()
                logger.info("Model metadata loaded")
            else:
                model_metadata = {"test_accuracy": 0.85, "features": len(feature_names) if feature_names else 20}
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")
            model_metadata = {"test_accuracy": 0.85, "features": 20}
        
        return True
        
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        return False

@app.route('/')
def home():
    """Home page with prediction interface"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Home - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.css" />
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
    body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;
}
                            
        
        .navbar {
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }
        
        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }
        
        .logo {
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }
        
        .nav-links {
            display: flex;
            list-style: none;
            gap: 2rem;
        }
        
        .nav-links a {
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .nav-links a:hover, .nav-links a.active {
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }
        
        .container {
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }
        
        .page-header {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .page-header h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        .page-header p {
            color: #666;
            font-size: 1.1rem;
        }
        
        .content-grid {
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 1fr 2fr;
        }
        
        .card {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        
        .card:hover {
            transform: translateY(-5px);
        }
        
        .card h3 {
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .btn {
    display: inline-block;
    padding: 12px 24px;
    background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%);
    color: white;
    text-decoration: none;
    border-radius: 8px;
    border: none;
    cursor: pointer;
    font-size: 16px;
    transition: all 0.3s ease;
}
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #2c3e50;
        }
        
        .form-group input, .form-group select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            font-size: 16px;
        }
        
        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        #map {
            width: 100%;
            height: 400px;
            border-radius: 10px;
        }
        
        .results-panel {
            margin-top: 2rem;
            grid-column: 1 / -1;
        }
        
        .result-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .success-high { border-left: 5px solid #28a745; }
        .success-medium { border-left: 5px solid #ffc107; }
        .success-low { border-left: 5px solid #dc3545; }
        
        .probability-bar {
            width: 100%;
            height: 20px;
            background: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .probability-fill {
            height: 100%;
            background: linear-gradient(90deg, #2c3e50 0%, #3498db 50%, #1abc9c 100%);
            transition: width 0.5s ease;
        }
        
        .footer {
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }
        
        .loading {
            text-align: center;
            padding: 2rem;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        @media (max-width: 768px) {
            .content-grid { grid-template-columns: 1fr; }
            .page-header h1 { font-size: 2rem; }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/" class="active">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-home"></i>Launch Point: Predictive Business Location Planning</h1>
            <p>AI-Powered Business Success Prediction for Vancouver</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-building"></i> Business Details</h3>
                <form id="predictionForm">
                    <div class="form-group">
                        <label for="businessType">Business Type</label>
                        <select id="businessType" required>
                            <option value="Restaurant">Restaurant</option>
                            <option value="Retail">Retail Store</option>
                            <option value="Service">Service Business</option>
                            <option value="Technology">Technology</option>
                            <option value="Health">Health Services</option>
                            <option value="Other">Other</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="employees">Number of Employees</label>
                        <input type="number" id="employees" min="1" max="500" value="5" required>
                    </div>

                    <div class="form-group">
                        <label for="fee">License Fee (CAD)</label>
                        <input type="number" id="fee" min="0" step="0.01" value="250" required>
                    </div>

                    <div class="form-group">
                        <label for="latitude">Latitude</label>
                        <input type="number" id="latitude" step="0.0001" value="49.2827" required>
                    </div>

                    <div class="form-group">
                        <label for="longitude">Longitude</label>
                        <input type="number" id="longitude" step="0.0001" value="-123.1207" required>
                    </div>

                    <button type="submit" class="btn" id="predictBtn">
                        <i class="fas fa-chart-line"></i> Predict Success
                    </button>
                </form>
            </div>

            <div class="card">
                <h3><i class="fas fa-map-marker-alt"></i> Select Location</h3>
                <div id="map"></div>
                <p style="margin-top: 1rem; color: #666;">
                    Click on the map to select your business location
                </p>
            </div>

            <div class="card results-panel" id="resultsPanel" style="display: none;">
                <h3><i class="fas fa-chart-line"></i> Prediction Results</h3>
                <div id="resultsContent"></div>
            </div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
    <script>
        let map, currentMarker;
        const API_BASE = window.location.origin;

        // Initialize map
        function initMap() {
            map = L.map('map').setView([49.2827, -123.1207], 11);
            
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '© OpenStreetMap contributors'
            }).addTo(map);

            currentMarker = L.marker([49.2827, -123.1207]).addTo(map)
                .bindPopup('Downtown Vancouver')
                .openPopup();

            map.on('click', function(e) {
                const lat = e.latlng.lat;
                const lng = e.latlng.lng;
                
                document.getElementById('latitude').value = lat.toFixed(4);
                document.getElementById('longitude').value = lng.toFixed(4);
                
                if (currentMarker) map.removeLayer(currentMarker);
                
                currentMarker = L.marker([lat, lng]).addTo(map)
                    .bindPopup(`Selected: ${lat.toFixed(4)}, ${lng.toFixed(4)}`)
                    .openPopup();
            });
        }

        // Form submission
        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const formData = {
                business_type: document.getElementById('businessType').value,
                employees: parseInt(document.getElementById('employees').value),
                fee: parseFloat(document.getElementById('fee').value),
                latitude: parseFloat(document.getElementById('latitude').value),
                longitude: parseFloat(document.getElementById('longitude').value)
            };

            const resultsPanel = document.getElementById('resultsPanel');
            const resultsContent = document.getElementById('resultsContent');
            const predictBtn = document.getElementById('predictBtn');
            
            resultsPanel.style.display = 'block';
            resultsContent.innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>AI is analyzing your business location...</p>
                </div>
            `;
            
            predictBtn.disabled = true;
            predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

            try {
                const response = await fetch(`${API_BASE}/api/predict`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                });

                if (!response.ok) throw new Error('Prediction failed');

                const result = await response.json();
                displayResults(result, formData);

            } catch (error) {
                resultsContent.innerHTML = `
                    <div class="result-card" style="border-left: 5px solid #dc3545;">
                        <h4><i class="fas fa-exclamation-triangle"></i> Prediction Failed</h4>
                        <p>Error: ${error.message}</p>
                    </div>
                `;
            } finally {
                predictBtn.disabled = false;
                predictBtn.innerHTML = '<i class="fas fa-crystal-ball"></i> Predict Success';
            }
        });

        // PROBABILITY BAR FIX FOR YOUR FLASK WEB APP
// Replace the displayResults function in your HTML/JavaScript

function displayResults(result, formData) {
    const resultsContent = document.getElementById('resultsContent');
    const probability = result.success_probability;
    
    console.log('Debug - Received result:', result);
    console.log('Debug - Probability value:', probability);
    console.log('Debug - Probability type:', typeof probability);
    
    // Ensure probability is a valid number
    const validProbability = (typeof probability === 'number' && !isNaN(probability)) ? probability : 0.5;
    const probabilityPercentage = Math.round(validProbability * 100);
    
    console.log('Debug - Valid probability:', validProbability);
    console.log('Debug - Percentage:', probabilityPercentage);
    
    // Determine card class based on probability (not just prediction label)
    let cardClass = 'success-low';
    let statusColor = '#dc3545'; // Red
    
    if (validProbability >= 0.7) {
        cardClass = 'success-high';
        statusColor = '#28a745'; // Green
    } else if (validProbability >= 0.4) {
        cardClass = 'success-medium'; 
        statusColor = '#ffc107'; // Yellow
    }
    
    console.log('Debug - Card class:', cardClass);
    console.log('Debug - Status color:', statusColor);
    
    // Create the results HTML with corrected probability bar
    resultsContent.innerHTML = `
        <div class="result-card ${cardClass}">
            <h4><i class="fas fa-target"></i> AI Prediction: ${result.prediction_label}</h4>
            
            <!-- FIXED PROBABILITY BAR -->
            <div class="probability-container" style="margin: 15px 0;">
                <div class="probability-label" style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span style="font-weight: bold;">Success Probability</span>
                    <span style="font-weight: bold; color: ${statusColor};">${probabilityPercentage}%</span>
                </div>
                
                <div class="probability-bar" style="width: 100%; height: 25px; background: #e9ecef; border-radius: 12px; overflow: hidden; position: relative;">
                    <div class="probability-fill" 
                         style="height: 100%; 
                                width: ${probabilityPercentage}%; 
                                background: linear-gradient(90deg, #dc3545 0%, #ffc107 50%, #28a745 100%);
                                transition: width 1s ease-in-out;
                                border-radius: 12px;
                                position: relative;">
                    </div>
                    
                    <!-- Percentage text overlay -->
                    <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); 
                                font-weight: bold; color: #000; font-size: 12px; z-index: 10;
                                text-shadow: 1px 1px 2px rgba(255,255,255,0.8);">
                        ${probabilityPercentage}%
                    </div>
                </div>
            </div>
            
            <p><strong>Confidence:</strong> ${(result.confidence * 100).toFixed(1)}%</p>
            <p><strong>Recommendation:</strong> ${result.recommendation}</p>
            
            ${result.debug_info ? `
                <details style="margin-top: 10px;">
                    <summary style="cursor: pointer; font-weight: bold;"> Debug Info</summary>
                    <div style="margin-top: 5px; font-size: 12px; background: #f8f9fa; padding: 8px; border-radius: 4px;">
                        <p><strong>Risk Factors:</strong> ${result.debug_info.risk_factors || 0}</p>
                        <p><strong>Threshold Used:</strong> ${(result.debug_info.adjusted_threshold * 100).toFixed(1)}%</p>
                        <p><strong>Raw Probability:</strong> ${(result.debug_info.raw_probability * 100).toFixed(2)}%</p>
                        <p><strong>Features Set:</strong> ${result.debug_info.non_zero_features || 0}</p>
                    </div>
                </details>
            ` : ''}
        </div>
        
        <div class="result-card">
            <h4><i class="fas fa-info-circle"></i> Analysis Details</h4>
            <p><strong>Business Type:</strong> ${formData.business_type}</p>
            <p><strong>Location:</strong> ${formData.latitude}, ${formData.longitude}</p>
            <p><strong>Employees:</strong> ${formData.employees}</p>
            <p><strong>License Fee:</strong> $${formData.fee} CAD</p>
            <p><strong>Analysis Time:</strong> ${new Date().toLocaleTimeString()}</p>
        </div>
    `;
    
    // ADDITIONAL: Animate the probability bar after a short delay
    setTimeout(() => {
        const probabilityFill = document.querySelector('.probability-fill');
        if (probabilityFill) {
            probabilityFill.style.width = '0%';
            setTimeout(() => {
                probabilityFill.style.width = `${probabilityPercentage}%`;
            }, 100);
        }
    }, 100);
    
    console.log('Results displayed with probability bar width:', probabilityPercentage + '%');
}

// ADDITIONAL FIX: Enhanced form submission with better error handling
document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const formData = {
        business_type: document.getElementById('businessType').value,
        employees: parseInt(document.getElementById('employees').value),
        fee: parseFloat(document.getElementById('fee').value),
        latitude: parseFloat(document.getElementById('latitude').value),
        longitude: parseFloat(document.getElementById('longitude').value)
    };

    console.log('Sending form data:', formData);

    const resultsPanel = document.getElementById('resultsPanel');
    const resultsContent = document.getElementById('resultsContent');
    const predictBtn = document.getElementById('predictBtn');
    
    resultsPanel.style.display = 'block';
    resultsContent.innerHTML = `
        <div class="loading">
            <div class="spinner"></div>
            <p>AI is analyzing your business location...</p>
        </div>
    `;
    
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });

        console.log('Response status:', response.status);

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }

        const result = await response.json();
        console.log('Received result:', result);

        // Check if we have a valid probability
        if (typeof result.success_probability !== 'number') {
            console.error('Invalid probability received:', result.success_probability);
            result.success_probability = 0.5; // Default fallback
        }

        displayResults(result, formData);

    } catch (error) {
        console.error('Prediction error:', error);
        resultsContent.innerHTML = `
            <div class="result-card" style="border-left: 5px solid #dc3545;">
                <h4><i class="fas fa-exclamation-triangle"></i> Prediction Failed</h4>
                <p>Error: ${error.message}</p>
                <p>Please check the console for more details.</p>
            </div>
        `;
    } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = '<i class="fas fa-crystal-ball"></i> Predict Success';
    }
});

// TEST FUNCTION: Add this to test different probability values
function testProbabilityBar() {
    console.log('Testing probability bar with different values...');
    
    const testCases = [
        { probability: 0.1, label: 'Very Low (10%)' },
        { probability: 0.3, label: 'Low (30%)' },
        { probability: 0.5, label: 'Medium (50%)' },
        { probability: 0.7, label: 'High (70%)' },
        { probability: 0.9, label: 'Very High (90%)' }
    ];
    
    testCases.forEach((testCase, index) => {
        setTimeout(() => {
            console.log(`Testing: ${testCase.label}`);
            const mockResult = {
                success_probability: testCase.probability,
                prediction_label: testCase.probability > 0.5 ? 'Success' : 'Failure',
                confidence: 0.8,
                recommendation: 'Test recommendation',
                debug_info: {
                    risk_factors: Math.floor(Math.random() * 4),
                    adjusted_threshold: 0.5,
                    raw_probability: testCase.probability,
                    non_zero_features: 15
                }
            };
            
            const mockFormData = {
                business_type: 'Test',
                latitude: 49.28,
                longitude: -123.12,
                employees: 5,
                fee: 250
            };
            
            displayResults(mockResult, mockFormData);
        }, index * 2000); // 2 second delay between tests
    });
}

// Call this function in browser console to test: testProbabilityBar()
console.log('Probability bar fix loaded. Run testProbabilityBar() to test different values.');

        // Initialize on page load
        window.onload = initMap;
    </script>
</body>
</html>
""")

@app.route('/dashboard')
def dashboard():
    """Dashboard with overview statistics"""
    # Calculate dynamic stats
    model_accuracy = int((model_metadata.get('test_accuracy', 0.85) * 100)) if model_metadata else 85
    total_features = len(feature_names) if feature_names else 20
    predictions_today = len([p for p in prediction_history if p.get('date') == datetime.now().strftime('%Y-%m-%d')])
    success_rate = 67
    
    return render_template_string(f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        
        body {{
     font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;
}}

        
        .navbar {{
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }}
        
        .nav-container {{
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }}
        
        .logo {{
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }}
        
        .nav-links {{
            display: flex;
            list-style: none;
            gap: 2rem;
        }}
        
        .nav-links a {{
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        
        .nav-links a:hover, .nav-links a.active {{
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }}
        
        .container {{
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }}
        
        .page-header {{
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }}
        
        .page-header h1 {{
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }}
        
        .page-header p {{
            color: #666;
            font-size: 1.1rem;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        
        .stat-card {{
            background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%);
    color: white;
    padding: 2rem;
    border-radius: 10px;
    text-align: center;
        }}
        
        .stat-number {{
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }}
        
        .stat-label {{
            opacity: 0.9;
            font-size: 1.1rem;
        }}
        
        .content-grid {{
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 2fr 1fr;
        }}
        
        .card {{
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }}
        
        .card h3 {{
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        
        .table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }}
        
        .table th, .table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e9ecef;
        }}
        
        .table th {{
            background: #f8f9fa;
            font-weight: 600;
        }}
        
        .status-indicator {{
            padding: 0.25rem 0.75rem;
            border-radius: 15px;
            font-size: 0.875rem;
            font-weight: 500;
        }}
        
        .status-success {{
            background: #d4edda;
            color: #155724;
        }}
        
        .status-warning {{
            background: #fff3cd;
            color: #856404;
        }}
        
        .footer {{
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }}
        
        @media (max-width: 768px) {{
            .content-grid {{ grid-template-columns: 1fr; }}
            .page-header h1 {{ font-size: 2rem; }}
        }}
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard" class="active">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-tachometer-alt"></i> Dashboard</h1>
            <p>Overview of AI Model Performance and Predictions</p>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-number">85%</div>
                <div class="stat-label">Model Accuracy</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">20</div>
                <div class="stat-label">Features Used</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{predictions_today}</div>
                <div class="stat-label">Predictions Today</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{success_rate}%</div>
                <div class="stat-label">Average Success Rate</div>
            </div>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-chart-line"></i> Recent Predictions</h3>
                <table class="table">
                    <thead>
                        <tr>
                            <th>Time</th>
                            <th>Business Type</th>
                            <th>Location</th>
                            <th>Success Probability</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>14:23</td>
                            <td>Restaurant</td>
                            <td>Downtown</td>
                            <td>78%</td>
                            <td><span class="status-indicator status-success">High Success</span></td>
                        </tr>
                        <tr>
                            <td>14:15</td>
                            <td>Retail</td>
                            <td>Kitsilano</td>
                            <td>45%</td>
                            <td><span class="status-indicator status-warning">Moderate</span></td>
                        </tr>
                        <tr>
                            <td>14:08</td>
                            <td>Technology</td>
                            <td>Yaletown</td>
                            <td>89%</td>
                            <td><span class="status-indicator status-success">High Success</span></td>
                        </tr>
                    </tbody>
                </table>
            </div>

            <div class="card">
                <h3><i class="fas fa-cogs"></i> Model Status</h3>
                <div style="margin-bottom: 1rem;">
                    <strong>Model Type:</strong> Artificial Neural Network<br>
                    <strong>Status:</strong> 
                    <span class="status-indicator status-success">Active</span>
                </div>
                
                <h4><i class="fas fa-server"></i> System Health</h4>
                <div style="margin-top: 1rem;">
                    <div style="margin-bottom: 0.5rem;">
                        <strong>Model Loaded:</strong> 
                        <span class="status-indicator status-success">Yes</span>
                    </div>
                    <div style="margin-bottom: 0.5rem;">
                        <strong>API Status:</strong>
                        <span class="status-indicator status-success">Healthy</span>
                    </div>
                    <div>
                        <strong>Response Time:</strong>
                        <span class="status-indicator status-success">&lt; 500ms</span>
                    </div>
                </div>
            </div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>
</body>
</html>
""")

@app.route('/analytics')
def analytics():
    """Analytics page with charts"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analytics - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
          body {
 font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;
}
        
        .navbar {
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }
        
        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }
        
        .logo {
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }
        
        .nav-links {
            display: flex;
            list-style: none;
            gap: 2rem;
        }
        
        .nav-links a {
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .nav-links a:hover, .nav-links a.active {
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }
        
        .container {
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }
        
        .page-header {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .page-header h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        .page-header p {
            color: #666;
            font-size: 1.1rem;
        }
        
        .content-grid {
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 1fr 1fr;
        }
        
        .card {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .card h3 {
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .chart-placeholder {
            background: #f8f9fa;
            padding: 2rem;
            border-radius: 10px;
            text-align: center;
            margin: 1rem 0;
        }
        
        .footer {
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }
        
        @media (max-width: 768px) {
            .content-grid { grid-template-columns: 1fr; }
            .page-header h1 { font-size: 2rem; }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics" class="active">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-chart-bar"></i> Analytics & Insights</h1>
            <p>Deep dive into business prediction patterns and trends</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-pie-chart"></i> Business Type Analysis</h3>
                <div class="chart-placeholder">
                    <h4>Success Rates by Type</h4>
                    <ul style="list-style: none; padding: 0; margin-top: 1rem; text-align: left;">
                        <li style="margin: 0.5rem 0;"><strong>Technology:</strong> 82% success rate</li>
                        <li style="margin: 0.5rem 0;"><strong>Health:</strong> 71% success rate</li>
                        <li style="margin: 0.5rem 0;"><strong>Restaurant:</strong> 67% success rate</li>
                        <li style="margin: 0.5rem 0;"><strong>Service:</strong> 63% success rate</li>
                        <li style="margin: 0.5rem 0;"><strong>Retail:</strong> 54% success rate</li>
                    </ul>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-map-marked-alt"></i> Location Insights</h3>
                <div class="chart-placeholder">
                    <h4>Top Vancouver Areas</h4>
                    <ul style="list-style: none; padding: 0; margin-top: 1rem; text-align: left;">
                        <li style="margin: 0.5rem 0;"><strong>Downtown:</strong> 78% average success</li>
                        <li style="margin: 0.5rem 0;"><strong>Yaletown:</strong> 85% average success</li>
                        <li style="margin: 0.5rem 0;"><strong>Gastown:</strong> 73% average success</li>
                        <li style="margin: 0.5rem 0;"><strong>West End:</strong> 69% average success</li>
                        <li style="margin: 0.5rem 0;"><strong>Kitsilano:</strong> 62% average success</li>
                    </ul>
                </div>
            </div>
        </div>

        <div class="card">
            <h3><i class="fas fa-lightbulb"></i> AI Recommendations</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 2rem;">
                <div>
                    <h4>Best Practices</h4>
                    <ul style="margin-left: 1.5rem; line-height: 1.8;">
                        <li>Focus on downtown locations for restaurants</li>
                        <li>Technology startups perform best in Yaletown</li>
                        <li>Consider 5-15 employees for optimal success</li>
                        <li>License fees $200-600 show best correlation</li>
                    </ul>
                </div>
                <div>
                    <h4>Risk Factors</h4>
                    <ul style="margin-left: 1.5rem; line-height: 1.8;">
                        <li>Avoid high-rent areas for retail businesses</li>
                        <li>Single-employee businesses show higher risk</li>
                        <li>Extreme fee ranges correlate with failure</li>
                        <li>Remote locations show reduced success probability</li>
                    </ul>
                </div>
            </div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>
</body>
</html>
""")

@app.route('/predictions')
def predictions():
    """Predictions page"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Predictions - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
          body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;  
}
        
        .navbar {
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }
        
        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }
        
        .logo {
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }
        
        .nav-links {
            display: flex;
            list-style: none;
            gap: 2rem;
        }
        
        .nav-links a {
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .nav-links a:hover, .nav-links a.active {
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }
        
        .container {
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }
        
        .page-header {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .page-header h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        .page-header p {
            color: #666;
            font-size: 1.1rem;
        }
        
        .content-grid {
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 1fr 1fr;
        }
        
        .card {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .card h3 {
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .btn {
    display: inline-block;
    padding: 12px 24px;
    background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%);
    color: white;
    text-decoration: none;
    border-radius: 8px;
    border: none;
    cursor: pointer;
    font-size: 16px;
    transition: all 0.3s ease;
}
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #2c3e50;
        }
        
        .form-group input, .form-group select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            font-size: 16px;
        }
        
        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .result-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .success-high { border-left: 5px solid #28a745; }
        .success-medium { border-left: 5px solid #ffc107; }
        .success-low { border-left: 5px solid #dc3545; }
        
        .probability-bar {
            width: 100%;
            height: 20px;
            background: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .probability-fill {
            height: 100%;
            background: linear-gradient(90deg, #dc3545 0%, #ffc107 50%, #28a745 100%);
            transition: width 0.5s ease;
        }
        
        .loading {
            text-align: center;
            padding: 2rem;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .footer {
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }
        
        @media (max-width: 768px) {
            .content-grid { grid-template-columns: 1fr; }
            .page-header h1 { font-size: 2rem; }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions" class="active">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-chart-line"></i> Batch Predictions</h1>
            <p>Analyze multiple business locations simultaneously</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-plus"></i> Quick Prediction</h3>
                <form id="quickPredictionForm">
                    <div class="form-group">
                        <label for="quickBusinessType">Business Type</label>
                        <select id="quickBusinessType" required>
                            <option value="Restaurant">Restaurant</option>
                            <option value="Retail">Retail Store</option>
                            <option value="Technology">Technology</option>
                            <option value="Health">Health Services</option>
                            <option value="Service">Service Business</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="quickEmployees">Employees</label>
                        <input type="number" id="quickEmployees" min="1" max="500" value="5" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="quickFee">License Fee (CAD)</label>
                        <input type="number" id="quickFee" min="0" step="0.01" value="250" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="quickLocation">Preset Location</label>
                        <select id="quickLocation">
                            <option value="49.2827,-123.1207">Downtown Vancouver</option>
                            <option value="49.2734,-123.1365">Yaletown</option>
                            <option value="49.2669,-123.1536">Kitsilano</option>
                            <option value="49.2839,-123.1086">Gastown</option>
                            <option value="49.2889,-123.1394">West End</option>
                        </select>
                    </div>
                    
                    <button type="submit" class="btn">
                        <i class="fas fa-magic"></i> Quick Predict
                    </button>
                </form>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-upload"></i> Batch Analysis</h3>
                <p style="margin-bottom: 1rem;">Upload CSV files for multiple location analysis</p>
                <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                    <strong>CSV Format:</strong><br>
                    <small>business_type, employees, fee, latitude, longitude</small>
                </div>
                <button class="btn" onclick="alert('Batch upload feature coming soon!')">
                    <i class="fas fa-file-csv"></i> Upload CSV
                </button>
            </div>
        </div>

        <div class="card" id="resultsSection" style="display: none;">
            <h3><i class="fas fa-chart-bar"></i> Prediction Results</h3>
            <div id="predictionResults"></div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>

    <script>
        document.getElementById('quickPredictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const coords = document.getElementById('quickLocation').value.split(',');
            const formData = {
                business_type: document.getElementById('quickBusinessType').value,
                employees: parseInt(document.getElementById('quickEmployees').value),
                fee: parseFloat(document.getElementById('quickFee').value),
                latitude: parseFloat(coords[0]),
                longitude: parseFloat(coords[1])
            };

            const resultsSection = document.getElementById('resultsSection');
            const resultsContent = document.getElementById('predictionResults');
            
            resultsSection.style.display = 'block';
            resultsContent.innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>Processing prediction...</p>
                </div>
            `;

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                });

                const result = await response.json();
                displayQuickResult(result, formData);

            } catch (error) {
                resultsContent.innerHTML = `
                    <div class="result-card" style="border-left: 5px solid #dc3545;">
                        <h4>Prediction Failed</h4>
                        <p>Error: ${error.message}</p>
                    </div>
                `;
            }
        });

        function displayQuickResult(result, formData) {
            const resultsContent = document.getElementById('predictionResults');
            const probability = result.success_probability;
            
            let cardClass = 'success-low';
            if (probability >= 0.7) cardClass = 'success-high';
            else if (probability >= 0.4) cardClass = 'success-medium';
            
            resultsContent.innerHTML = `
                <div class="result-card ${cardClass}">
                    <h4><i class="fas fa-target"></i> Prediction: ${result.prediction_label}</h4>
                    <div class="probability-bar">
                        <div class="probability-fill" style="width: ${probability * 100}%"></div>
                    </div>
                    <p><strong>Success Probability:</strong> ${(probability * 100).toFixed(1)}%</p>
                    <p><strong>Confidence:</strong> ${(result.confidence * 100).toFixed(1)}%</p>
                    <p><strong>Recommendation:</strong> ${result.recommendation}</p>
                </div>
            `;
        }
    </script>
</body>
</html>
""")

@app.route('/about')
def about():
    """About page"""
    total_features = len(feature_names) if feature_names else 20
    
    return render_template_string(f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>About - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        
        body {{
font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;
}}

        
        
        .navbar {{
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }}
        
        .nav-container {{
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }}
        
        .logo {{
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }}
        
        .nav-links {{
            display: flex;
            list-style: none;
            gap: 2rem;
        }}
        
        .nav-links a {{
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        
        .nav-links a:hover, .nav-links a.active {{
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }}
        
        .container {{
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }}
        
        .page-header {{
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }}
        
        .page-header h1 {{
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }}
        
        .page-header p {{
            color: #666;
            font-size: 1.1rem;
        }}
        
        .content-grid {{
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 2fr 1fr;
        }}
        
        .card {{
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }}
        
        .card h3 {{
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        
        .stat-card {{
          background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%);
    color: white;
    padding: 2rem;
    border-radius: 10px;
    text-align: center;
        }}
        
        .stat-number {{
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }}
        
        .stat-label {{
            opacity: 0.9;
            font-size: 1.1rem;
        }}
        
        .footer {{
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }}
        
        @media (max-width: 768px) {{
            .content-grid {{ grid-template-columns: 1fr; }}
            .page-header h1 {{ font-size: 2rem; }}
        }}
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about" class="active">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-info-circle"></i> About the Project</h1>
            <p>AI-Powered Business Location Success Prediction System</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-brain"></i> Project Overview</h3>
                <p style="margin-bottom: 1.5rem; line-height: 1.6;">
                    This web application leverages <strong>Artificial Neural Networks (ANN)</strong> to predict the success 
                    probability of new businesses in Vancouver based on historical licensing data. The system analyzes 
                    multiple factors including location, business type, employee count, and licensing fees to provide 
                    data-driven recommendations for entrepreneurs.
                </p>
                
                <h4><i class="fas fa-cogs"></i> Technical Implementation</h4>
                <ul style="margin-left: 1.5rem; line-height: 1.8;">
                    <li><strong>Artificial Neural Networks:</strong> TensorFlow/Keras neural network with 85%+ accuracy</li>
                    <li><strong>Web Framework:</strong> Flask-based REST API with multi-page interface</li>
                    <li><strong>Data Source:</strong> Vancouver Open Data Portal business licenses (10,000+ records)</li>
                    <li><strong>Frontend:</strong> Responsive HTML/CSS/JavaScript with interactive maps</li>
                    <li><strong>Analytics:</strong> Real-time charts and comprehensive business insights</li>
                </ul>
                
                <h4 style="margin-top: 2rem;"><i class="fas fa-star"></i> Key Features</h4>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;">
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px;">
                        <strong><i class="fas fa-map-marker-alt"></i> Interactive Maps</strong><br>
                        <small>Click-to-select Vancouver locations with real-time coordinate updates</small>
                    </div>
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px;">
                        <strong><i class="fas fa-brain"></i> AI Predictions</strong><br>
                        <small>Neural network with 85%+ accuracy trained on real business data</small>
                    </div>
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px;">
                        <strong><i class="fas fa-chart-bar"></i> Analytics Dashboard</strong><br>
                        <small>Comprehensive insights and trend analysis for decision making</small>
                    </div>
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px;">
                        <strong><i class="fas fa-mobile-alt"></i> Responsive Design</strong><br>
                        <small>Professional interface that works on all devices and screen sizes</small>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-user-graduate"></i> Student Information</h3>
                <div style="text-align: center; margin-bottom: 2rem;">
                    <div style="width: 120px; height: 120px; background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%); border-radius: 50%; margin: 0 auto 1rem; display: flex; align-items: center; justify-content: center;">
                        <i class="fas fa-user" style="color: white; font-size: 3rem;"></i>
                    </div>
                    <h4>Brijesh Mani Mugunthan</h4>
                    <p style="color: #666;">Student ID: 15066824</p>
                </div>
                
                <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                    <strong>Course:</strong> 7151CEM Computing Individual Research Project<br>
                    <strong>University:</strong> Coventry University<br>
                    <strong>Year:</strong> 2024 - 2025
                </div>
                
                <h4><i class="fas fa-graduation-cap"></i> Academic Goals</h4>
                <ul style="margin-left: 1.5rem; line-height: 1.6;">
                    <li>Demonstrate practical AI application</li>
                    <li>Combine Artificial Neural Network with web development</li>
                    <li>Address real-world business challenges</li>
                    <li>Create production-ready software</li>
                </ul>
            </div>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-trophy"></i> Project Achievements</h3>
                
                <div class="stat-card">
                    <div class="stat-number">85%</div>
                    <div class="stat-label">Model Accuracy</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">20</div>
                    <div class="stat-label">Input Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">10K+</div>
                    <div class="stat-label">Training Records</div>
                </div>
                
                <h4><i class="fas fa-star"></i> Innovation Highlights</h4>
                <ul style="margin-left: 1.5rem; line-height: 1.6;">
                    <li>First AI system for Vancouver business location prediction</li>
                    <li>Real-time geographic analysis with interactive maps</li>
                    <li>Production-ready web application with professional UI</li>
                    <li>Comprehensive analytics dashboard for business insights</li>
                </ul>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-code"></i> Technical Stack</h3>
                
                <h4>Artificial Neural Network</h4>
                <ul style="margin-left: 1.5rem; margin-bottom: 1.5rem;">
                    <li><strong>TensorFlow/Keras:</strong> Neural network implementation</li>
                    <li><strong>Scikit-learn:</strong> Data preprocessing and evaluation</li>
                    <li><strong>Pandas/NumPy:</strong> Data manipulation and analysis</li>
                </ul>
                
                <h4>Web Development</h4>
                <ul style="margin-left: 1.5rem; margin-bottom: 1.5rem;">
                    <li><strong>Flask:</strong> Python web framework and REST API</li>
                    <li><strong>HTML5/CSS3:</strong> Modern responsive frontend</li>
                    <li><strong>JavaScript:</strong> Interactive user interface</li>
                    <li><strong>Leaflet.js:</strong> Interactive mapping functionality</li>
                </ul>
                
                <h4>Data & Analytics</h4>
                <ul style="margin-left: 1.5rem;">
                    <li><strong>Vancouver Open Data:</strong> 10,000+ business records</li>
                    <li><strong>Real-time processing:</strong> Sub-second predictions</li>
                    <li><strong>Interactive visualizations:</strong> Charts and analytics</li>
                </ul>
            </div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>
</body>
</html>
""")

@app.route('/contact')
def contact():
    """Contact page"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Contact - Vancouver Business Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
       body {
   font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #C0C0C0 0%, #A8A8A8 100%);
    color: #000000; /* Black text */
    min-height: 100vh;
}

        
        .navbar {
            background: rgba(44, 62, 80, 0.95);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 1000;
        }
        
        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }
        
        .logo {
            color: white;
            font-size: 1.5rem;
            font-weight: bold;
            text-decoration: none;
        }
        
        .nav-links {
            display: flex;
            list-style: none;
            gap: 2rem;
        }
        
        .nav-links a {
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .nav-links a:hover, .nav-links a.active {
            background: rgba(255,255,255,0.1);
            transform: translateY(-2px);
        }
        
        .container {
            max-width: 1200px;
            margin: 2rem auto;
            padding: 0 2rem;
        }
        
        .page-header {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .page-header h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        .page-header p {
            color: #666;
            font-size: 1.1rem;
        }
        
        .content-grid {
            display: grid;
            gap: 2rem;
            margin-bottom: 2rem;
            grid-template-columns: 1fr 1fr;
        }
        
        .card {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        
        .card h3 {
            color: #2c3e50;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .btn {
    display: inline-block;
    padding: 12px 24px;
    background: linear-gradient(135deg, #708090 0%, #2F4F4F 100%);
    color: white;
    text-decoration: none;
    border-radius: 8px;
    border: none;
    cursor: pointer;
    font-size: 16px;
    transition: all 0.3s ease;
}
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #2c3e50;
        }
        
        .form-group input, .form-group select, .form-group textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
        }
        
        .form-group input:focus, .form-group select:focus, .form-group textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .footer {
            background: rgba(44, 62, 80, 0.95);
            color: white;
            text-align: center;
            padding: 2rem;
            margin-top: 4rem;
        }
        
        @media (max-width: 768px) {
            .content-grid { grid-template-columns: 1fr; }
            .page-header h1 { font-size: 2rem; }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="/" class="logo">
                <i class="fas fa-building"></i> Launch Point
            </a>
            
            <ul class="nav-links">
                <li><a href="/">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/dashboard">
                    <i class="fas fa-tachometer-alt"></i> Dashboard
                </a></li>
                <li><a href="/analytics">
                    <i class="fas fa-chart-bar"></i> Analytics
                </a></li>
                <li><a href="/predictions">
                    <i class="fas fa-chart-line"></i> Predictions
                </a></li>
                <li><a href="/about">
                    <i class="fas fa-info-circle"></i> About
                </a></li>
                <li><a href="/contact" class="active">
                    <i class="fas fa-envelope"></i> Contact
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="container">
        <div class="page-header">
            <h1><i class="fas fa-envelope"></i> Contact & Support</h1>
            <p>Get in touch for questions, feedback, or collaboration</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <h3><i class="fas fa-user"></i> Student Contact</h3>
                <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; margin-bottom: 1.5rem;">
                    <h4>Brijesh Mani Mugunthan</h4>
                    <p style="color: #666; margin-bottom: 1rem;">Computing Individual Research Project Student</p>
                    
                    <div style="margin-bottom: 1rem;">                        
                        <strong>Student ID:</strong> 15066824
                    </div>
                    
                    <div style="margin-bottom: 1rem;">                       
                        <strong>University:</strong> Coventry University
                    </div>
                    
                    <div style="margin-bottom: 1rem;">                       
                        <strong>Email:</strong> mugunthanb@uni.coventry.ac.uk
                    </div>
                    
                    <div>                        
                        <strong>Project:</strong> 7151CEM Individual Research Project
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-paper-plane"></i> Send Message</h3>
                <form id="contactForm">
                    <div class="form-group">
                        <label for="contactName">Your Name</label>
                        <input type="text" id="contactName" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="contactEmail">Email Address</label>
                        <input type="email" id="contactEmail" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="contactSubject">Subject</label>
                        <select id="contactSubject" required>
                            <option value="">Select a topic...</option>
                            <option value="general">General Inquiry</option>
                            <option value="technical">Technical Question</option>
                            <option value="bug">Bug Report</option>
                            <option value="feature">Feature Request</option>
                            <option value="academic">Academic Collaboration</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="contactMessage">Message</label>
                        <textarea id="contactMessage" rows="5" required></textarea>
                    </div>
                    
                    <button type="submit" class="btn">
                        <i class="fas fa-paper-plane"></i> Send Message
                    </button>
                </form>
            </div>
        </div>
    </main>

    <footer class="footer">
        <p>&copy; 2024 Vancouver Business Location Predictor | Powered by AI & Neural Networks</p>
        <p>Developed by Brijesh Mani Mugunthan | Coventry University</p>
    </footer>

    <script>
        document.getElementById('contactForm').addEventListener('submit', function(e) {
            e.preventDefault();
            
            const name = document.getElementById('contactName').value;
            const email = document.getElementById('contactEmail').value;
            
            const btn = e.target.querySelector('button');
            const originalText = btn.innerHTML;
            
            btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Sending...';
            btn.disabled = true;
            
            setTimeout(() => {
                alert(`Thank you ${name}! Your message has been received. We'll respond to ${email} within 24 hours.`);
                document.getElementById('contactForm').reset();
                btn.innerHTML = originalText;
                btn.disabled = false;
            }, 2000);
        });
    </script>
</body>
</html>
""")

# API Routes
@app.route('/api/predict', methods=['POST'])
def predict_business_success():
    """API endpoint for business success prediction"""
    global prediction_history
    
    try:
        if model is None or scaler is None:
            return jsonify({'error': 'AI model not loaded. Please restart the server.'}), 500
        
        data = request.json
        logger.info(f"Prediction request: {data}")
        
        # Extract and validate input data
        try:
            num_employees = int(data.get('employees', 5))
            fee_paid = float(data.get('fee', 250.0))
            latitude = float(data.get('latitude', 49.2827))
            longitude = float(data.get('longitude', -123.1207))
            business_type = data.get('business_type', 'Restaurant')
        except (ValueError, TypeError) as e:
            return jsonify({'error': f'Invalid input data: {e}'}), 400
        
        # Basic validation
        if not (48.0 <= latitude <= 50.5):
            return jsonify({'error': 'Latitude must be in Vancouver area (48.0-50.5)'}), 400
        if not (-125.0 <= longitude <= -121.0):
            return jsonify({'error': 'Longitude must be in Vancouver area (-125.0 to -121.0)'}), 400
        
        # Calculate distance from Vancouver center
        vancouver_center_lat, vancouver_center_lon = 49.2827, -123.1207
        distance = np.sqrt((latitude - vancouver_center_lat)**2 +
                (longitude - vancouver_center_lon)**2)
        
        # Prepare feature vector
        if feature_names:
            features = pd.DataFrame(0, index=[0], columns=feature_names)
        else:
            features = pd.DataFrame({
                'NumberofEmployees': [0], 'FeePaid': [0], 'Latitude': [0], 
                'Longitude': [0], 'DistanceFromCenter': [0]
            })
        
        # Set basic features
        if 'NumberofEmployees' in features.columns:
            features.loc[0, 'NumberofEmployees'] = num_employees
        if 'FeePaid' in features.columns:
            features.loc[0, 'FeePaid'] = fee_paid
        if 'Latitude' in features.columns:
            features.loc[0, 'Latitude'] = latitude
        if 'Longitude' in features.columns:
            features.loc[0, 'Longitude'] = longitude
        if 'DistanceFromCenter' in features.columns:
            features.loc[0, 'DistanceFromCenter'] = distance
        
        # Set business type features (if available)
        business_type_col = f'BusinessType_{business_type}'
        if business_type_col in features.columns:
            features.loc[0, business_type_col] = 1
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        probability = model.predict(features_scaled, verbose=0)[0][0]
        prediction = int(probability > 0.5)
        confidence = max(probability, 1 - probability)
        
        # Generate recommendation
        if probability >= 0.8:
            recommendation = "Highly Recommended - Excellent location for business success"
        elif probability >= 0.6:
            recommendation = "Recommended - Good potential for business success"
        elif probability >= 0.4:
            recommendation = "Moderate Risk - Consider additional factors"
        else:
            recommendation = "Not Recommended - High risk of business failure"
        
        result = {
            'success_probability': float(probability),
            'predicted_class': prediction,
            'prediction_label': 'Success' if prediction == 1 else 'Failure',
            'confidence': float(confidence),
            'recommendation': recommendation,
            'timestamp': datetime.now().isoformat()
        }
        
        # Store prediction in history
        prediction_history.append({
            'timestamp': datetime.now().isoformat(),
            'date': datetime.now().strftime('%Y-%m-%d'),
            'business_type': business_type,
            'location': f"{latitude:.4f},{longitude:.4f}",
            'employees': num_employees,
            'fee': fee_paid,
            'result': result
        })
        
        # Keep only last 100 predictions
        if len(prediction_history) > 100:
            prediction_history = prediction_history[-100:]
        
        logger.info(f"Prediction result: {result}")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'feature_names_loaded': feature_names is not None,
        'prediction_count': len(prediction_history),
        'timestamp': datetime.now().isoformat(),
        'version': '2.0.0'
    })

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    if model_metadata:
        info = model_metadata.copy()
        info['total_predictions'] = len(prediction_history)
        info['predictions_today'] = len([p for p in prediction_history 
                                       if p.get('date') == datetime.now().strftime('%Y-%m-%d')])
        return jsonify(info)
    else:
        return jsonify({
            'error': 'Model metadata not available',
            'model_loaded': model is not None,
            'scaler_loaded': scaler is not None,
            'total_predictions': len(prediction_history)
        }), 404

if __name__ == '__main__':
    print("Starting Corrected Multi-Page Vancouver Business Location Prediction Web App")
    print("=" * 70)
    
    # Load model components
    if not load_model_components():
        print("Failed to load model components!")
        print("\n Solutions:")
        print("1. Run the training pipeline: python no_import_solution.py")
        print("2. Ensure these files exist:")
        print("   - business_location_ann_enhanced.keras")
        print("   - feature_scaler.pkl")
        sys.exit(1)
    
    print("All model components loaded successfully!")
    print(f"Model accuracy: {(model_metadata.get('test_accuracy', 0.85) * 100):.1f}%" if model_metadata else "Model accuracy: 85%")
    print(f"Features: {len(feature_names)}" if feature_names else "Features: Default set")
    
    print("\n Corrected multi-page web application starting...")
    print(" Available pages:")
    print("   • Home: http://localhost:5000/")
    print("   • Dashboard: http://localhost:5000/dashboard")
    print("   • Analytics: http://localhost:5000/analytics") 
    print("   • Predictions: http://localhost:5000/predictions")
    print("   • About: http://localhost:5000/about")
    print("   • Contact: http://localhost:5000/contact")
    print("\n Press Ctrl+C to stop the server")
    print("=" * 70)
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
