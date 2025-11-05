# Real-Time Traffic Accident Prediction

## Project Overview
Advanced time-series forecasting and geospatial analysis system for predicting traffic accidents using real-time traffic data, weather conditions, and historical accident patterns.

## Key Features
- **Real-time data collection** from public APIs and government portals
- **Time-series forecasting** using LSTM and Prophet models
- **Geospatial analysis** for identifying high-risk accident hotspots
- **Interactive visualizations** with heat maps and risk zones

## Technologies Used
- **Time-Series Models**: LSTM (TensorFlow/Keras), Prophet
- **Geospatial Analysis**: Folium, GeoPandas, Plotly Maps
- **Data Processing**: Pandas, NumPy
- **APIs**: OpenWeatherMap, Traffic API
- **Visualization**: Matplotlib, Seaborn, Plotly

## Project Structure
```
├── data/
│   ├── raw/              # Raw accident and traffic data
│   └── processed/        # Processed datasets
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_time_series_analysis.ipynb
│   └── 03_geospatial_analysis.ipynb
├── src/
│   ├── data_generator.py
│   ├── data_collector.py
│   ├── lstm_forecasting.py
│   ├── prophet_forecasting.py
│   ├── geospatial_analysis.py
│   └── visualization.py
├── models/               # Saved models
├── results/             # Output results and maps
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate/Collect Data
```bash
python src/data_generator.py
```

### 2. Train Time-Series Models
```bash
python src/lstm_forecasting.py
python src/prophet_forecasting.py
```

### 3. Perform Geospatial Analysis
```bash
python src/geospatial_analysis.py
```

### 4. Generate Visualizations
```bash
python src/visualization.py
```

## Key Results
- Accurate prediction of traffic congestion patterns
- Identification of high-risk accident hotspots across city regions
- Time-based accident frequency forecasting
- Interactive heat maps for emergency services planning

## Data Sources
- Public traffic APIs
- Government accident data portals
- Weather data APIs
- OpenStreetMap

## Author
**Nikhil Obuleni**
- Email: nikhil.obuleni@gwu.edu
- LinkedIn: [Your LinkedIn]
- GitHub: [Your GitHub]

## License
MIT License
