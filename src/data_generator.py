"""
Data Generator for Traffic Accident Prediction
Generates synthetic traffic and accident data with realistic patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

class TrafficDataGenerator:
    def __init__(self, n_days=730, n_locations=100):
        """
        Initialize traffic data generator

        Parameters:
        -----------
        n_days : int
            Number of days of historical data (2 years)
        n_locations : int
            Number of geographic locations/intersections
        """
        self.n_days = n_days
        self.n_locations = n_locations
        self.start_date = datetime.now() - timedelta(days=n_days)

        # Define city bounds (example: Washington DC area)
        self.lat_min, self.lat_max = 38.80, 39.00
        self.lon_min, self.lon_max = -77.15, -76.90

    def generate_locations(self):
        """Generate geographic locations (intersections/road segments)"""
        print("Generating locations...")

        locations = []
        for loc_id in range(self.n_locations):
            # Random location within bounds
            latitude = np.random.uniform(self.lat_min, self.lat_max)
            longitude = np.random.uniform(self.lon_min, self.lon_max)

            # Road type affects accident risk
            road_type = np.random.choice(
                ['Highway', 'Main_Road', 'Residential', 'Intersection'],
                p=[0.2, 0.3, 0.3, 0.2]
            )

            # Speed limit
            if road_type == 'Highway':
                speed_limit = np.random.choice([55, 65, 70])
            elif road_type == 'Main_Road':
                speed_limit = np.random.choice([35, 45])
            else:
                speed_limit = np.random.choice([25, 30, 35])

            # Traffic density (inherent to location)
            traffic_density = np.random.choice(['Low', 'Medium', 'High'], p=[0.3, 0.4, 0.3])

            locations.append({
                'location_id': f'LOC_{loc_id:03d}',
                'latitude': round(latitude, 6),
                'longitude': round(longitude, 6),
                'road_type': road_type,
                'speed_limit': speed_limit,
                'traffic_density': traffic_density
            })

        return pd.DataFrame(locations)

    def generate_weather_data(self):
        """Generate weather conditions"""
        print("Generating weather data...")

        weather_data = []
        dates = pd.date_range(start=self.start_date, periods=self.n_days, freq='D')

        for date in dates:
            # Seasonal temperature variation
            day_of_year = date.dayofyear
            base_temp = 60 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            temperature = base_temp + np.random.normal(0, 5)

            # Weather conditions
            weather_condition = np.random.choice(
                ['Clear', 'Cloudy', 'Rain', 'Snow', 'Fog'],
                p=[0.5, 0.25, 0.15, 0.05, 0.05]
            )

            # Adjust temp based on condition
            if weather_condition == 'Snow':
                temperature = min(temperature, 35)
            elif weather_condition == 'Rain':
                temperature = temperature - 5

            # Visibility (miles)
            if weather_condition == 'Fog':
                visibility = np.random.uniform(0.5, 2)
            elif weather_condition in ['Rain', 'Snow']:
                visibility = np.random.uniform(2, 5)
            else:
                visibility = np.random.uniform(8, 10)

            # Precipitation
            if weather_condition in ['Rain', 'Snow']:
                precipitation = np.random.uniform(0.1, 2.0)
            else:
                precipitation = 0

            weather_data.append({
                'date': date,
                'temperature': round(temperature, 1),
                'weather_condition': weather_condition,
                'visibility': round(visibility, 2),
                'precipitation': round(precipitation, 2),
                'wind_speed': round(np.random.uniform(0, 25), 1)
            })

        return pd.DataFrame(weather_data)

    def generate_traffic_flow(self, locations_df, weather_df):
        """Generate hourly traffic flow data"""
        print("Generating traffic flow data...")

        traffic_data = []

        for day in range(0, self.n_days, 7):  # Weekly sampling
            current_date = self.start_date + timedelta(days=day)
            weather = weather_df[weather_df['date'].dt.date == current_date.date()].iloc[0]

            for hour in range(24):
                timestamp = current_date + timedelta(hours=hour)

                # Time-based patterns
                day_of_week = timestamp.weekday()
                is_rush_hour = hour in [7, 8, 9, 16, 17, 18]
                is_weekend = day_of_week >= 5

                # Sample locations for this hour
                sample_locations = locations_df.sample(n=min(30, len(locations_df)))

                for _, location in sample_locations.iterrows():
                    # Base traffic volume
                    if location['traffic_density'] == 'Low':
                        base_volume = 100
                    elif location['traffic_density'] == 'Medium':
                        base_volume = 300
                    else:
                        base_volume = 600

                    # Apply modifiers
                    volume_modifier = 1.0

                    if is_rush_hour and not is_weekend:
                        volume_modifier *= 2.5
                    elif is_weekend and hour in range(10, 20):
                        volume_modifier *= 1.3

                    # Weather impact
                    if weather['weather_condition'] in ['Rain', 'Snow']:
                        volume_modifier *= 0.7
                    elif weather['weather_condition'] == 'Fog':
                        volume_modifier *= 0.8

                    traffic_volume = int(base_volume * volume_modifier * np.random.uniform(0.8, 1.2))

                    # Average speed (affected by volume and weather)
                    speed_ratio = min(1.0, 1 - (traffic_volume / (base_volume * 3)))
                    avg_speed = location['speed_limit'] * speed_ratio

                    if weather['weather_condition'] in ['Rain', 'Snow', 'Fog']:
                        avg_speed *= 0.8

                    # Congestion level
                    if traffic_volume > base_volume * 2:
                        congestion_level = 'High'
                    elif traffic_volume > base_volume * 1.2:
                        congestion_level = 'Medium'
                    else:
                        congestion_level = 'Low'

                    traffic_data.append({
                        'timestamp': timestamp,
                        'location_id': location['location_id'],
                        'traffic_volume': traffic_volume,
                        'average_speed': round(avg_speed, 1),
                        'congestion_level': congestion_level,
                        'hour': hour,
                        'day_of_week': day_of_week,
                        'is_rush_hour': int(is_rush_hour),
                        'is_weekend': int(is_weekend)
                    })

        return pd.DataFrame(traffic_data)

    def generate_accidents(self, locations_df, weather_df, traffic_df):
        """Generate accident data based on risk factors"""
        print("Generating accident data...")

        accidents = []
        accident_id = 0

        # Merge traffic with weather
        traffic_df['date'] = pd.to_datetime(traffic_df['timestamp']).dt.date
        weather_df['date_only'] = weather_df['date'].dt.date

        for _, traffic in traffic_df.iterrows():
            location = locations_df[locations_df['location_id'] == traffic['location_id']].iloc[0]
            weather = weather_df[weather_df['date_only'] == traffic['date']].iloc[0]

            # Calculate accident probability based on risk factors
            accident_prob = 0.001  # Base probability

            # Weather factors
            if weather['weather_condition'] == 'Rain':
                accident_prob *= 2.5
            elif weather['weather_condition'] == 'Snow':
                accident_prob *= 4.0
            elif weather['weather_condition'] == 'Fog':
                accident_prob *= 3.0

            if weather['visibility'] < 2:
                accident_prob *= 2.0

            # Traffic factors
            if traffic['congestion_level'] == 'High':
                accident_prob *= 1.8
            elif traffic['congestion_level'] == 'Medium':
                accident_prob *= 1.3

            # Location factors
            if location['road_type'] == 'Highway':
                accident_prob *= 1.5
            elif location['road_type'] == 'Intersection':
                accident_prob *= 2.0

            if location['traffic_density'] == 'High':
                accident_prob *= 1.4

            # Time factors
            if traffic['is_rush_hour']:
                accident_prob *= 1.5

            # Night time (low visibility)
            if traffic['hour'] >= 22 or traffic['hour'] <= 5:
                accident_prob *= 1.8

            # Speed factor
            if traffic['average_speed'] > location['speed_limit'] * 0.9:
                accident_prob *= 1.3

            # Generate accident
            if np.random.random() < accident_prob:
                severity = np.random.choice(
                    ['Minor', 'Moderate', 'Severe', 'Fatal'],
                    p=[0.6, 0.25, 0.12, 0.03]
                )

                accidents.append({
                    'accident_id': f'ACC_{accident_id:06d}',
                    'timestamp': traffic['timestamp'],
                    'location_id': location['location_id'],
                    'latitude': location['latitude'],
                    'longitude': location['longitude'],
                    'severity': severity,
                    'weather_condition': weather['weather_condition'],
                    'temperature': weather['temperature'],
                    'visibility': weather['visibility'],
                    'road_type': location['road_type'],
                    'speed_limit': location['speed_limit'],
                    'traffic_volume': traffic['traffic_volume'],
                    'average_speed': traffic['average_speed'],
                    'congestion_level': traffic['congestion_level'],
                    'hour': traffic['hour'],
                    'day_of_week': traffic['day_of_week'],
                    'is_rush_hour': traffic['is_rush_hour'],
                    'is_weekend': traffic['is_weekend']
                })

                accident_id += 1

        return pd.DataFrame(accidents)

    def generate_and_save(self):
        """Generate all data and save to files"""
        # Generate datasets
        locations_df = self.generate_locations()
        weather_df = self.generate_weather_data()
        traffic_df = self.generate_traffic_flow(locations_df, weather_df)
        accidents_df = self.generate_accidents(locations_df, weather_df, traffic_df)

        # Save data
        output_dir = '../data/raw'
        os.makedirs(output_dir, exist_ok=True)

        locations_df.to_csv(f'{output_dir}/locations.csv', index=False)
        weather_df.to_csv(f'{output_dir}/weather_data.csv', index=False)
        traffic_df.to_csv(f'{output_dir}/traffic_flow.csv', index=False)
        accidents_df.to_csv(f'{output_dir}/accidents.csv', index=False)

        print(f"\n=== Data Generation Complete ===")
        print(f"Locations: {len(locations_df):,}")
        print(f"Weather records: {len(weather_df):,}")
        print(f"Traffic flow records: {len(traffic_df):,}")
        print(f"Accident records: {len(accidents_df):,}")
        print(f"\nFiles saved to: {output_dir}/")

        # Summary statistics
        print("\n=== Accident Statistics ===")
        print(accidents_df['severity'].value_counts())
        print(f"\nAccidents by weather:")
        print(accidents_df['weather_condition'].value_counts())

        return locations_df, weather_df, traffic_df, accidents_df


if __name__ == "__main__":
    generator = TrafficDataGenerator(n_days=730, n_locations=100)
    locations, weather, traffic, accidents = generator.generate_and_save()
