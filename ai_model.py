import numpy as np
from sklearn.ensemble import IsolationForest

class VehicleHealthModel:
    def __init__(self, contamination=0.1):
        """
        Contamination refers to the expected percentage of anomalies in the dataset.
        For vehicle predictions, assuming roughly 10% data points might be anomalous 
        behavior preceding a failure.
        """
        self.model = IsolationForest(
            n_estimators=100, 
            contamination=contamination, 
            random_state=42
        )
        self.is_trained = False

    def train(self, training_data):
        """
        Train the isolation forest on historical data
        """
        if training_data.empty:
            print("No training data provided.")
            return False
            
        self.model.fit(training_data)
        self.is_trained = True
        return True

    def predict(self, new_data):
        """
        Predict if new data points are normal or anomalous.
        Returns 1 for normal, -1 for anomalous.
        """
        if not self.is_trained:
             # Train on the first batch if not trained
             print("Model not trained, training on initial batch...")
             self.train(new_data)
        
        predictions = self.model.predict(new_data)
        return predictions

    def get_anomaly_scores(self, data):
        """
        Get the anomaly score for the data.
        Negative scores are anomalies, positive are normal.
        Lower score = more anomalous.
        """
        if not self.is_trained:
            return np.zeros(len(data))
            
        scores = self.model.decision_function(data)
        return scores
        
    def calculate_failure_probability(self, scores):
        """
        Convert raw anomaly scores into a user-friendly failure probability percentage.
        Scores generally range from -0.5 to 0.5.
        """
        # A simple linear map where 0 -> 50% probability
        # -0.2 -> 90% probability
        # +0.2 -> 10% probability
        
        probabilities = []
        for s in scores:
            # Shift and inverse scale so negative score = high prob
            prob = 50 - (s * 200) 
            
            # Clamp between 0 and 100
            prob = max(0, min(100, prob))
            probabilities.append(prob)
            
        return probabilities
        
    def analyze_health(self, features_df):
        """
        Main pipeline function connecting preprocessed data to results
        """
        predictions = self.predict(features_df)
        scores = self.get_anomaly_scores(features_df)
        probs = self.calculate_failure_probability(scores)
        
        # Add results to a result dataframe
        results = features_df.copy()
        
        # ML Predictions
        is_anomaly = [True if p == -1 else False for p in predictions]
        
        # Hard limits for extreme degradation ensuring micro-failures eventually 
        # become undeniable faults if ignored.
        for i in range(len(results)):
            row = results.iloc[i]
            
            # If values cross critical thresholds, force anomaly to True and 
            # max out the failure probability.
            if row.get('temperature', 0) > 115 or \
               row.get('vibration', 0) > 40 or \
               row.get('voltage', 14) < 12.5:
                   is_anomaly[i] = True
                   # Overwrite the probability to a very high number
                   probs[i] = max(probs[i], 98.0)
                   
        results['is_anomaly'] = is_anomaly
        results['anomaly_score'] = scores
        results['failure_probability'] = probs
        
        return results
