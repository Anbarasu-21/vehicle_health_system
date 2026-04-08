import pandas as pd
import os
import random
# import firebase_admin
# from firebase_admin import credentials, db

LOCAL_DB_FILE = "local_sensor_data.csv"

# def initialize_firebase(cred_path="firebase_credentials.json", db_url="YOUR_FIREBASE_URL"):
#     """
#     Initializes the Firebase app. Uncomment and configure this when ready for real hardware.
#     """
#     if not firebase_admin._apps:
#         cred = credentials.Certificate(cred_path)
#         firebase_admin.initialize_app(cred, {
#             'databaseURL': db_url
#         })

# def get_latest_data_from_firebase():
#     """
#     Fetches the latest readings from real database.
#     """
#     ref = db.reference('sensor_data')
#     data = ref.get()
#     if data:
#         # Convert Firebase nested json to DataFrame
#         df = pd.DataFrame.from_dict(data, orient='index')
#         return df
#     return pd.DataFrame()

def get_data(source="local"):
    """
    Fetches data from the specified source (Firebase or local CSV).
    Defaults to local for development.
    """
    if source == "local":
        if os.path.exists(LOCAL_DB_FILE):
            df = pd.read_csv(LOCAL_DB_FILE)
            # Ensure timestamp is datetime type
            if 'timestamp' in df.columns:
                 df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        else:
            return pd.DataFrame()
    elif source == "firebase":
        # return get_latest_data_from_firebase()
        print("Firebase integration not fully configured. Using local instead.")
        return get_data(source="local")
    else:
         raise ValueError(f"Unknown data source: {source}")

if __name__ == "__main__":
    # Test reading
    df = get_data("local")
    print(f"Loaded {len(df)} records from database.")
    if not df.empty:
        print(df.tail(5))
