import time
import json
import random
import datetime
import pandas as pd
import os

# File-based fallback for local testing
LOCAL_DB_FILE = "local_sensor_data.csv"

class VehicleSimulator:
    def __init__(self):
        # Base normal values
        self.base_temp = 90.0
        self.base_vib = 20.0
        self.base_volt = 14.0
        
        # State
        self.is_degrading = False
        self.degradation_type = ""
        self.degradation_step = 0
        
    def trigger_micro_failure(self):
        self.is_degrading = True
        self.degradation_type = random.choice(['temp_rise', 'vib_increase', 'volt_drop'])
        self.degradation_step = 0
        print(f"\n🔄 [MICRO-FAILURE INITIATED] Type: {self.degradation_type}")

    def generate_reading(self):
        # Add normal operational noise (fluctuation)
        temp = self.base_temp + random.uniform(-5.0, 5.0)
        vib = self.base_vib + random.uniform(-5.0, 5.0)
        volt = self.base_volt + random.uniform(-0.2, 0.2)
        
        status = "✅ NORMAL"

        if self.is_degrading:
            self.degradation_step += 1
            status = "⚠️ DEGRADING (Micro-Failure)"
            
            # Progressive degradation math
            if self.degradation_type == 'temp_rise':
                # Temp creeps up 0.5 degrees per tick
                temp += (self.degradation_step * 0.5) 
            elif self.degradation_type == 'vib_increase':
                # Vibration gets worse slowly
                vib += (self.degradation_step * 1.5)
            elif self.degradation_type == 'volt_drop':
                # Voltage slowly drops (alternator failing)
                volt -= (self.degradation_step * 0.05)
                
            # If it gets too bad, reset (like fixing the car)
            if self.degradation_step > 40:
                print("\n🔧 [MAINTENANCE PERFORMED] Car fixed. Back to normal.")
                self.is_degrading = False
                self.degradation_step = 0

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "temperature": round(temp, 2),
            "vibration": round(vib, 2),
            "voltage": round(volt, 2)
        }, status

def append_to_csv(data_row, filename=LOCAL_DB_FILE):
    df = pd.DataFrame([data_row])
    if not os.path.isfile(filename):
        df.to_csv(filename, index=False)
    else:
        df.to_csv(filename, mode='a', header=False, index=False)

def simulate_data_stream(duration_seconds=600):
    print(f"Starting PROGRESSIVE ESP32 simulation for {duration_seconds} seconds...")
    sim = VehicleSimulator()
    start_time = time.time()
    
    while time.time() - start_time < duration_seconds:
        # 2% chance per second to start a degradation cycle if healthy
        if not sim.is_degrading and random.random() < 0.02:
            sim.trigger_micro_failure()
            
        data, status = sim.generate_reading()
        
        print(f"[{status}] Temp: {data['temperature']}C | Vib: {data['vibration']}Hz | Volt: {data['voltage']}V")
        
        append_to_csv(data)
        time.sleep(1)

if __name__ == "__main__":
    if os.path.exists(LOCAL_DB_FILE):
        try:
            os.remove(LOCAL_DB_FILE)
        except PermissionError:
            # File is locked by another process (e.g. VS Code or Streamlit).
            # Truncate the file instead — safe to do even while open elsewhere.
            print(f"Note: {LOCAL_DB_FILE} is in use, clearing contents instead of deleting.")
            open(LOCAL_DB_FILE, 'w').close()
    # Run a long simulation to give the dashboard time to show the trend
    simulate_data_stream(duration_seconds=300)
    print(f"Simulation complete. Data saved to {LOCAL_DB_FILE}")

