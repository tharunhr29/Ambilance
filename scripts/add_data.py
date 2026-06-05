import pandas as pd
import random
import time

def generate_extra_data(samples=5000):

    import random, time, csv

    with open("traffic_data.csv", "a", newline="") as f:
        writer = csv.writer(f)

        for _ in range(samples):

            cars = random.randint(0, 20)
            bikes = random.randint(0, 10)
            buses = random.randint(0, 5)
            trucks = random.randint(0, 5)

            total = cars + bikes + buses + trucks

            # 🔥 controlled variation (NOT random garbage)
            if total <= 3:
                density = "LOW"

            elif total <= 9:
                density = random.choices(
                    ["LOW", "MEDIUM"],
                    weights=[0.95, 0.08]
                )[0]

            else:
                density = random.choices(
                    ["MEDIUM", "HIGH"],
                    weights=[0.08, 0.95]
                )[0]

            writer.writerow([
                time.time(),
                cars,
                bikes,
                buses,
                trucks,
                total,
                density,
                False
            ])

    print("✅ Extra dataset added")