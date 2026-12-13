"""AI4I load profile: validated prediction calls with realistic pacing."""

from locust import HttpUser, between, task

from scripts.assignment3_sample import SAMPLE



class InferenceUser(HttpUser):
    wait_time = between(0.05, 0.15)

    @task
    def predict(self):
        with self.client.post("/predict", json=SAMPLE, timeout=10, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            else:
                result = response.json()
                if result.get("model_alias") != "champion":
                    response.failure("The baseline load test expected the champion.")
