import joblib
import pandas as pd
import warnings


class EATSystemPipeline:
    def __init__(self):
        # Load Model 1 (Live Heater & Fan PWM Controller)
        self.m1_ctrl = joblib.load("model1_controller.joblib")

        # Load Model 2 (Batch Dynamics Estimator)
        self.m2_prep = joblib.load("model2_preprocessor.joblib")
        self.m2_reg = joblib.load("model2_regressor.joblib")
        self.m2_cls = joblib.load("model2_classifier.joblib")

        # Load Model 3 (Contextual Agriculture Engine)
        self.m3_prep = joblib.load("model3_preprocessor.joblib")
        self.m3_ag = joblib.load("model3_ag_engine.joblib")

    def predict_actuators(self, temp_c: float, moisture_pct: float, load_a: float) -> tuple[int, int]:
        """Run Model 1 on live ESP32 sensor telemetry and return clamped (heater_pwm, fan_pwm)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = self.m1_ctrl.predict([[temp_c, moisture_pct, load_a]])
            raw_h = preds[0][0] if preds.ndim == 2 else preds[0]
            raw_f = preds[0][1] if preds.ndim == 2 else preds[1]

        heater_pwm = max(0, min(100, int(round(float(raw_h)))))
        fan_pwm = max(0, min(100, int(round(float(raw_f)))))
        return heater_pwm, fan_pwm

    def process_new_batch(
        self,
        feedstock_type: str,
        initial_mass_kg: float,
        initial_moisture_pct: float,
        initial_load_a: float,
        target_crop: str,
        soil_type: str,
    ) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # 1. Model 2: Batch Dynamics Estimator
            df_m2 = pd.DataFrame([{
                "Feedstock_Type": feedstock_type,
                "Initial_Mass_kg": initial_mass_kg,
                "Initial_Moisture_Pct": initial_moisture_pct,
                "Initial_Motor_Load_A": initial_load_a,
            }])

            m2_features = self.m2_prep.transform(df_m2)
            m2_reg_output = self.m2_reg.predict(m2_features)[0]

            est_time_min = round(float(m2_reg_output[0]), 1)
            est_mass_kg = round(float(m2_reg_output[1]), 2)
            npk_profile = str(self.m2_cls.predict(m2_features)[0])

            # 2. Model 3: Contextual Agriculture Engine
            df_m3 = pd.DataFrame([{
                "Target_Crop": target_crop,
                "Soil_Type": soil_type,
                "Batch_NPK_Profile": npk_profile,
            }])

            m3_features = self.m3_prep.transform(df_m3)
            m3_output = self.m3_ag.predict(m3_features)[0]

            rec_dose_g = round(float(m3_output[0]), 1)
            apply_freq_days = int(round(float(m3_output[1])))
            compat_score = round(float(m3_output[2]), 1)

        return {
            "Est_Batch_Time_Min": est_time_min,
            "Est_Final_Mass_kg": est_mass_kg,
            "NPK_Profile": npk_profile,
            "Rec_Dose_g": rec_dose_g,
            "Apply_Freq_Days": apply_freq_days,
            "Compatibility_Score": compat_score,
        }
