import os
import pandas as pd
from typing import Dict, List

FEATURE_COLUMNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST",
                    "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
                    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
                    "Platelets", "Age", "Gender"]

CLINICAL_FEATURES = ["ShockIndex", "RespRatio", "Metabolic", "Perfusion", "OxygenRatio", "Lact/Creat"]

class PatientRecord:
    def __init__(self, patient_id:str, data:pd.DataFrame):
        self.patient_id = patient_id
        self.data = data

    def get_feature_data(self) -> pd.DataFrame:
        return self.data[FEATURE_COLUMNS]

    def get_label_data(self) -> pd.Series:
        return self.data["SepsisLabel"]    
    
    def has_sepsis(self) -> bool:
        return self.get_label_data().any()

class DataLoader:
    def __init__(self, dataset_file:str):
        self.dataset_file = dataset_file

    def load_all_patients(self) -> Dict[str, PatientRecord]:
        
        patients = {}

        df = pd.read_csv(self.dataset_file, dtype={"Patient_ID": str})
        df = df.drop(columns=["Unnamed: 0"], errors="ignore")

        for patient_id, patient_df in df.groupby("Patient_ID", sort=False):
            patients[str(patient_id)] = PatientRecord(str(patient_id), data = patient_df)
            
        return patients