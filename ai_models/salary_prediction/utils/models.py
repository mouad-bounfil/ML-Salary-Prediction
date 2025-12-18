import pickle
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVICES_DIR = os.path.join(os.path.dirname(BASE_DIR), "services")
MAPPING_DICT_PATH = os.path.join(SERVICES_DIR, "mapping_dict.pkl")
LASSO_MODEL_PATH = os.path.join(SERVICES_DIR, "lasso_model.pkl")


def predict_salary(data_dict):
    with open(
        MAPPING_DICT_PATH,
        "rb",
    ) as f:
        mapping_dict = pickle.load(f)

    with open(
        LASSO_MODEL_PATH,
        "rb",
    ) as f:
        lasso_model = pickle.load(f)

    data = pd.DataFrame(data_dict, index=[0])

    nominal_cols = mapping_dict["nominal_cols"]
    data["level"] = data["level"].map(mapping_dict["level_mapping"])
    data["degree"] = data["degree"].map(mapping_dict["degree_mapping"])
    data["company_size"] = data["company_size"].map(
        mapping_dict["company_size_mapping"]
    )

    # Fill NaN values that might result from mapping operations
    data = data.fillna(0)

    columns_final_df = mapping_dict["columns_final_df"]

    dummies_data = pd.get_dummies(
        data, columns=[c for c in nominal_cols if c in data.columns]
    )

    df_app_final = dummies_data.reindex(columns=columns_final_df, fill_value=0)
    df_app_final.drop(["salary_mad"], axis=1, inplace=True, errors="ignore")

    # Ensure no NaN values before prediction
    df_app_final = df_app_final.fillna(0)

    # Verify no NaN values remain
    if df_app_final.isna().any().any():
        raise ValueError("DataFrame contains NaN values that could not be filled")

    prediction = lasso_model.predict(df_app_final)
    return prediction[0]
