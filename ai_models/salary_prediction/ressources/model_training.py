import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv(
    "/Users/newuser/Desktop/gen-ai/gen_ai_mohamadia/week_6/project/project_1/salary_data.csv"
)

df.head()

df.shape

df.isna().sum()
df.info()

df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]


cat_cols = ["role", "degree", "company_size", "location", "level"]
for c in cat_cols:
    if c in df.columns:
        df[c] = (
            df[c]
            .astype(str)
            .str.strip()
            .replace({"nan": np.nan, "none": np.nan, "null": np.nan})
        )
        df[c] = df[c].apply(lambda x: x.title() if isinstance(x, str) else x)

df.level.value_counts().index.tolist()

df.role.value_counts().index.tolist()


df.columns


num_cols = ["years_experience", "salary_mad"]


for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")


df = df.drop_duplicates(subset=["id"])

df.shape

df = df.dropna(subset=["salary_mad"]).copy()

df.shape

df.isna().sum()


df["years_experience"] = df["years_experience"].fillna(df["years_experience"].median())


for c in cat_cols:
    if c in df.columns:
        df[c] = df[c].fillna("Unknown")

df.isna().sum()


import seaborn as sns

sns.boxplot(df.salary_mad)

plt.figure(figsize=(10, 5))
df["role"].value_counts()
plt.bar(df["role"].value_counts().index, df["role"].value_counts().values)

plt.xlabel("Role")
plt.ylabel("Count")
plt.title("Role Distribution")
plt.xticks(rotation=90)
plt.show()


df.to_csv("data_cleaned.csv", index=False)


df = pd.read_csv(
    "/Users/newuser/Desktop/gen-ai/gen_ai_mohamadia/week_6/project/project_1/data_cleaned.csv"
)

nominal_cols = ["role", "location"]
ordinal_cols = ["level", "degree", "company_size"]

level_mapping = {
    "Intern": 0,
    "Junior": 1,
    "Mid": 2,
    "Senior": 3,
    "Lead": 4,
}


df.level = df.level.map(level_mapping)
df.head()


degree_mapping = {
    "No Degree": 0,
    "Bachelors": 1,
    "Masters": 2,
    "Phd": 3,
}

df.degree = df.degree.map(degree_mapping)
df.head()

company_size_mapping = {
    "Small": 0,
    "Mid": 1,
    "Large": 2,
    "Enterprise": 3,
}


df.company_size = df.company_size.map(company_size_mapping)
df.head()


dummy_df = pd.get_dummies(df[nominal_cols], drop_first=True)

len(df.role.value_counts().index.tolist())
len(df.location.value_counts().index.tolist())


df.drop(np.concatenate([nominal_cols, ["id"]]), axis=1, inplace=True)


final_df = pd.concat([df, dummy_df], axis=1)

final_df.to_csv("final_df.csv", index=False)


columns_final_df = final_df.columns

import pickle

with open("columns_final_df.pkl", "wb") as f:
    pickle.dump(columns_final_df, f)


with open("columns_final_df.pkl", "rb") as f:
    columns_final_df = pickle.load(f)

columns_final_df


mapping_dict = {
    "nominal_cols": ["role", "location"],
    "ordinal_cols": ["level", "degree", "company_size"],
    "level_mapping": {
        "Intern": 0,
        "Junior": 1,
        "Mid": 2,
        "Senior": 3,
        "Lead": 4,
    },
    "degree_mapping": {
        "No Degree": 0,
        "Bachelors": 1,
        "Masters": 2,
        "Phd": 3,
    },
    "company_size_mapping": {
        "Small": 0,
        "Mid": 1,
        "Large": 2,
        "Enterprise": 3,
    },
    "columns_final_df": columns_final_df,
}


import pickle

with open("mapping_dict.pkl", "wb") as f:
    pickle.dump(mapping_dict, f)


with open("mapping_dict.pkl", "rb") as f:
    mapping_dict = pickle.load(f)

mapping_dict


from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, Lasso

lasso_model = Lasso(alpha=0.01, max_iter=100000, tol=0.1)
lasso_scores = cross_val_score(
    lasso_model, final_df.drop("salary_mad", axis=1), final_df.salary_mad, cv=5
)
lasso_scores.mean()

model = LinearRegression()
linear_scores = cross_val_score(
    model, final_df.drop("salary_mad", axis=1), final_df.salary_mad, cv=5
)
linear_scores.mean()


lasso_model = Lasso(alpha=0.01, max_iter=100000, tol=0.1)
lasso_model.fit(final_df.drop("salary_mad", axis=1), final_df.salary_mad)
lasso_model.coef_
lasso_model.intercept_


with open("lasso_model.pkl", "wb") as f:
    pickle.dump(lasso_model, f)

with open("lasso_model.pkl", "rb") as f:
    lasso_model = pickle.load(f)


def predict_salary(data_dict):
    with open(
        "/Users/newuser/Desktop/gen-ai/gen_ai_mohamadia/week_6/project/project_1/mapping_dict.pkl",
        "rb",
    ) as f:
        mapping_dict = pickle.load(f)

    with open(
        "/Users/newuser/Desktop/gen-ai/gen_ai_mohamadia/week_6/project/project_1/lasso_model.pkl",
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

    dummies_data = pd.get_dummies(
        data, columns=[c for c in nominal_cols if c in data.columns]
    )

    df_app_final = dummies_data.reindex(columns=columns_final_df, fill_value=0)
    df_app_final.drop(["salary_mad"], axis=1, inplace=True)
    prediction = lasso_model.predict(df_app_final)
    return prediction[0]


data_dict = {
    "role": "Product Manager",
    "location": "Fes",
    "level": "Junior",
    "degree": "Bachelors",
    "company_size": "Mid",
    "years_experience": 4.6,
}

predict_salary(data_dict)
