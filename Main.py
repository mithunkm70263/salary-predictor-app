import joblib
import numpy as np
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge,Lasso
import  joblib
import pandas as pd
import matplotlib.pyplot as plt
data_path = "/Users/mithunkm/Desktop/Sallary prediction project/survey_results_public.csv"
def load_csv(data):
    salary_data = pd.read_csv(data)
    return salary_data
salary_df = load_csv(data_path)

#clean data
columns_to_keep = ["EdLevel","YearsCodePro","DevType","OrgSize","Country",
                   "LanguageHaveWorkedWith","WebframeHaveWorkedWith","MiscTechHaveWorkedWith",
                   "ToolsTechHaveWorkedWith","ProfessionalTech","Industry","RemoteWork",
                   "Employment","ConvertedCompYearly"]
salary_df = salary_df[columns_to_keep]
salary_df = salary_df[salary_df["ConvertedCompYearly"].notna()]
salary_df = salary_df[salary_df["YearsCodePro"].notna()]
salary_df = salary_df[salary_df["DevType"].notna()]
fill_unknown = ["Industry", "OrgSize", "RemoteWork", "Employment"]
fill_none = ["MiscTechHaveWorkedWith", "ProfessionalTech", "WebframeHaveWorkedWith",
             "LanguageHaveWorkedWith","ToolsTechHaveWorkedWith"]
salary_df[fill_unknown] = salary_df[fill_unknown].fillna("unknown")
salary_df[fill_none] = salary_df[fill_none].fillna("none")

salary_df = salary_df[(salary_df["ConvertedCompYearly"]<600_000) & (salary_df["ConvertedCompYearly"]>5000)]

def clean_experience(x):
    if x == "Less than 1 year":
        return 0
    if x == "More than 50 years":
        return 50
    return float(x)

#log transfromation for the skewed data
salary_df["YearsCodePro"] = salary_df["YearsCodePro"].apply(clean_experience)
salary_df["ConvertedCompYearly"] = np.log1p(salary_df["ConvertedCompYearly"])

#handeling multiple categorial data in columns
language_counts = salary_df["LanguageHaveWorkedWith"].str.split(";").explode().value_counts()
top_languages = language_counts.head(10).index.tolist()
for language in top_languages:
    salary_df[f"has_{language}"] = salary_df["LanguageHaveWorkedWith"].str.contains(language,regex=False).astype(int)

language_counts1 = salary_df["WebframeHaveWorkedWith"].str.split(";").explode().value_counts()
top_languages1 = language_counts1.head(10).index.tolist()
for language in top_languages1:
    salary_df[f"has_{language}"] = salary_df["WebframeHaveWorkedWith"].str.contains(language,regex=False).astype(int)

language_counts2 = salary_df["MiscTechHaveWorkedWith"].str.split(";").explode().value_counts()
top_languages2= language_counts2.head(10).index.tolist()
for language in top_languages2:
    salary_df[f"has_{language}"] = salary_df["MiscTechHaveWorkedWith"].str.contains(language,regex=False).astype(int)

language_counts3 = salary_df["ToolsTechHaveWorkedWith"].str.split(";").explode().value_counts()
top_languages3 = language_counts3.head(10).index.tolist()
for language in top_languages3:
    salary_df[f"has_{language}"] = salary_df["ToolsTechHaveWorkedWith"].str.contains(language,regex=False).astype(int)

language_count4 = salary_df["ProfessionalTech"].str.split(";").explode().value_counts()
top_languages4 = language_count4.head(10).index.tolist()
for language in top_languages4:
    salary_df[f"has_{language}"] = salary_df["ProfessionalTech"].str.contains(language,regex=False).astype(int)

cols_to_drop =  [col for col in salary_df.columns if "none" in col.lower() or "None of these" in col]
salary_df = salary_df.drop(columns=cols_to_drop)

columns_to_drop = ["LanguageHaveWorkedWith","WebframeHaveWorkedWith","MiscTechHaveWorkedWith",
"ToolsTechHaveWorkedWith","ProfessionalTech"]
salary_df = salary_df.drop(columns=columns_to_drop)



#encoding categorial data
categorial_cols = ["EdLevel","DevType","OrgSize","Country","RemoteWork","Employment","Industry"]
cat_encoder = OneHotEncoder(sparse_output=False,handle_unknown="ignore")
one_hot_encode = cat_encoder.fit_transform(salary_df[categorial_cols])
encoded_df = pd.DataFrame(one_hot_encode,columns=cat_encoder.get_feature_names_out(categorial_cols),index=salary_df.index)
salary_df=pd.concat([salary_df,encoded_df],axis=1)
salary_df=salary_df.drop(columns=categorial_cols)

y = salary_df["ConvertedCompYearly"]
X = salary_df.drop(columns=["ConvertedCompYearly"])

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

rf_model = RandomForestRegressor(n_estimators=30, max_depth=10, random_state=42, n_jobs=-1)
scores = cross_val_score(rf_model,X_train,y_train,cv=5,scoring="r2")

rf_model.fit(X_train,y_train)
y_pred_rf = rf_model.predict(X_test)

y_test_actual= np.expm1(y_test)
y_pred_rf_actual = np.expm1(y_pred_rf)

print(f"random forest cv r2 score: {round(scores.mean(),4)} ")
mae = mean_absolute_error(y_test_actual, y_pred_rf_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_rf_actual))
r2 = r2_score(y_test_actual, y_pred_rf_actual)

print(f"Random Forest Test R² Score: {round(r2,4)}")
print(f"Random Forest MAE: ${round(mae,4)}")
print(f"Random Forest RMSE: ${round(rmse,4)}")

joblib.dump(rf_model,"saved_models/random_forest_model.pkl")
joblib.dump(cat_encoder,"saved_models/encoder.pkl")
joblib.dump(X.columns.to_list(),"saved_models/model_columns.pkl")
joblib.dump(top_languages,"saved_models/top_languages.pkl")
joblib.dump(top_languages1,"saved_models/top_languages1.pkl")
joblib.dump(top_languages2,"saved_models/top_languages2.pkl")
joblib.dump(top_languages3,"saved_models/top_languages3.pkl")
joblib.dump(top_languages4,"saved_models/top_languages4.pkl")


