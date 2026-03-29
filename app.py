import joblib
import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.title("Dveloper Salary Predictor 💰")
st.write("Predict your salary based on your skills and experience")

rf_model = joblib.load("saved_models/random_forest_model.pkl")
cat_encoder = joblib.load("saved_models/encoder.pkl")
model_columns =joblib.load("saved_models/model_columns.pkl")
top_languages =joblib.load("saved_models/top_languages.pkl")
top_languages1 = joblib.load("saved_models/top_languages1.pkl")
top_languages2 =joblib.load("saved_models/top_languages2.pkl")
top_languages3 =joblib.load("saved_models/top_languages3.pkl")
top_languages4 =joblib.load("saved_models/top_languages4.pkl")

Edlevel = cat_encoder.categories_[0]
DevType = cat_encoder.categories_[1]
Orgsize = cat_encoder.categories_[2]
Country = cat_encoder.categories_[3]
RemoteWork = cat_encoder.categories_[4]
Employment = cat_encoder.categories_[5]
Industry = cat_encoder.categories_[6]

selected_country = st.selectbox("Country",Country)
selected_edlevel = st.selectbox("Education Level",Edlevel)
selected_devtype = st.selectbox("Developer Type",DevType)
selected_orgsize = st.selectbox("Working Organization size",Orgsize)
selected_remote = st.selectbox("Remote work",RemoteWork)
selected_employment = st.selectbox("Employment",Employment)
selected_industry = st.selectbox("Industry",Industry)

years_experience = st.slider("Years of Experience", 0, 50, 5)

st.subheader("Technologies")

with st.expander("Programming Languages"):
    selected_languages = {}
    for language in top_languages:
        selected_languages[language] = st.checkbox(language,key=f"lang_{language}")

with st.expander("Web Frameworks"):
    selected_webframeworks = {}
    for frameworks in top_languages1:
        selected_webframeworks[frameworks] = st.checkbox(frameworks,key=f"web_{frameworks}")

with st.expander("Data Science & ML Libraries"):
    selected_misctech = {}
    for misctech in top_languages2:
        selected_misctech[misctech] = st.checkbox(misctech, key=f"misc_{misctech}")

with st.expander("Tools"):
    selected_tools = {}
    for tools in top_languages3:
        selected_tools[tools] = st.checkbox(tools, key=f"tool_{tools}")

with st.expander("Professional Tech"):
    selected_tech = {}
    for tech in top_languages4:
        selected_tech[tech] = st.checkbox(tech,key=f"prof_{tech}")

input_dict = {
    "EdLevel": selected_edlevel,
    "DevType": selected_devtype,
    "OrgSize": selected_orgsize,
    "RemoteWork": selected_remote,
    "Employment": selected_employment,
    "Industry": selected_industry,
    "Country": selected_country,
    "YearsCodePro": years_experience
}

input_dict.update({f"has_{k}": int(v) for k,v in selected_languages.items()})
input_dict.update({f"has_{k}": int(v) for k,v in selected_webframeworks.items()})
input_dict.update({f"has_{k}": int(v) for k,v in selected_misctech.items()})
input_dict.update({f"has_{k}": int(v) for k,v in selected_tools.items()})
input_dict.update({f"has_{k}": int(v) for k,v in selected_tech.items()})

if st.button("Predict Salary 💰"):
    input_df = pd.DataFrame([input_dict])
    categorial_cols = ["EdLevel","DevType","OrgSize","Country","RemoteWork","Employment","Industry"]

    encoded = cat_encoder.transform(input_df[categorial_cols])
    encoded_df = pd.DataFrame(encoded,columns=cat_encoder.get_feature_names_out(categorial_cols))

    input_df = input_df.drop(columns=categorial_cols)
    input_df = pd.concat([input_df,encoded_df],axis=1)
    input_df = input_df.reindex(columns=model_columns,fill_value=0)
    prediction_log = rf_model.predict(input_df)[0]
    prediction = np.expm1(prediction_log)
    st.success(f"Estimated Sallery: ${prediction:,.0f} Per Year")
    st.caption("📌 Salary is estimated in USD (US Dollars).")
    st.info(
    "⚠️ This is only a model-based salary estimate and may not reflect your actual real-world salary. "
    "The prediction is based only on the skills, experience, and details you selected."
)