import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn predictor")
bundle = joblib.load("model.joblib")
model, row = bundle["model"], dict(bundle["defaults"])

st.title("Will this customer leave?")
st.caption(f"Model: tuned {bundle['name']}")

with st.form("customer"):
    left, right = st.columns(2)
    for i, (name, value) in enumerate(row.items()):
        col = left if i % 2 == 0 else right
        if name in ("International plan", "Voice mail plan"):
            row[name] = col.selectbox(name, ["No", "Yes"])
        else:
            row[name] = col.number_input(name, min_value=0.0, value=float(value))
    go = st.form_submit_button("Predict churn")

if go:
    data = pd.DataFrame([row])
    score = model.predict_proba(data)[0, 1]
    if model.predict(data)[0]:
        st.error(f"Likely to leave (churn score {score:.0%})")
    else:
        st.success(f"Likely to stay (churn score {score:.0%})")
