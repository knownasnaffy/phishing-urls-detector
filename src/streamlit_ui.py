import streamlit as st

from predict import predict

from urllib.parse import urlparse

def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.netloc)
            and "." in parsed.netloc
        )
    except Exception:
        return False


st.title("Phishing URL Detector")

with st.form("url_form"):
    url = st.text_input("Enter a URL").strip()
    submitted = st.form_submit_button("Check")

if submitted:
    if not url:
        st.warning("Please enter a URL.")
    else:
        if "://" not in url:
            url = "https://" + url

        if not is_valid_url(url):
            st.error("Please enter a valid URL.")
        else:
            result = predict(url)

            is_phishing = result["label"] == "Phishing"
            color = "red" if is_phishing else "green"
            icon = "🚨" if is_phishing else "✅"

            st.markdown(
                f"<div style='padding:1rem;border-radius:8px;background:{color}22;border:2px solid {color}'>"
                f"<h2 style='color:{color};margin:0'>{icon} {result['label']}</h2>"
                f"<p style='margin:0.25rem 0 0'>Confidence: <strong>{result['confidence']:.1%}</strong></p>"
                f"</div>"
                f"<div style='margin-top:1rem'></div>",
                unsafe_allow_html=True,
            )

            with st.expander("Feature breakdown"):
                st.dataframe(
                    {
                        "Feature": list(result["features"].keys()),
                        "Value": list(result["features"].values()),
                    },
                    width="stretch",
                )
