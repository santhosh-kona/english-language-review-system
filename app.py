import streamlit as st
import pandas as pd
import language_tool_python
from faster_whisper import WhisperModel
import tempfile
import os

st.set_page_config(
    page_title="AI Language Reviewer",
    page_icon="📝",
    layout="wide"
)

st.title("AI English Language Review System")
st.caption("Transcription, linguistic analysis and quality assessment")

@st.cache_resource
def load_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

@st.cache_resource
def load_tool():
    return language_tool_python.LanguageTool("en-US")

mode = st.sidebar.radio(
    "Review Mode",
    ["Text Review", "Audio / Video Review"]
)

if "transcript" not in st.session_state:
    st.session_state.transcript = ""

if mode == "Audio / Video Review":
    uploaded = st.file_uploader(
        "Upload English audio or video",
        type=["mp3", "wav", "m4a", "mp4", "mov"]
    )

    if uploaded and st.button("Generate Transcript"):
        path = None
        try:
            with st.spinner("Transcribing media..."):
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=os.path.splitext(uploaded.name)[1]
                ) as temp:
                    temp.write(uploaded.getvalue())
                    path = temp.name

                model = load_model()
                segments, info = model.transcribe(
                    path, language="en"
                )
                st.session_state.transcript = " ".join(
                    segment.text.strip()
                    for segment in segments
                )
            st.success("Transcription completed.")
        except Exception as e:
            st.error(str(e))
        finally:
            if path and os.path.exists(path):
                os.remove(path)

text = st.text_area(
    "English text or transcript",
    value=st.session_state.transcript,
    height=220
)

if st.button("Analyze Language Quality", type="primary"):
    if not text.strip():
        st.warning("Please enter text or generate a transcript.")
    else:
        try:
            with st.spinner("Reviewing language..."):
                tool = load_tool()
                matches = tool.check(text)
                corrected = tool.correct(text)

                rows = []
                for match in matches:
                    category = str(match.category)
                    issue_type = str(match.rule_issue_type)

                    severity = (
                        "Major"
                        if issue_type == "grammar"
                        else "Minor"
                    )

                    rows.append({
                        "Category": category,
                        "Issue Type": issue_type,
                        "Severity": severity,
                        "Original": text[
                            match.offset:
                            match.offset + match.error_length
                        ],
                        "Explanation": match.message,
                        "Suggestions": ", ".join(
                            match.replacements[:5]
                        )
                    })

                columns = [
                    "Category", "Issue Type", "Severity",
                    "Original", "Explanation", "Suggestions"
                ]

                df = pd.DataFrame(rows, columns=columns)
                words = len(text.split())
                errors = len(matches)
                density = errors / max(words, 1) * 100

                st.subheader("Review Summary")
                a, b, c = st.columns(3)
                a.metric("Word Count", words)
                b.metric("Detected Issues", errors)
                c.metric("Issues per 100 Words", round(density, 2))

                st.subheader("Detailed Error Analysis")

                if df.empty:
                    st.success("No rule-based issues detected.")
                else:
                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    st.subheader("Error Distribution")
                    st.bar_chart(
                        df["Category"].value_counts()
                    )

                st.subheader("Suggested Corrected Text")
                st.write(corrected)

                st.download_button(
                    "Download Review Report",
                    df.to_csv(index=False),
                    "language_review_report.csv",
                    "text/csv"
                )

                st.download_button(
                    "Download Corrected Text",
                    corrected,
                    "corrected_text.txt"
                )

                st.info(
                    "Automated suggestions and severity labels "
                    "require human verification. This tool does "
                    "not independently verify factual accuracy "
                    "or contextual meaning."
                )

        except Exception as e:
            st.error(f"Review failed: {e}")
