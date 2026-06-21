import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer")

st.title("🚀 Sai Smaran AI Resume Analyzer")
st.markdown("### Developed by Adi Sai Smaran")
uploaded_file = st.file_uploader(
    "Upload Your Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description Here"
)

if uploaded_file is not None and job_description:

    pdf_reader = PdfReader(uploaded_file)

    resume_text = ""

    for page in pdf_reader.pages:
        text = page.extract_text()
        if text:
            resume_text += text

    documents = [resume_text, job_description]

    vectorizer = CountVectorizer()

    matrix = vectorizer.fit_transform(documents)

    similarity_score = cosine_similarity(matrix)[0][1]

    score = round(similarity_score * 100, 2)

    st.subheader("Resume Match Score")

    st.success(f"{score}%")

    resume_words = set(resume_text.lower().split())
    jd_words = set(job_description.lower().split())

    missing_keywords = list(jd_words - resume_words)

    st.subheader("Missing Keywords")

    if missing_keywords:
        st.write(missing_keywords[:20])
    else:
        st.write("No missing keywords found.")

    st.subheader("Suggestions")

    if score >= 80:
        st.success("Excellent match! Your resume aligns well with the job description.")
        st.balloons()

    elif score >= 60:
        st.info("Good match. Consider adding more keywords from the job description.")

    else:
        st.warning("Low match score. Add relevant skills, projects, and technologies mentioned in the job description.")