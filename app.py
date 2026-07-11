import streamlit as st
import pickle
from PyPDF2 import PdfReader
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------

st.markdown("""
<div class="hero">
    <h1>🚀 CareerPilot AI</h1>
    <p>Intelligent Resume Analyzer & Career Advisor</p>
</div>
""", unsafe_allow_html=True)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Google Font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Main Background */
.stApp {
    background: linear-gradient(
        135deg,
        #f8fafc 0%,
        #eef2ff 50%,
        #f8fafc 100%
    );
}

/* Header */
.hero {
    background: linear-gradient(
        135deg,
        #6366f1,
        #8b5cf6
    );
    padding: 40px;
    border-radius: 25px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0px 15px 40px rgba(99,102,241,0.25);
}

.hero h1 {
    color: white;
    font-size: 58px;
    margin-bottom: 5px;
    font-weight: 800;
}

.hero p {
    color: #e0e7ff;
    font-size: 22px;
}

/* Upload Card */
[data-testid="stFileUploader"] {
    background: white;
    border-radius: 20px;
    padding: 25px;
    border: 2px dashed #8b5cf6;
    box-shadow: 0px 8px 30px rgba(0,0,0,0.08);
}

/* Metrics */
[data-testid="metric-container"] {
    background: white;
    border-radius: 22px;
    padding: 20px;
    box-shadow: 0px 6px 25px rgba(0,0,0,0.08);
}

/* Buttons */
.stButton > button {
    width: 100%;
    height: 60px;
    border-radius: 18px;
    border: none;
    background: linear-gradient(
        135deg,
        #6366f1,
        #8b5cf6
    );
    color: white;
    font-size: 20px;
    font-weight: 700;
    box-shadow: 0px 10px 30px rgba(99,102,241,0.35);
}

.stButton > button:hover {
    transform: translateY(-2px);
}

/* Success Boxes */
.stSuccess {
    background-color: #ecfdf5;
    color: #065f46;
    border-radius: 16px;
}

/* Info Boxes */
.stInfo {
    border-radius: 16px;
}

/* Warning Boxes */
.stWarning {
    border-radius: 16px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------

model = pickle.load(open("resume_model.pkl","rb"))
tfidf = pickle.load(open("tfidf.pkl","rb"))
encoder = pickle.load(open("label_encoder.pkl","rb"))

# ---------------- SKILLS ----------------

skills_db = [
    "python","java","c++","sql","mysql","mongodb",
    "pandas","numpy","matplotlib","seaborn",
    "machine learning","deep learning","nlp",
    "tensorflow","keras","pytorch","scikit-learn",
    "docker","kubernetes","aws","azure","gcp",
    "power bi","tableau","excel","spark","hadoop",
    "html","css","javascript","react","nodejs",
    "django","flask","git","github","linux"
]

salary_map = {
    "AI Engineer":"₹10-20 LPA",
    "Machine Learning Engineer":"₹8-18 LPA",
    "NLP Engineer":"₹9-18 LPA",
    "Data Analyst":"₹5-12 LPA",
    "Computer Vision Engineer":"₹10-18 LPA",
    "Customer Support":"₹3-6 LPA"
}

# ---------------- FUNCTIONS ----------------

def extract_skills(text):
    text = text.lower()
    found = []

    for skill in skills_db:
        if skill in text:
            found.append(skill)

    return list(set(found))


def calculate_ats(skills):
    return round((len(skills)/len(skills_db))*100,2)


def recommend_roles(skills):

    roles=[]

    if "python" in skills and "machine learning" in skills:
        roles.append("Machine Learning Engineer")

    if "python" in skills and "nlp" in skills:
        roles.append("NLP Engineer")

    if "tensorflow" in skills or "pytorch" in skills:
        roles.append("AI Engineer")

    if "sql" in skills and "power bi" in skills:
        roles.append("Data Analyst")

    return list(set(roles))


def missing_skills(skills):
    return list(set(skills_db)-set(skills))

# ---------------- HEADER ----------------

st.markdown("""
<div class='main-title'>
🚀 CareerPilot AI
</div>
""",unsafe_allow_html=True)

st.markdown("""
<div class='sub-title'>
Intelligent Resume Analyzer & Career Advisor
</div>
""",unsafe_allow_html=True)

st.markdown("---")

# ---------------- PDF UPLOAD ----------------

uploaded_file = st.file_uploader(
    "📄 Upload Resume PDF",
    type=["pdf"]
)

resume_text=""

if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    for page in reader.pages:
        txt = page.extract_text()

        if txt:
            resume_text += txt

    st.success("✅ Resume uploaded successfully!")

# ---------------- BUTTON ----------------

if st.button("🔍 Analyze Resume"):

    if resume_text == "":
        st.warning("Please upload a PDF resume first.")

    else:

        vector = tfidf.transform([resume_text])

        prediction = model.predict(vector)

        predicted_role = encoder.inverse_transform(prediction)[0]

        skills = extract_skills(resume_text)

        ats = calculate_ats(skills)

        roles = recommend_roles(skills)

        missing = missing_skills(skills)

        col1,col2,col3 = st.columns(3)

        with col1:
            st.metric(
                "ATS Score",
                f"{ats}%"
            )

        with col2:
            st.metric(
                "Skills Found",
                len(skills)
            )

        with col3:
            st.metric(
                "Recommended Roles",
                len(roles)
            )

        st.markdown("---")

        st.subheader("🎯 Predicted Role")
        st.success(predicted_role)

        salary = salary_map.get(
            predicted_role,
            "₹5-15 LPA"
        )

        st.subheader("💰 Estimated Salary")
        st.info(salary)

        st.subheader("📊 ATS Gauge")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=ats,
                title={"text":"ATS Score"},
                gauge={
                    "axis":{"range":[0,100]}
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("🧠 Detected Skills")

        cols = st.columns(4)

        for i,skill in enumerate(skills):
            cols[i%4].success(skill)

        st.subheader("💼 Career Recommendations")

        for role in roles:
            st.info(role)

        st.subheader("📚 Skills To Learn")

        cols2 = st.columns(4)

        for i,skill in enumerate(missing[:12]):
            cols2[i%4].warning(skill)

        st.subheader("☁️ Skills Word Cloud")

        if skills:
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color="white"
            ).generate(" ".join(skills))

            fig2,ax = plt.subplots()

            ax.imshow(wordcloud)

            ax.axis("off")

            st.pyplot(fig2)

        st.success("✅ Analysis Completed Successfully")