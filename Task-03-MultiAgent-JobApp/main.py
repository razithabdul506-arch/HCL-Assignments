import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

# Gemini API configuration
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# Extract text from resume
def extract_resume():
    reader = PdfReader("resume.pdf")
    resume_text = ""

    for page in reader.pages:
        resume_text += page.extract_text() or ""

    return resume_text


# Resume Analyzer Agent
def resume_analyzer(resume_text):
    prompt = f"""
    Analyze the following resume and extract:

    1. Candidate Name
    2. Educational Qualifications
    3. Technical Skills
    4. Work Experience
    5. Projects
    6. Certifications

    Resume:
    {resume_text}

    Present the results clearly using headings.
    Do not assume or invent missing information.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

def job_matcher(resume_text, job_description):

    prompt = f"""
    Compare the candidate's resume with the following job description.

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Identify:
    1. Matching technical skills
    2. Missing technical skills
    3. Relevant experience
    4. Areas requiring improvement
    5. Overall suitability for the role

    Do not invent qualifications or experience.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

def application_writer(resume_text, job_description):

    prompt = f"""
    You are a professional job application assistant.

    Based on the candidate's resume and the job description,
    generate:

    1. A personalized cover letter.
    2. A professional job application email.
    3. A suitable email subject.

    Candidate Resume:
    {resume_text}

    Job Description:
    {job_description}

    Instructions:
    - Highlight relevant skills and projects.
    - Connect the candidate's experience with job requirements.
    - Maintain a professional tone.
    - Do not invent qualifications or experience.
    - Keep the cover letter concise.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

# Main execution
def run_job_application():

    resume_text = extract_resume()

    print("\n========== RESUME ANALYSIS ==========\n")
    print(resume_analyzer(resume_text))

    job_description = input("\nPaste Job Description: ")

    print("\n========== JOB MATCH ANALYSIS ==========\n")
    print(job_matcher(resume_text, job_description))

    print("\n========== APPLICATION DRAFT ==========\n")
    print(application_writer(resume_text, job_description))


run_job_application()