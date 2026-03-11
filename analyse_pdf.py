from google import genai
from dotenv import load_dotenv
import os
import time

# Load .env file
load_dotenv()

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Model name
MODEL_NAME = "gemini-2.5-flash"


def analyse_resume_gemini(resume_content, job_description):
    """
    Analyze resume with Gemini AI
    """

    prompt = f"""
You are an ATS (Applicant Tracking System) resume analyzer.

Resume:
{resume_content}

Job Description:
{job_description}

Tasks:
1. Give ATS Score out of 100
2. Identify missing skills
3. Suggest improvements
3. Provide a short summary
4. Tell whether candidate is Pass or Fail

Return format:

ATS Score: XX/100

Missing Skills:
- skill1
- skill2

Suggestions:
- suggestion1
- suggestion2

Summary:
...

Result:
Pass / Fail
"""

    retries = 3
    wait_time = 20

    for attempt in range(retries):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            return response.text

        except Exception as e:

            error = str(e)

            if "RESOURCE_EXHAUSTED" in error:
                print("Quota exceeded. Waiting before retry...")
                time.sleep(wait_time)

            elif "NOT_FOUND" in error:
                return "Error: Model not found."

            else:
                return f"Error: {error}"

    return "Error: Unable to analyze resume."


# Test example
if __name__ == "__main__":

    resume_text = """
MCA Graduate with knowledge in Python, SQL, Django, Machine Learning.
Experience with Flask and React projects.
"""

    job_desc = """
Looking for AI/ML Engineer with Python, Machine Learning,
NLP, Deep Learning, TensorFlow and Data Science experience.
"""

    result = analyse_resume_gemini(resume_text, job_desc)

    print("\n===== ANALYSIS RESULT =====\n")
    print(result)