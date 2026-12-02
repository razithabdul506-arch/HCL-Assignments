# Job Application Multi-Agent System

A simple LLM-powered multi-agent system that automates resume analysis, job matching, and job application content generation using Google's Gemini API.

## Overview

The system uses three specialized AI agents coordinated through a sequential workflow to assist candidates in applying for jobs.

## Agents

**1. Resume Analyzer Agent**
- Extracts text from PDF resumes.
- Identifies candidate details, education, skills, experience, projects, and certifications.

**2. Job Matcher Agent**
- Compares resume details with the job description.
- Identifies matching and missing skills.
- Evaluates relevant experience.
- Suggests areas for improvement.

**3. Application Writer Agent**
- Generates personalized cover letters.
- Creates professional job application emails.
- Suggests suitable email subjects.

## Workflow

```text
       Resume PDF
           |
           v
    Resume Analyzer
           |
           v
      Job Matcher
           |
           v
   Application Writer
           |
           v
      Final Output
   ------------------
   Resume Analysis
   Job Match Analysis
   Cover Letter
   Application Email
```

## Technologies Used

- Python
- Google Gemini API
- PyPDF
- python-dotenv

## Project Structure

```text
Job_Application_Agent/
│
├── main.py
├── .env
├── requirements.txt
└── resume.pdf
```

## Key Concepts

- Large Language Models (LLMs)
- LLM-powered agents
- Prompt Engineering
- Task Specialization
- Sequential Multi-Agent Coordination
- Generative AI Applications

## Limitations

- Requires an active internet connection and Gemini API access.
- Supports PDF resume input.
- Job matching and generated content require human review.
- Uses predefined sequential agent coordination.