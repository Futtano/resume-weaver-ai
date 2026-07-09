from typing import Literal
from pydantic import BaseModel, Field, EmailStr, HttpUrl, UUID1
from datetime import date
import uuid

def uuid1_str() -> str:
    return uuid.uuid1().hex

# ---------------------------------------- RESUME-RELATED DATA MODELS----------------------------------------------------
class AddressableSection(BaseModel):
    uuid: str = Field(default_factory=uuid1_str ,description="The unique identifier for the section")

class GenericSection(AddressableSection):
    title: str = Field(description="The title of the section", min_length=5)
    main_content: str | None = Field( description="The main content of the section")
    list_content: list[str] | None = Field( description="The bullet points content of the section")
    associative_content: dict[str, str] | None = Field( description="The associative content of the section")

class WorkExperience(AddressableSection):
    company_name: str = Field(description="The name of the company", min_length=5)
    role: str = Field(description="The role of the candidate in the company", min_length=5)
    start_date: date = Field(description="The start date of the candidate's work experience")
    end_date: date | None | Literal['present'] = Field( description="The end date of the candidate's work experience")
    description: str | None = Field( description="The description of the candidate's work experience")

class Education(AddressableSection):
    school_name: str = Field(description="The name of the school", min_length=5)
    degree: str = Field(description="The degree of the candidate", min_length=5)
    cum_laude: bool | None = Field( description="Whether the candidate graduated with cum laude")
    marks: float | None = Field( description="The marks of the candidate")
    start_date: date = Field(description="The start date of the candidate's education")
    end_date: date | None | Literal['present'] = Field( description="The end date of the candidate's education")
    description: str | None = Field( description="The description of the candidate's education")

class Certification(AddressableSection):
    name: str = Field(description="The name of the certification", min_length=5)
    organization: str | None = Field( description="The organization that issued the certification", min_length=5)
    issue_date: date = Field(description="The issue date of the certification")
    expiration_date: date | None = Field( description="The expiration date of the certification")
    description: str | None = Field( description="The description of the certification")

class Project(AddressableSection):
    name: str = Field(description="The name of the project", min_length=5)
    description: str | None = Field( description="The description of the project")
    url: str | None = Field( description="The URL of the project")
    technologies: list[str] | None = Field( description="The technologies used in the project")

class Publication(AddressableSection):
    title: str = Field(description="The title of the publication", min_length=5)
    authors: list[str] = Field(description="The authors of the publication")
    publication_date: date = Field(description="The publication date of the publication")
    url: HttpUrl | None = Field( description="The URL of the publication")
    description: str | None = Field( description="The description of the publication")

class Award(AddressableSection):
    name: str = Field(description="The name of the award", min_length=5)
    year: int | None = Field(description="The year of the award")
    description: str | None = Field(description="The description of the award")

class InternationalExperience(AddressableSection):
    place: str = Field(description='The place where the experience took place')
    year: int | None = Field(description='The year of the experience')
    description: str = Field(description='The description of the experience')

class ProfessionalSummary(AddressableSection):
    professional_summary: str = Field(description="The professional summary for the candidate")

Section = WorkExperience | Education | Certification | Project | Publication | Award | InternationalExperience | ProfessionalSummary

class Resume(BaseModel):
    name: str = Field(description="The name of the candidate", min_length=5)
    email: EmailStr | None = Field(description="The email of the candidate")
    phone: str | None = Field(description="The phone number of the candidate", pattern=r"^\+?[1-9]\d{1,14}$")
    urls: list[HttpUrl] | None = Field(description="URLs of candidate's GitHub, LinkedIn, etc.")
    sections: list[Section] = Field(description="The sections of the resume")

# ---------------------------------------- JOB-POSTING-RELATED DATA MODELS----------------------------------------------------

class JobPost(BaseModel):
    company: str = Field(description="The company that posted the job")
    company_description: str| None = Field(description="The description of the company")
    role: str = Field(description="The role title")
    role_description: str = Field(description="The description of the role")
    place: str = Field(description="The working place")
    responsibilities: list[str] = Field(description="The job responsibilities")
    requirements: list[str] = Field(description="The requirements for the job")
    skills: list[str] = Field(description="The skills relevant for the job")
    toolings: list[str] = Field(description="The toolings relevant for the job")
    nice_to_have: list[str] = Field(description="The skills, capabilities or other qualities that are considered a plus for the role")

# ---------------------------------------- OTHER DATA MODELS------------------------------------------------------------------

class TailoringContext(BaseModel):
    resume : Resume = Field(description="The structured representation of the candidate's resume")
    projects: list[Project] | None = Field(description="The candidate's projects")
    job_postings: list[JobPost] = Field(description="The list of job postings to tailor the resume for")

class QAReview(BaseModel):
    proposed_improvements: dict[uuid.UUID, str] = Field(description="The section-specific suggested improvements")