import asyncio
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import pymupdf4llm
import logfire
from models import JobPost, TailoringContext, Resume, Project
from resume_parser import agent as resume_parser_agent
from job_parser import agent as job_parser_agent
from project_parser import agent as project_parser_agent
from config import settings

logfire.configure()
logfire.instrument_pydantic_ai()

@dataclass
class UserInput:
    resume_path: str
    job_post_urls: list[str]
    project_repos: list[str]

model = OpenAIChatModel(
    'lightning-ai/deepseek-v4-pro',
    provider=OpenAIProvider(
        base_url=str(settings.base_url), api_key=settings.api_key
    ),
)

agent = Agent(model, output_type=TailoringContext)

@agent.tool
async def get_resume(ctx: RunContext, resume_path: str) -> Resume | str:
    """Get the structured representation of the candidate's resume"""
    try:
        resume_text = pymupdf4llm.to_text(resume_path)
        resume_model = await resume_parser_agent.run(deps=resume_text)
        return resume_model
    except Exception as e:
        return f"Error while getting the resume: {str(e)}"

@agent.tool
async def get_job_posts(ctx: RunContext, job_post_urls: list[str]) -> JobPost | str:
    """Get the structured representation of a job postings"""
    try:
        job_post_models = []
        for url in job_post_urls:
            model = await job_parser_agent.run(deps=url)
            job_post_models.append(model)
        return job_post_models
    except Exception as e:
        return f"Error while getting the job post: {str(e)}"

@agent.tool
async def get_projects(ctx: RunContext, repo_names: list[str]) -> Project | str:
    """Get the structured representation of a projects"""
    try:
        project_models = []
        for repo in repo_names:
            model = await project_parser_agent.run(deps=repo)
            project_models.append(model)
        return project_models
    except Exception as e:
        return f"Error while getting the project: {str(e)}"

@agent.instructions
def add_context(ctx: RunContext[UserInput]) -> str:
    return f"""
    You are an helpful assistant and your task is to provide a structured representation for the
    information asked by the user. Use the several tools available to obtain structured representation
    of the candidate's resume, projects and job postings for which they are trying to apply.
    Once you gather all the necessary information, merge all the elements into the provided model for the
    output
    
    The user is asking for these things:
    - Resume: {ctx.deps.resume_path}
    - Jobs: {ctx.deps.job_post_urls}
    - Projects {ctx.deps.project_repos}
    """

async def main():
    deps = UserInput(
    resume_path="resume_NiCE_AI_Engineer.pdf",
    job_post_urls=['https://almaviva.intervieweb.it/annunci.php?l=ai-engineer-133435&lang=it&d=linkedinJW'],
    project_repos=['Futtano/my-micrograd', 'Futtano/ames-mlproject']
    )

    output = await agent.run(deps=deps)
    print(output)

if __name__ == '__main__':
    asyncio.run(main())