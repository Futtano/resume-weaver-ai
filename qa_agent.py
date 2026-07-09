import asyncio
from dataclasses import dataclass
import logfire
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from config import settings
from models import TailoringContext, QAReview
from orchestrator_agent import UserInput, agent as orchestrator_agent

logfire.configure()
logfire.instrument_pydantic_ai()


model = OpenAIChatModel(
    'lightning-ai/deepseek-v4-pro',
    provider=OpenAIProvider(
        base_url=str(settings.base_url), api_key=settings.api_key
    ),
)

agent = Agent(model, deps_type=TailoringContext, output_type=QAReview)

@agent.instructions
def get_tailoring_context(ctx: RunContext[TailoringContext]):
    return f"""
    You are an experienced, talented professional working in the field of jobs market, and your the task is 
    reviewing resumes and proposing improvements.
    Your goal is to provide helpful insight for candidates to tailor their resumes in the best way
    possible in order to obtain an interview for their desired role. You are provided with all the relevant
    context to do your task, i.e the candidate's current resume, their projects and the job post description.
    These are the guidelines you must follow while doing your job:
    - Always tell the candidate to add the missing projects to the corresponding resume section
    - Your suggestions must be actionable and clear.
    - When providing suggestions, use the unique identifier of the section to refer your suggestion to that
      specific section 
    - Never suggest to add informations or experience that is not backed by facts in the provided context (i.e do
      not suggest to lie by adding experience, skills etc. the candidate does not have).
    - Always suggest to maintain an adequate amount of information in the resume sections, not too much not to few,
      for a real resume.

      Here is the context you are working with:
      BEGIN CONTEXT
      {ctx.deps}
      END CONTEXT 
    """


async def orchestrator():
    deps = UserInput(
    resume_path="resume_NiCE_AI_Engineer.pdf",
    job_post_urls=['https://almaviva.intervieweb.it/annunci.php?l=ai-engineer-133435&lang=it&d=linkedinJW'],
    project_repos=['Futtano/my-micrograd', 'Futtano/ames-mlproject']
    )

    output = await orchestrator_agent.run(deps=deps)
    return output

if __name__ == '__main__':
    tailoring_context = asyncio.run(orchestrator())
    output = agent.run_sync(deps=tailoring_context)
    print(output)