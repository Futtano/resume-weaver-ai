import asyncio
from dataclasses import dataclass
import logfire
import pymupdf4llm
from pydantic_ai import UsageLimits
from pydantic_graph import GraphBuilder, StepContext, reduce_list_append, reduce_list_extend
from project_parser import agent as project_parser_agent
from resume_parser import agent as resume_parser_agent
from job_parser import agent as job_parsing_agent
from models import Project, Resume, JobPost

logfire.configure()
logfire.instrument_pydantic_ai()

@dataclass
class Context:
    resume_path: str
    job_urls: list[str]
    repo_names: list[str]

async def main():
    g = GraphBuilder(state_type=Context, output_type=list[Project])

    @g.step
    async def extract_resume(ctx: StepContext[Context, None, None]) -> str:
        return pymupdf4llm.to_text(ctx.state.resume_path)

    @g.step
    async def parse_resume(ctx: StepContext[None, None, list[str]]) -> Resume:
        result = await resume_parser_agent.run(
            "Parse the resume into the structured format",
            deps=ctx.inputs,
            usage_limits=UsageLimits(request_limit=5),
        )
        return [result.output]


    @g.step
    async def generate_repo_names(ctx: StepContext[Context, None, None]) -> list[str]:
        return ctx.state.repo_names

    @g.step
    async def parse_project(ctx: StepContext[Context, None, str]) -> Project:
        result = await project_parser_agent.run(
            f"Use the get_packed_codebase tool to fetch the {ctx.inputs} repository, "
            "then describe the project in the structured format.",
            usage_limits=UsageLimits(request_limit=5),
        )
        return result.output

    @g.step
    async def generate_job_urls(ctx: StepContext[Context, None, None]) -> list[str]:
        return ctx.state.job_urls

    @g.step
    async def parse_job(ctx: StepContext[None, None, str]) -> JobPost:
        result = await job_parsing_agent.run(
            "Parse the information of the job postings into the provided structured format",
            deps=ctx.inputs,
            usage_limits=UsageLimits(request_limit=5),
        )
        return result.output

    collect_projects = g.join(reduce_list_append, initial_factory=list[Project])
    collect_job_posts = g.join(reduce_list_append, initial_factory=list[JobPost])
    collect_outputs = g.join(reduce_list_extend, initial_factory=list[Resume | JobPost | Project])

    g.add(
        g.edge_from(g.start_node).to(extract_resume),
        g.edge_from(extract_resume).to(parse_resume),
        g.edge_from(parse_resume).to(collect_outputs),
        g.edge_from(g.start_node).to(generate_repo_names),
        g.edge_from(generate_repo_names).map().to(parse_project),
        g.edge_from(parse_project).to(collect_projects),
        g.edge_from(collect_projects).to(collect_outputs),
        g.edge_from(g.start_node).to(generate_job_urls),
        g.edge_from(generate_job_urls).map().to(parse_job),
        g.edge_from(parse_job).to(collect_job_posts),
        g.edge_from(collect_job_posts).to(collect_outputs),
        g.edge_from(collect_outputs).to(g.end_node),
    )

    graph = g.build()
    state = Context(
        resume_path="resume_NiCE_AI_Engineer.pdf",
        job_urls=['https://almaviva.intervieweb.it/annunci.php?l=ai-engineer-133435&lang=it&d=linkedinJW'],
        repo_names=['Futtano/my-micrograd', 'Futtano/ai-resume-builder'],
    )
    result = await graph.run(state=state)
    print(result)
    # Generate a Mermaid diagram
    # mermaid_diagram = graph.render(title='My Graph', direction='LR')
    # print(mermaid_diagram)

if __name__ == '__main__':
    asyncio.run(main())
