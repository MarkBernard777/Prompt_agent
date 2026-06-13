# Prompt Architect Agent

A command-line AI agent that creates master-level prompts, reviews them with a QA agent, and saves final prompts, drafts, and QA reports.

## Current Version

Version 4 - Menu Mode

## Features

- Create new master-level prompts
- Run QA review on generated prompts
- Save final prompts
- Save architect drafts
- Save QA reports
- Review existing saved prompts
- Maintain prompt history

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install openai-agents python-dotenv