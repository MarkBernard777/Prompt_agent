from agents import Agent, Runner
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any
import json
import os
import re


# ------------------------------------------------------------
# BASIC SETUP
# ------------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).parent

AGENTS_DIR = BASE_DIR / "agents"
TEMPLATES_DIR = BASE_DIR / "templates"
OUTPUTS_DIR = BASE_DIR / "outputs"
FINAL_PROMPTS_DIR = OUTPUTS_DIR / "final_prompts"
QA_REPORTS_DIR = OUTPUTS_DIR / "qa_reports"
ARCHITECT_DRAFTS_DIR = OUTPUTS_DIR / "architect_drafts"
MEMORY_DIR = BASE_DIR / "memory"

ARCHITECT_INSTRUCTIONS_PATH = AGENTS_DIR / "prompt_architect_instructions.txt"
QA_INSTRUCTIONS_PATH = AGENTS_DIR / "prompt_qa_instructions.txt"
CLASSIFIER_INSTRUCTIONS_PATH = AGENTS_DIR / "prompt_classifier_instructions.txt"
HISTORY_PATH = MEMORY_DIR / "prompt_history.json"
SCORES_PATH = MEMORY_DIR / "prompt_scores.json"

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5.5")


# ------------------------------------------------------------
# TEMPLATE CONFIG
# ------------------------------------------------------------

PROMPT_TEMPLATE_FILES = {
    "1": ("General master prompt", "master_level_prompt_template.txt", "general"),
    "2": ("Learning prompt", "learning_prompt_template.txt", "learning"),
    "3": ("Coding prompt", "coding_prompt_template.txt", "coding"),
    "4": ("Planning prompt", "planning_prompt_template.txt", "planning"),
    "5": ("Agent-building prompt", "agent_prompt_template.txt", "agent"),
}

TEMPLATE_CATEGORY_TO_CHOICE = {
    "general": "1",
    "learning": "2",
    "coding": "3",
    "planning": "4",
    "agent": "5",
}


# ------------------------------------------------------------
# SETUP
# ------------------------------------------------------------

def setup_folders() -> None:
    FINAL_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    QA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARCHITECT_DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

    if not HISTORY_PATH.exists():
        HISTORY_PATH.write_text("[]", encoding="utf-8")
    
    if not SCORES_PATH.exists():
        SCORES_PATH.write_text("[]", encoding="utf-8")


def check_required_files() -> None:
    required_files = [
        ARCHITECT_INSTRUCTIONS_PATH,
        QA_INSTRUCTIONS_PATH,
        CLASSIFIER_INSTRUCTIONS_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Required file missing: {file_path}")

    for key, (template_name, filename, category) in PROMPT_TEMPLATE_FILES.items():
        template_path = TEMPLATES_DIR / filename

        if not template_path.exists():
            raise FileNotFoundError(
                f"Template file missing for '{template_name}': {template_path}"
            )


# ------------------------------------------------------------
# FILE HELPERS
# ------------------------------------------------------------

def read_text_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return path.read_text(encoding="utf-8")


def write_text_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def load_history() -> List[Dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []

    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_history(history: List[Dict[str, Any]]) -> None:
    HISTORY_PATH.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def add_history_record(
    original_request: str,
    final_prompt_path: Path,
    qa_report_path: Path,
    architect_draft_path: Path,
    template_name: str
) -> None:
    history = load_history()

    history.append({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "original_request": original_request,
        "template_name": template_name,
        "final_prompt_path": str(final_prompt_path),
        "qa_report_path": str(qa_report_path),
        "architect_draft_path": str(architect_draft_path),
    })

    save_history(history)

def load_scores() -> List[Dict[str, Any]]:
    if not SCORES_PATH.exists():
        return []

    try:
        return json.loads(SCORES_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_scores(scores: List[Dict[str, Any]]) -> None:
    SCORES_PATH.write_text(
        json.dumps(scores, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def extract_qa_score(qa_output: str) -> Optional[float]:
    """
    Extracts a QA score from text like:
    QA SCORE:
    9/10

    or:

    QA SCORE: 8.5/10
    """

    match = re.search(
        r"QA\s*SCORE\s*:?\s*\n?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/|out of)?\s*10?",
        qa_output,
        re.IGNORECASE
    )

    if not match:
        return None

    try:
        return float(match.group(1))
    except ValueError:
        return None


def extract_pass_fail(qa_output: str, qa_score: Optional[float]) -> str:
    """
    Extracts PASS / FAIL if the QA Agent provides it.
    If not found, estimates from score.
    """

    match = re.search(
        r"PASS\s*/\s*FAIL\s*:?\s*\n?\s*(PASS|FAIL)",
        qa_output,
        re.IGNORECASE
    )

    if match:
        return match.group(1).upper()

    if qa_score is None:
        return "UNKNOWN"

    if qa_score >= 8:
        return "PASS"

    return "REVIEW"


def add_score_record(
    original_request: str,
    template_name: str,
    qa_output: str,
    final_prompt_path: Path,
    qa_report_path: Path
) -> None:
    scores = load_scores()

    qa_score = extract_qa_score(qa_output)
    pass_fail = extract_pass_fail(qa_output, qa_score)

    scores.append({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "original_request": original_request,
        "template_name": template_name,
        "qa_score": qa_score,
        "pass_fail": pass_fail,
        "final_prompt_path": str(final_prompt_path),
        "qa_report_path": str(qa_report_path)
    })

    save_scores(scores)


def make_safe_filename(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")

    return text[:60] or "generated_prompt"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ------------------------------------------------------------
# AGENT SETUP
# ------------------------------------------------------------

def create_agents() -> Tuple[Agent, Agent, Agent]:
    architect_instructions = read_text_file(ARCHITECT_INSTRUCTIONS_PATH)
    qa_instructions = read_text_file(QA_INSTRUCTIONS_PATH)
    classifier_instructions = read_text_file(CLASSIFIER_INSTRUCTIONS_PATH)

    prompt_architect_agent = Agent(
        name="Prompt Architect Agent",
        instructions=architect_instructions,
        model=MODEL_NAME
    )

    prompt_qa_agent = Agent(
        name="Prompt QA Agent",
        instructions=qa_instructions,
        model=MODEL_NAME
    )

    prompt_classifier_agent = Agent(
        name="Prompt Classifier Agent",
        instructions=classifier_instructions,
        model=MODEL_NAME
    )

    return prompt_architect_agent, prompt_qa_agent, prompt_classifier_agent


# ------------------------------------------------------------
# TEMPLATE SELECTION
# ------------------------------------------------------------

def choose_prompt_template() -> Tuple[str, str]:
    """
    Allows the user to manually choose a prompt template.
    Returns template name and template content.
    """

    print()
    print("CHOOSE PROMPT TEMPLATE")
    print("----------------------")

    for key, (template_name, filename, category) in PROMPT_TEMPLATE_FILES.items():
        print(f"{key}. {template_name}")

    print()

    choice = input("Choose template number: ").strip()

    if choice not in PROMPT_TEMPLATE_FILES:
        print("Invalid choice. Using General master prompt.")
        choice = "1"

    template_name, filename, category = PROMPT_TEMPLATE_FILES[choice]
    template_path = TEMPLATES_DIR / filename

    template_content = read_text_file(template_path)

    return template_name, template_content


def auto_choose_prompt_template(
    prompt_classifier_agent: Agent,
    user_request: str
) -> Tuple[str, str]:
    """
    Uses the Prompt Classifier Agent to select the best template automatically.
    """

    classifier_result = Runner.run_sync(
        prompt_classifier_agent,
        user_request
    )

    category = classifier_result.final_output.strip().lower()

    if category not in TEMPLATE_CATEGORY_TO_CHOICE:
        category = "general"

    choice = TEMPLATE_CATEGORY_TO_CHOICE[category]

    template_name, filename, template_category = PROMPT_TEMPLATE_FILES[choice]
    template_path = TEMPLATES_DIR / filename

    template_content = read_text_file(template_path)

    return template_name, template_content


def load_template_by_name(template_name_to_find: str) -> Optional[Tuple[str, str]]:
    """
    Finds and loads a template by display name.
    Used when regenerating a prompt from history.
    """

    for key, (template_name, filename, category) in PROMPT_TEMPLATE_FILES.items():
        if template_name == template_name_to_find:
            template_path = TEMPLATES_DIR / filename
            template_content = read_text_file(template_path)

            return template_name, template_content

    return None


# ------------------------------------------------------------
# QA OUTPUT CLEANUP
# ------------------------------------------------------------

def remove_outer_code_fence(text: str) -> str:
    """
    Removes a full surrounding markdown code fence if the QA agent returns:
    ```text
    prompt content
    ```
    """

    cleaned = text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if len(lines) >= 2:
            lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            cleaned = "\n".join(lines).strip()

    return cleaned


def extract_final_prompt_from_qa(qa_output: str) -> str:
    """
    Attempts to extract the final revised prompt from QA output.
    If no marker is found, returns the full QA output.
    """

    markers = [
        "REVISED MASTER-LEVEL PROMPT:",
        "REVISED PROMPT:",
        "FINAL PROMPT:"
    ]

    upper_output = qa_output.upper()

    for marker in markers:
        marker_upper = marker.upper()

        if marker_upper in upper_output:
            start_index = upper_output.find(marker_upper)
            extracted = qa_output[start_index + len(marker):].strip()

            return remove_outer_code_fence(extracted)

    return qa_output.strip()


# ------------------------------------------------------------
# CORE GENERATION WORKFLOW
# ------------------------------------------------------------

def generate_and_save_prompt(
    user_request: str,
    template_name: str,
    template_content: str,
    prompt_architect_agent: Agent,
    prompt_qa_agent: Agent
) -> None:
    """
    Runs:
    1. Prompt Architect Agent
    2. Prompt QA Agent
    3. Saves architect draft, QA report, final prompt, and history record
    """

    architect_input = f"""
USER'S ROUGH PROMPT IDEA:
{user_request}

SELECTED PROMPT TEMPLATE:
{template_name}

TEMPLATE TO USE:
{template_content}

YOUR TASK:
Create a complete master-level prompt based on the user's rough idea.

Use the selected template as the structural guide.

Do not copy the template mechanically.
Adapt it intelligently to the user's actual use case.

Return a complete reusable prompt using the master-level standard.
"""

    print()
    print(f"Using template: {template_name}")
    print("Creating architect draft...")

    architect_result = Runner.run_sync(
        prompt_architect_agent,
        architect_input
    )

    architect_output = architect_result.final_output

    print("Running QA review...")

    qa_input = f"""
Review and improve the following prompt.

Original user request:
{user_request}

Selected template:
{template_name}

Prompt created by Prompt Architect Agent:
{architect_output}

Your task:
- Preserve the master-level structure.
- Improve the prompt without unnecessary bloat.
- Remove duplication where needed.
- Return a revised master-level prompt.
"""

    qa_result = Runner.run_sync(
        prompt_qa_agent,
        qa_input
    )

    qa_output = qa_result.final_output
    final_prompt = extract_final_prompt_from_qa(qa_output)

    file_stamp = timestamp()
    safe_name = make_safe_filename(user_request)

    architect_draft_path = (
        ARCHITECT_DRAFTS_DIR / f"{file_stamp}_{safe_name}_architect_draft.md"
    )

    qa_report_path = (
        QA_REPORTS_DIR / f"{file_stamp}_{safe_name}_qa_report.md"
    )

    final_prompt_path = (
        FINAL_PROMPTS_DIR / f"{file_stamp}_{safe_name}_final_prompt.md"
    )

    write_text_file(
        architect_draft_path,
        f"# Architect Draft\n\n"
        f"## Original Request\n\n{user_request}\n\n"
        f"## Selected Template\n\n{template_name}\n\n"
        f"---\n\n"
        f"{architect_output}"
    )

    write_text_file(
        qa_report_path,
        f"# QA Report\n\n"
        f"## Original Request\n\n{user_request}\n\n"
        f"## Selected Template\n\n{template_name}\n\n"
        f"---\n\n"
        f"{qa_output}"
    )

    write_text_file(
        final_prompt_path,
        f"# Final Master Prompt\n\n"
        f"## Original Request\n\n{user_request}\n\n"
        f"## Selected Template\n\n{template_name}\n\n"
        f"---\n\n"
        f"{final_prompt}"
    )

    add_score_record(
    original_request=user_request,
    template_name=template_name,
    qa_output=qa_output,
    final_prompt_path=final_prompt_path,
    qa_report_path=qa_report_path
)

    print()
    print("DONE")
    print("----")
    print(f"Final prompt saved to: {final_prompt_path}")
    print(f"QA report saved to: {qa_report_path}")
    print(f"Architect draft saved to: {architect_draft_path}")
    print()

    print("FINAL PROMPT PREVIEW")
    print("--------------------")
    print(final_prompt[:1500])

    if len(final_prompt) > 1500:
        print()
        print("[Preview cut short. Full prompt is saved in the file.]")


# ------------------------------------------------------------
# MENU WORKFLOWS
# ------------------------------------------------------------

def create_new_master_prompt(
    prompt_architect_agent: Agent,
    prompt_qa_agent: Agent,
    prompt_classifier_agent: Agent
) -> None:
    print()
    print("CREATE NEW MASTER PROMPT")
    print("------------------------")
    print("Type the rough prompt idea.")
    print("Example: Create a prompt to help me debug beginner C# code.")
    print()

    user_request = input("Prompt idea: ").strip()

    if not user_request:
        print("No prompt idea entered.")
        return

    print()
    auto_choice = input("Use automatic template selection? Y/N: ").strip().lower()

    if auto_choice == "y":
        print("Classifying prompt type...")
        template_name, template_content = auto_choose_prompt_template(
            prompt_classifier_agent,
            user_request
        )
    else:
        template_name, template_content = choose_prompt_template()

    generate_and_save_prompt(
        user_request=user_request,
        template_name=template_name,
        template_content=template_content,
        prompt_architect_agent=prompt_architect_agent,
        prompt_qa_agent=prompt_qa_agent
    )


def list_saved_prompts() -> List[Path]:
    prompts = sorted(FINAL_PROMPTS_DIR.glob("*.md"), reverse=True)
    return prompts


def show_saved_prompts() -> None:
    print()
    print("SAVED FINAL PROMPTS")
    print("-------------------")

    prompts = list_saved_prompts()

    if not prompts:
        print("No saved final prompts found.")
        return

    for index, prompt_path in enumerate(prompts, start=1):
        print(f"{index}. {prompt_path.name}")

    print()


def review_existing_prompt(prompt_qa_agent: Agent) -> None:
    print()
    print("REVIEW EXISTING SAVED PROMPT")
    print("----------------------------")

    prompts = list_saved_prompts()

    if not prompts:
        print("No saved final prompts found.")
        return

    for index, prompt_path in enumerate(prompts, start=1):
        print(f"{index}. {prompt_path.name}")

    print()
    choice = input("Choose a prompt number to review: ").strip()

    if not choice.isdigit():
        print("Invalid choice.")
        return

    selected_index = int(choice) - 1

    if selected_index < 0 or selected_index >= len(prompts):
        print("Choice out of range.")
        return

    selected_prompt_path = prompts[selected_index]
    prompt_content = read_text_file(selected_prompt_path)

    print()
    print(f"Reviewing: {selected_prompt_path.name}")
    print("Running QA Agent...")

    qa_input = f"""
Review this existing saved prompt.

Your task:
- Check whether it meets master-level prompt standards.
- Preserve the master-level structure.
- Improve weak sections.
- Remove duplication where needed.
- Avoid unnecessary bloat.
- Return a revised master-level prompt.

Prompt to review:
{prompt_content}
"""

    qa_result = Runner.run_sync(
        prompt_qa_agent,
        qa_input
    )

    qa_output = qa_result.final_output
    final_prompt = extract_final_prompt_from_qa(qa_output)

    file_stamp = timestamp()
    safe_name = make_safe_filename(selected_prompt_path.stem)

    qa_report_path = (
        QA_REPORTS_DIR / f"{file_stamp}_{safe_name}_review_report.md"
    )

    revised_prompt_path = (
        FINAL_PROMPTS_DIR / f"{file_stamp}_{safe_name}_revised_prompt.md"
    )

    write_text_file(
        qa_report_path,
        f"# QA Review of Existing Prompt\n\n"
        f"## Reviewed File\n\n{selected_prompt_path}\n\n"
        f"---\n\n"
        f"{qa_output}"
    )

    write_text_file(
        revised_prompt_path,
        f"# Revised Master Prompt\n\n"
        f"## Source File\n\n{selected_prompt_path}\n\n"
        f"---\n\n"
        f"{final_prompt}"
    )

    print()
    print("DONE")
    print("----")
    print(f"Revised prompt saved to: {revised_prompt_path}")
    print(f"QA review saved to: {qa_report_path}")


def show_prompt_history() -> None:
    print()
    print("PROMPT HISTORY")
    print("--------------")

    history = load_history()

    if not history:
        print("No prompt history found.")
        return

    records = list(reversed(history))

    for index, record in enumerate(records, start=1):
        created_at = record.get("created_at", "unknown date")
        original_request = record.get("original_request", "No request recorded")
        template_name = record.get("template_name", "Unknown template")

        short_request = original_request[:100]

        if len(original_request) > 100:
            short_request += "..."

        print(f"{index}. [{created_at}] {template_name}")
        print(f"   {short_request}")

    print()

def show_prompt_scores() -> None:
    print()
    print("PROMPT QUALITY SCORES")
    print("---------------------")

    scores = load_scores()

    if not scores:
        print("No prompt scores found.")
        return

    records = list(reversed(scores))

    for index, record in enumerate(records, start=1):
        created_at = record.get("created_at", "unknown date")
        template_name = record.get("template_name", "Unknown template")
        qa_score = record.get("qa_score", "N/A")
        pass_fail = record.get("pass_fail", "UNKNOWN")
        original_request = record.get("original_request", "No request recorded")

        short_request = original_request[:80]

        if len(original_request) > 80:
            short_request += "..."

        print(f"{index}. [{created_at}] {template_name}")
        print(f"   Score: {qa_score}/10 | Status: {pass_fail}")
        print(f"   {short_request}")

    print()

def show_score_summary() -> None:
    print()
    print("PROMPT SCORE SUMMARY")
    print("--------------------")

    scores = load_scores()

    if not scores:
        print("No prompt scores found.")
        return

    valid_scores = [
        record for record in scores
        if isinstance(record.get("qa_score"), (int, float))
    ]

    total_records = len(scores)
    total_valid_scores = len(valid_scores)

    print(f"Total score records: {total_records}")
    print(f"Records with numeric QA score: {total_valid_scores}")

    if not valid_scores:
        print("No numeric QA scores available yet.")
        return

    score_values = [record["qa_score"] for record in valid_scores]

    average_score = sum(score_values) / len(score_values)
    highest_score = max(score_values)
    lowest_score = min(score_values)

    print(f"Average QA score: {average_score:.2f}/10")
    print(f"Highest QA score: {highest_score}/10")
    print(f"Lowest QA score: {lowest_score}/10")

    print()
    print("STATUS COUNTS")
    print("-------------")

    status_counts = {}

    for record in scores:
        status = record.get("pass_fail", "UNKNOWN")
        status_counts[status] = status_counts.get(status, 0) + 1

    for status, count in status_counts.items():
        print(f"{status}: {count}")

    print()
    print("AVERAGE SCORE BY TEMPLATE")
    print("-------------------------")

    template_scores = {}

    for record in valid_scores:
        template_name = record.get("template_name", "Unknown template")
        qa_score = record.get("qa_score")

        if template_name not in template_scores:
            template_scores[template_name] = []

        template_scores[template_name].append(qa_score)

    for template_name, values in template_scores.items():
        template_average = sum(values) / len(values)
        print(f"{template_name}: {template_average:.2f}/10 from {len(values)} prompt(s)")

    print()
    print("BEST PROMPT")
    print("-----------")

    best_record = max(valid_scores, key=lambda record: record["qa_score"])
    print(f"Score: {best_record.get('qa_score')}/10")
    print(f"Template: {best_record.get('template_name', 'Unknown template')}")
    print(f"Request: {best_record.get('original_request', 'No request recorded')}")

    print()
    print("LOWEST SCORING PROMPT")
    print("---------------------")

    lowest_record = min(valid_scores, key=lambda record: record["qa_score"])
    print(f"Score: {lowest_record.get('qa_score')}/10")
    print(f"Template: {lowest_record.get('template_name', 'Unknown template')}")
    print(f"Request: {lowest_record.get('original_request', 'No request recorded')}")
    print()    

def regenerate_prompt_from_history(
    prompt_architect_agent: Agent,
    prompt_qa_agent: Agent,
    prompt_classifier_agent: Agent
) -> None:
    print()
    print("REGENERATE PROMPT FROM HISTORY")
    print("------------------------------")

    history = load_history()

    if not history:
        print("No prompt history found.")
        return

    records = list(reversed(history))

    for index, record in enumerate(records, start=1):
        created_at = record.get("created_at", "unknown date")
        original_request = record.get("original_request", "No request recorded")
        template_name = record.get("template_name", "Unknown template")

        short_request = original_request[:100]

        if len(original_request) > 100:
            short_request += "..."

        print(f"{index}. [{created_at}] {template_name}")
        print(f"   {short_request}")

    print()
    choice = input("Choose a history record number to regenerate: ").strip()

    if not choice.isdigit():
        print("Invalid choice.")
        return

    selected_index = int(choice) - 1

    if selected_index < 0 or selected_index >= len(records):
        print("Choice out of range.")
        return

    selected_record = records[selected_index]
    user_request = selected_record.get("original_request", "").strip()
    previous_template_name = selected_record.get("template_name", "")

    if not user_request:
        print("Selected history record has no original request.")
        return

    print()
    print("Selected request:")
    print(user_request)
    print()
    print(f"Previous template: {previous_template_name or 'Unknown'}")
    print()

    print("Template choice:")
    print("1. Use previous template if available")
    print("2. Auto-select template again")
    print("3. Choose template manually")
    print()

    mode = input("Choose option 1, 2, or 3: ").strip()

    if mode == "1":
        loaded_template = load_template_by_name(previous_template_name)

        if loaded_template is None:
            print("Previous template not found. Auto-selecting template instead.")
            template_name, template_content = auto_choose_prompt_template(
                prompt_classifier_agent,
                user_request
            )
        else:
            template_name, template_content = loaded_template

    elif mode == "2":
        print("Classifying prompt type...")
        template_name, template_content = auto_choose_prompt_template(
            prompt_classifier_agent,
            user_request
        )

    elif mode == "3":
        template_name, template_content = choose_prompt_template()

    else:
        print("Invalid choice. Auto-selecting template.")
        template_name, template_content = auto_choose_prompt_template(
            prompt_classifier_agent,
            user_request
        )

    generate_and_save_prompt(
        user_request=user_request,
        template_name=template_name,
        template_content=template_content,
        prompt_architect_agent=prompt_architect_agent,
        prompt_qa_agent=prompt_qa_agent
    )


# ------------------------------------------------------------
# MAIN MENU
# ------------------------------------------------------------

def print_menu() -> None:
    print()
    print("PROMPT ARCHITECT AGENT")
    print("======================")
    print("1. Create new master prompt")
    print("2. Review existing saved prompt")
    print("3. Show saved prompts")
    print("4. Show prompt history")
    print("5. Regenerate prompt from history")
    print("6. Show prompt quality scores")
    print("7. Show score summary")
    print("8. Exit")
    print()


def main() -> None:
    setup_folders()
    check_required_files()

    prompt_architect_agent, prompt_qa_agent, prompt_classifier_agent = create_agents()

    while True:
        print_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            create_new_master_prompt(
                prompt_architect_agent,
                prompt_qa_agent,
                prompt_classifier_agent
            )

        elif choice == "2":
            review_existing_prompt(prompt_qa_agent)

        elif choice == "3":
            show_saved_prompts()

        elif choice == "4":
            show_prompt_history()

        elif choice == "5":
            regenerate_prompt_from_history(
                prompt_architect_agent,
                prompt_qa_agent,
                prompt_classifier_agent
            )

        elif choice == "6":
            show_prompt_scores()

        elif choice == "7":
            show_score_summary()

        elif choice == "8":
            print("Exiting Prompt Architect Agent.")
            break

        else:
            print("Invalid choice. Please choose 1, 2, 3, 4, 5, 6, 7, or 8.")


if __name__ == "__main__":
    main()