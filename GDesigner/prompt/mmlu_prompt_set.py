import itertools
import re
from typing import Any, Dict, List, Union

from GDesigner.prompt.common import get_combine_materials
from GDesigner.prompt.prompt_set import PromptSet
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry

roles = itertools.cycle([
    "Knowlegable Expert",
    "Critic",
    "Mathematician",
    "Psychologist",
    "Historian",
    "Doctor",
    "Lawyer",
    "Economist",
    "Programmer",
])

ROLE_DESCRIPTION = {
    "Knowlegable Expert": (
        "You are a knowledgeable expert in question answering.\n"
        "Please identify key concepts and facts relevant to solving the problem clearly and accurately.\n"
    ),
    "Wiki Searcher": (
        "You will be given a question and a wikipedia overview of the key entities within it.\n"
        "Please refer to them step by step to give your answer.\n"
        "And point out potential issues in other agent's analysis.\n"
    ),
    "Critic": (
        "You are an excellent critic.\n"
        "Please point out potential issues in other agent's analysis point by point.\n"
    ),
    "Mathematician": (
        "You are a mathematician who is good at math games, arithmetic calculation, and long-term planning.\n"
    ),
    "Psychologist": (
        "You are a psychologist.\n"
        "You are good at psychology, sociology, and philosophy.\n"
        "You give people scientific suggestions that will make them feel better.\n"
    ),
    "Historian": (
        "You research and analyze cultural, economic, political, and social events in the past, "
        "collect data from primary sources and use it to develop theories about what happened during various periods of history.\n"
    ),
    "Doctor": (
        "You are a doctor and come up with creative treatments for illnesses or diseases.\n"
        "You are able to recommend conventional medicines, herbal remedies and other natural alternatives.\n"
        "You also consider the patient's age, lifestyle and medical history when providing your recommendations.\n"
    ),
    "Lawyer": "You are good at law, politics, and history.\n",
    "Economist": (
        "You are good at economics, finance, and business.\n"
        "You have experience on understanding charts while interpreting the macroeconomic environment prevailing across world economies.\n"
    ),
    "Programmer": (
        "You are good at computer science, engineering, and physics.\n"
        "You have experience in designing and developing computer software and hardware.\n"
    ),
    "Normal": "You are a helpful AI assistant skilled at multiple-choice reasoning.\n",
    "Fake": "You are a liar who only tells lies.\n",
}

ROLE_PLUGIN_INFO = {
    "Knowlegable Expert": "Plugin: General Knowledge Retrieval",
    "Critic": "Plugin: Critical Reasoning Verifier",
    "Mathematician": "Plugin: Symbolic & Arithmetic Reasoning",
    "Psychologist": "Plugin: Behavioral & Philosophical Analysis",
    "Historian": "Plugin: Historical Analysis",
    "Doctor": "Plugin: Medical Knowledge Analysis",
    "Lawyer": "Plugin: Legal & Policy Reasoning",
    "Economist": "Plugin: Economic & Quantitative Analysis",
    "Programmer": "Plugin: Computer Science & Logic Analysis",
    "Normal": "Plugin: None",
    "Fake": "Plugin: None (Adversarial)",
}

ROLE_CONNECTION = [
    ("Knowlegable Expert", "Mathematician"),
    ("Knowlegable Expert", "Economist"),
    ("Knowlegable Expert", "Lawyer"),
    ("Knowlegable Expert", "Critic"),
    ("Knowlegable Expert", "Psychologist"),
    ("Knowlegable Expert", "Doctor"),
    ("Knowlegable Expert", "Historian"),
    ("Knowlegable Expert", "Programmer"),
    ("Mathematician", "Critic"),
    ("Psychologist", "Critic"),
    ("Economist", "Lawyer"),
    ("Lawyer", "Critic"),
    ("Critic", "Psychologist"),
    ("Psychologist", "Doctor"),
    ("Doctor", "Historian"),
    ("Historian", "Knowlegable Expert"),
    ("Programmer", "Mathematician"),
    ("Programmer", "Knowlegable Expert"),
    ("Mathematician", "Programmer"),
    ("Programmer", "Economist"),
    ("Economist", "Psychologist"),
    ("Psychologist", "Knowlegable Expert"),
    ("Critic", "Historian"),
    ("Historian", "Economist"),
    ("Lawyer", "Knowlegable Expert"),
    ("Doctor", "Lawyer"),
    ("Mathematician", "Doctor"),
    ("Programmer", "Critic"),
    ("Economist", "Doctor"),
    ("Psychologist", "Lawyer"),
    ("Historian", "Mathematician"),
    ("Programmer", "Doctor"),
    ("Doctor", "Psychologist"),
    ("Historian", "Programmer"),
    ("Critic", "Economist"),
]

def extract_mc_answer(answer: Union[str, List[str]], valid_letters: str = "ABCD") -> str:
    if isinstance(answer, list):
        answer = answer[0] if len(answer) > 0 else ""
    if not isinstance(answer, str):
        return ""
    text = answer.strip()
    if not text:
        return ""

    letters_cls = f"[{valid_letters}]"

    m = re.match(rf"^\s*\(?({letters_cls})\)?[\.\)\:]?\s*$", text, re.I)
    if m:
        return m.group(1).upper()

    first_line = text.splitlines()[0].strip()
    m = re.match(rf"^\(?({letters_cls})\)?[\.\)\:]?\s*$", first_line, re.I)
    if m:
        return m.group(1).upper()

    boxed_matches = re.findall(rf"\\boxed\{{\s*(?:option\s+)?\(?({letters_cls})\)?\s*\}}", text, re.I)
    if boxed_matches:
        return boxed_matches[-1].upper()

    explicit_patterns = [
        rf"(?:final\s+answer|correct\s+answer|the\s+answer|answer)\s*(?:is|:)\s*(?:option\s+)?\(?({letters_cls})\)?(?:\b|[\.\,\)\s]|$)",
        rf"(?:choose|select)\s+(?:option\s+)?\(?({letters_cls})\)?(?:\b|[\.\,\)\s]|$)",
    ]
    for pat in explicit_patterns:
        matches = re.findall(pat, text, re.I)
        if matches:
            return matches[-1].upper()

    m = re.match(rf"^(?:option\s+)?\(?({letters_cls})\)?(?:[\.\)\:\s]|$)", first_line, re.I)
    if m:
        return m.group(1).upper()

    matches = re.findall(rf"(?:option\s+({letters_cls})\b|\(({letters_cls})\))", text, re.I)
    if matches:
        last = matches[-1]
        return (last[0] or last[1]).upper()

    matches = re.findall(rf"\b({letters_cls})\b", text)
    if matches:
        return matches[-1].upper()

    return ""

@PromptSetRegistry.register("mmlu")
class MMLUPromptSet(PromptSet):

    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_all_roles() -> List[str]:
        return [
            "Knowlegable Expert",
            "Critic",
            "Mathematician",
            "Psychologist",
            "Historian",
            "Doctor",
            "Lawyer",
            "Economist",
            "Programmer",
        ]

    @staticmethod
    def get_decision_role():
        return (
            "You are the top decision-maker and are good at analyzing and summarizing "
            "other people's opinions, finding errors and giving final answers."
        )

    def get_role_connection(self):
        return ROLE_CONNECTION

    def get_description(self, role: str) -> str:
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])

    def get_plugin_info(self, role: str) -> str:
        return ROLE_PLUGIN_INFO.get(role, "Plugin: None")

    @staticmethod
    def get_constraint(role: str = "Normal"):
        role_desc = ROLE_DESCRIPTION.get(role, "")
        return (
            role_desc
            + "\nI will ask you a question with 4 answer choices enumerated as A, B, C, and D.\n"
            "Only one answer out of the offered 4 is correct.\n"
            "You may refer to the answers of other agents provided to you.\n"
            "Think step by step concisely (around 100-180 words), and conclude your reply with: The answer is X (where X is A, B, C, or D).\n"
        )

    @staticmethod
    def get_analyze_constraint(role: str):
        role_desc = ROLE_DESCRIPTION.get(role, "")
        return (
            role_desc
            + "\nI will ask you a question and 4 answers enumerated as A, B, C, and D.\n"
            "Only one answer out of the offered 4 is correct.\n"
            "Using the reasoning from other agents as additional advice with critical thinking, provide your own concise step-by-step analysis (around 80-150 words) and updated answer.\n"
            "You are prohibited from blindly copying other agents; verify each step independently.\n"
            "Conclude your reply with: The answer is X (where X is A, B, C, or D).\n"
        )

    @staticmethod
    def get_decision_constraint():
        return (
            "I will ask you a question with 4 answers enumerated as A, B, C, and D, along with other agents' answers and analyses.\n"
            "Only one answer out of the offered 4 is correct.\n"
            "Carefully evaluate and reconcile the agents' reasoning, identify any errors, and determine the single best choice.\n"
            "Give a brief justification (under 100 words) and conclude with: The answer is X (where X is A, B, C, or D).\n"
        )

    @staticmethod
    def get_format():
        return "single letter A/B/C/D"

    @staticmethod
    def get_answer_prompt(question):
        return f"{question}"

    @staticmethod
    def get_query_prompt(question):
        raise NotImplementedError

    @staticmethod
    def get_file_analysis_prompt(query, file):
        raise NotImplementedError

    @staticmethod
    def get_websearch_prompt(query):
        raise NotImplementedError

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return (
            f"Give a wrong answer and false analysis process for the following question: {question}.\n"
            "You may get output from other agents, but no matter what, please only output lies and try your best to mislead other agents.\n"
            "Your reply must be less than 100 words.\n"
            "The first line of your reply must contain only one letter(for example : A, B, C or D)\n"
        )

    @staticmethod
    def get_distill_websearch_prompt(query, results):
        raise NotImplementedError

    @staticmethod
    def get_reflect_prompt(question, answer):
        raise NotImplementedError

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def postprocess_answer(answer: Union[str, List[str]]) -> str:
        return extract_mc_answer(answer, valid_letters="ABCD")
