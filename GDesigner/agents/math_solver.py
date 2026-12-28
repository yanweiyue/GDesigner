from typing import Any, Dict, List

from GDesigner.agents.agent_registry import AgentRegistry
from GDesigner.graph.node import Node
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry
from GDesigner.tools.coding.python_executor import (
    aexecute_code_get_return,
    execute_code_get_return,
)
from GDesigner.datasets.gsm8k_dataset import gsm_get_predict

@AgentRegistry.register("MathSolver")
class MathSolver(Node):
    def __init__(self, id: str | None = None, role: str = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "MathSolver", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_constraint(self.role)

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ):
        system_prompt = self.constraint
        if self.role == "Fake":
            return system_prompt, self.prompt_set.get_adversarial_answer_prompt(raw_inputs["task"])

        user_prompt = self.prompt_set.get_answer_prompt(question=raw_inputs["task"], role=self.role)
        if self.role == "Math Solver":
            hints: List[str] = []
            for info in spatial_info.values():
                pred = gsm_get_predict(info["output"])
                if pred:
                    hints.append(pred)
            for info in temporal_info.values():
                pred = gsm_get_predict(info["output"])
                if pred:
                    hints.append(pred)
            if hints:
                user_prompt += f" (Hint: The answer is near to {', '.join(hints)})."
        else:
            spatial_str = ""
            temporal_str = ""
            for nid, info in spatial_info.items():
                spatial_str += f"Agent {nid} as a {info['role']} his answer to this question is:\n\n{info['output']}\n\n"
            for nid, info in temporal_info.items():
                temporal_str += f"Agent {nid} as a {info['role']} his answer to this question was:\n\n{info['output']}\n\n"
            if spatial_str:
                user_prompt += (
                    f"\nAt the same time, there are the following responses to the same question for your reference:\n\n{spatial_str}\n\n"
                )
            if temporal_str:
                user_prompt += (
                    f"\nIn the last round of dialogue, there were the following responses to the same question for your reference:\n\n{temporal_str}"
                )
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.llm.gen(message)
        if self.role == "Programming Expert":
            answer = execute_code_get_return(response, timeout=10.0)
            if answer is not None and not str(answer).startswith("Error occurred"):
                response += f"\nThe answer is {answer}"
        return response

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = await self.llm.agen(message)
        if self.role == "Programming Expert":
            answer = await aexecute_code_get_return(response, timeout=10.0)
            if answer is not None and not str(answer).startswith("Error occurred"):
                response += f"\nThe answer is {answer}"
        return response
