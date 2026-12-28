import random
from typing import Dict, List, Optional, Tuple

def generate_complete_graph(n: int) -> List[List[int]]:
    return [[1 if i != j else 0 for j in range(n)] for i in range(n)]

def generate_chain_graph(n: int) -> List[List[int]]:
    return [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)]

def generate_star_graph(n: int) -> List[List[int]]:
    matrix = [[0] * n for _ in range(n)]
    for i in range(1, n):
        matrix[0][i] = 1
    return matrix

def generate_tree_graph(n: int) -> List[List[int]]:
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n:
            matrix[i][left] = 1
        if right < n:
            matrix[i][right] = 1
    return matrix

def generate_layered_graph(n: int, layer_num: int = 2, seed: Optional[int] = None) -> List[List[int]]:
    if n <= 1:
        return [[0] * n for _ in range(n)]
    rng = random.Random(seed) if seed is not None else random
    adj = [[0] * n for _ in range(n)]
    eff_layers = min(layer_num, n)
    base_size = n // eff_layers
    rem = n % eff_layers
    layers: List[int] = []
    for l_idx in range(eff_layers):
        layers.extend([l_idx] * (base_size + (1 if l_idx < rem else 0)))
    rng.shuffle(layers)
    for i in range(n):
        for j in range(n):
            if layers[j] == layers[i] + 1:
                adj[i][j] = 1
    return adj

def generate_mesh_dag(n: int) -> List[List[int]]:
    return [[1 if j > i else 0 for j in range(n)] for i in range(n)]

def generate_random_graph(n: int, edge_prob: float = 0.5, seed: Optional[int] = None) -> List[List[int]]:
    rng = random.Random(seed) if seed is not None else random
    return [[1 if (i != j and rng.random() < edge_prob) else 0 for j in range(n)] for i in range(n)]

def generate_full_temporal(n: int) -> List[List[int]]:
    return [[1 for _ in range(n)] for _ in range(n)]

def generate_zero_matrix(n: int) -> List[List[int]]:
    return [[0 for _ in range(n)] for _ in range(n)]

def build_topology_masks(
    mode: str,
    n: int,
    seed: Optional[int] = None,
) -> Tuple[List[List[int]], List[List[int]]]:
    m = mode.lower()
    if m in ("directanswer", "cot"):
        return [[0]], [[0]]
    if m in ("complete", "fullconnected", "gdesigner", "gptswarm"):
        spatial = generate_complete_graph(n)
        temporal = generate_zero_matrix(n) if m in ("complete", "gptswarm", "gdesigner") else generate_full_temporal(n)
        return spatial, temporal
    if m == "random":
        return generate_random_graph(n, edge_prob=0.5, seed=seed), generate_zero_matrix(n)
    if m == "layered":
        return generate_layered_graph(n, layer_num=2, seed=seed), generate_zero_matrix(n)
    if m == "chain":
        spatial = generate_chain_graph(n)
        temporal = [[1 if (i == n - 1 and j == 0) else 0 for j in range(n)] for i in range(n)]
        return spatial, temporal
    if m == "star":
        return generate_star_graph(n), generate_zero_matrix(n)
    if m == "tree":
        return generate_tree_graph(n), generate_zero_matrix(n)
    if m == "mesh":
        return generate_mesh_dag(n), generate_zero_matrix(n)
    if m == "debate":
        return generate_zero_matrix(n), generate_full_temporal(n)
    raise ValueError(f"Unsupported topology mode: {mode}")

def get_domain_roles(domain: str, n: int) -> List[str]:
    d = domain.lower()
    if d == "mmlu":
        pool = [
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
    elif d in ("gsm8k", "multiarith", "svamp"):
        pool = ["Math Solver", "Mathematical Analyst", "Programming Expert", "Inspector"]
    elif d == "aqua":
        pool = ["Math Solver", "Mathematical Analyst", "Programming Expert", "Inspector", "Critic"]
    elif d == "humaneval":
        pool = ["Project Manager", "Algorithm Designer", "Programming Expert", "Test Analyst", "Bug Fixer"]
    else:
        pool = ["Normal"]
    return [pool[i % len(pool)] for i in range(n)]

def build_node_kwargs(
    domain: str,
    n: int,
    mode: str = "GDesigner",
    seed: Optional[int] = None,
) -> List[Dict]:
    m = mode.lower()
    d = domain.lower()
    if m in ("directanswer", "cot"):
        if d in ("gsm8k", "multiarith", "svamp"):
            return [{"role": "Math Solver"}]
        if d == "humaneval":
            return [{"role": "Programming Expert"}]
        return [{"role": "Normal"}]

    roles = get_domain_roles(domain, n)
    return [{"role": r} for r in roles]

def get_default_agent_and_decision(domain: str, mode: str) -> Tuple[str, str]:
    d = domain.lower()
    m = mode.lower()
    if m in ("directanswer", "cot"):
        if d in ("gsm8k", "multiarith", "svamp"):
            return "MathSolver", "FinalDirect"
        if d == "humaneval":
            return "CodeWriting", "FinalDirect"
        return "AnalyzeAgent", "FinalDirect"

    if d in ("gsm8k", "multiarith", "svamp"):
        return "MathSolver", "FinalRefer"
    if d == "humaneval":
        return "CodeWriting", "FinalWriteCode"
    return "AnalyzeAgent", "FinalRefer"

def get_default_num_rounds(mode: str) -> int:
    if mode.lower() in ("directanswer", "cot"):
        return 1
    return 3
