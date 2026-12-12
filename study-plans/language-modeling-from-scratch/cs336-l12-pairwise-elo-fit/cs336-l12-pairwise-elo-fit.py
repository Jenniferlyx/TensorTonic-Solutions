import torch

def pairwise_elo_fit(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    outcomes: torch.Tensor, steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: ratings, rankings, fitted_probabilities, component_ids (tensors), connected (bool).
    """
    device = outcomes.device
    num_matches = outcomes.numel()
    ratings = torch.zeros(num_models, dtype=torch.float64)
    scale = math.log(10) / 400

    if num_matches > 0:
        for _ in range(steps):
            # 每条记录各有一个预测值，表示 A 方获胜的概率
            rating_diff = ratings[model_a] - ratings[model_b]
            probabilities = torch.sigmoid(scale * rating_diff)
            # 每场比赛对 A 方的梯度贡献，B 方取相反数
            delta = (outcomes - probabilities) * (scale / num_matches)

            gradient = torch.zeros_like(ratings)
            gradient.index_add_(0, model_a, delta)
            gradient.index_add_(0, model_b, -delta)

            ratings = ratings + learning_rate * gradient
            ratings = ratings - ratings.mean()

    fitted_probabilities = torch.sigmoid(
        scale * (ratings[model_a] - ratings[model_b])
    )
    # 按最终 Elo 分数从高到低排列的模型编号
    rankings = torch.argsort(ratings, descending=True, stable=True)

    # 3. 建立无向图：只要两个模型比过，就互相加入邻居列表
    neighbors = [[] for _ in range(num_models)]
    for a, b in zip(model_a.tolist(), model_b.tolist()):
        neighbors[a].append(b)
        neighbors[b].append(a)

    component_ids = [-1] * num_models
    num_components = 0
    for start in range(num_models):
        if component_ids[start] != -1:
            continue
        component_ids[start] = num_components
        stack = [start]

        while stack:
            model = stack.pop()
            for neighbor in neighbors[model]:
                if component_ids[neighbor] == -1:
                    component_ids[neighbor] = num_components
                    stack.append(neighbor)
        num_components += 1
    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": fitted_probabilities,
        "component_ids": torch.tensor(component_ids, dtype=torch.int64, device=device),
        "connected": num_components == 1,
    } 
        
     
