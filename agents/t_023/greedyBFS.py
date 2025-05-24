import heapq
import time
import random
from copy import deepcopy

THINKTIME = 0.9
MAX_DEPTH = 2  # set the max depth for BFS to search

# easy heuristic 
def light_heuristic(state, agent_id):
    board = state.board.chips
    my_color = state.agents[agent_id].colour
    score = 0
    for r in range(10):
        for c in range(10):
            if board[r][c] == my_color:
                score += 1
                if 3 <= r <= 6 and 3 <= c <= 6:
                    score += 0.5  
    return score

class myAgent():
    def __init__(self, _id):
        self.id = _id
        from Sequence.sequence_model import SequenceGameRule
        self.game_rule = SequenceGameRule(2)

    def SelectAction(self, actions, rootstate):
        start_time = time.time()
        root_score = light_heuristic(rootstate, self.id)
        heap = [(-root_score, 0, deepcopy(rootstate), [])]  # max-heap
        visited = set()

        while heap and time.time() - start_time < THINKTIME:
            neg_score, depth, state, path = heapq.heappop(heap)

            if depth >= MAX_DEPTH:
                continue

            legal_actions = self.game_rule.getLegalActions(state, self.id)
            for action in legal_actions:
                next_state = deepcopy(state)
                next_state = self.game_rule.generateSuccessor(next_state, action, self.id)
                new_path = path + [action]
                state_key = str(next_state.board.chips) + str(next_state.agents[self.id].hand)
                
                if state_key in visited:
                    continue
                visited.add(state_key)

                if next_state.agents[self.id].score > state.agents[self.id].score:
                    return new_path[0]  # 如果得分提高，立即返回

                h = light_heuristic(next_state, self.id)
                heapq.heappush(heap, (-h, depth + 1, next_state, new_path))

        return random.choice(actions)  # 时间耗尽 fallback