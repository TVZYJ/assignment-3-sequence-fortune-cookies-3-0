import time, random
from copy import deepcopy
from collections import deque
from Sequence.sequence_model import SequenceGameRule

THINKTIME = 0.9 # max thinking time
NUM_PLAYERS = 2
MAX_DEPTH = 2 # set the amx depth for BFS to search 

class myAgent:
    def __init__(self, _id):
        self.id = _id
        self.game_rule = SequenceGameRule(NUM_PLAYERS)

    def GetActions(self, state):
        return self.game_rule.getLegalActions(state, self.id)

    def DoAction(self, state, action):
        score_before = state.agents[self.id].score
        state = self.game_rule.generateSuccessor(state, action, self.id)
        score_after = state.agents[self.id].score
        return state, score_after > score_before
    
    # heuristic function to assign score
    def Heuristic(self, state, action):
        board = state.board.chips
        agent_state = state.agents[self.id]
        my_color = agent_state.colour
        opp_color = agent_state.opp_colour
        score = 0

        if action["type"] == "place" and action["coords"]:
            r, c = action["coords"]
            if (r, c) in [(4,4), (4,5), (5,4), (5,5)]:
                score += 10
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            score += 2
        elif action["type"] == "remove" and action["coords"]:
            r, c = action["coords"]
            if board[r][c] == opp_color:
                score += 5

        return score
    
    # BFS
    def SelectAction(self, actions, rootstate):
        start_time = time.time()
        queue = deque([(deepcopy(rootstate), [], 0)])
        best_action = None
        best_score = float('-inf')

        while queue and time.time() - start_time < THINKTIME:
            state, path, depth = queue.popleft()
            if depth > MAX_DEPTH:
                continue

            new_actions = self.GetActions(state)
            for action in new_actions:
                next_state = deepcopy(state)
                next_state, goal = self.DoAction(next_state, action)
                new_path = path + [action]
                h_score = self.Heuristic(next_state, action)

                if h_score > best_score:
                    best_score = h_score
                    best_action = new_path[0]

                if depth + 1 <= MAX_DEPTH:
                    queue.append((next_state, new_path, depth + 1))

        return best_action if best_action else random.choice(actions)