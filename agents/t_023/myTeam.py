from template import Agent
from Sequence.sequence_model import SequenceGameRule
from Sequence.sequence_model import SequenceState
from Sequence.sequence_utils import EMPTY
from Sequence.sequence_model import COORDS
import random
import time
import heapq
import copy

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.max_time = 0.9
        self.branching_limit = 30  # maximum to expand 10 next actions 

    # Greedy
    def heuristic(self, game_state, action):
        plr_state = game_state.agents[self.id]
        board = game_state.board.chips
        my_color = plr_state.colour
        opp_color = plr_state.opp_colour
        # Rule-based shortcut — try forming sequence immediately
        try:
            simulated = copy.deepcopy(game_state)
            simulated = self.rule.generateSuccessor(simulated, action, self.id)
            plr_sim = simulated.agents[self.id]

            if action["type"] == "place" and action["coords"] is not None:
                seq_info, _ = self.rule.checkSeq(simulated.board.chips, plr_sim, action["coords"])
                if seq_info and seq_info["num_seq"] > 0:
                    return 999
        except Exception as e:
            print(f"[rule-based shortcut error] {e}")
        score = 0

        if action["type"] == "place":
            r, c = action["coords"]

            # form sequence
            seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
            if seq_info and seq_info["num_seq"] > 0:
                return 100

            # take Heart of the Board
            if (r, c) in heart_coords:
                temp_board = [row[:] for row in board]
                temp_board[r][c] = my_color
                if all(temp_board[y][x] == my_color for y, x in heart_coords):
                    return 99
                score += 20

            # surrounding my chips
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            score += 1

            # board of heart priority
            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

        elif action["type"] == "remove":
            r, c = action["coords"]

            # break Heart of the Board
            if (r, c) in heart_coords and board[r][c] == opp_color:
                opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
                if opp_heart >= 3:
                    return 80
                score += 30

            # remove opponent
            if board[r][c] == opp_color:
                score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

        elif action["type"] == "trade":
            return 1

        return score
    
    def SelectAction(self, actions, game_state):
        # K = 15
        # limited_actions = actions[:K]  # take first K actions only
        scored = []

        # only considers first K actions
        for action in actions:  
            score = self.heuristic(game_state, action)
            scored.append((score, action)) 

        if not scored:
            return random.choice(actions)

        max_score = max(score for score, _ in scored)
        best_actions = [action for score, action in scored if score == max_score]
        
        return random.choice(best_actions)