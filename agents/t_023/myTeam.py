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
corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]
class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.max_time = 0.9
        # self.branching_limit = 30  # maximum to expand 10 next actions 
    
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
            temp_board = simulated.board.chips
            # top priority for Heart of Board
            if all(temp_board[y][x] == my_color for y, x in heart_coords):
                return 1000
            
            # second priority for forming a sequence
            plr_sim = simulated.agents[self.id]
            if action["type"] == "place" and action["coords"] is not None:
                seq_info, _ = self.rule.checkSeq(temp_board, plr_sim, action["coords"])
                if seq_info and seq_info["num_seq"] > 0:
                    if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
                        return 110  # use corner to form a sequence
                    return 999
                
        except Exception as e:
            print(f"[rule-based shortcut error] {e}")
        score = 0

        if action["type"] == "place":
            r, c = action["coords"]

            # form sequence
            seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
            if seq_info and seq_info["num_seq"] > 0:
                return 99

            # take Heart of the Board
            if (r, c) in heart_coords:
                temp_board = [row[:] for row in board]
                temp_board[r][c] = my_color
                if all(temp_board[y][x] == my_color for y, x in heart_coords):
                    return 100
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
            if board[r][c] != opp_color:
                return 0  # not remove 

            # break potential sequence
            if self._is_part_of_opponent_line(board, r, c, opp_color):
                score += 60

            # break Heart of Board
            if (r, c) in heart_coords:
                opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
                if opp_heart >= 3:
                    return 90  # remove Heart of Board immediately
                score += 30

            # centre preference
            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)


        elif action["type"] == "trade":
            my_hand = game_state.agents[self.id].hand
            board = game_state.board.chips

            dead_count = 0
            for card in my_hand:
                coords = COORDS.get(card, [])
                if not coords or all(board[r][c] != EMPTY for r, c in coords):
                    dead_count += 1

            if dead_count >= 2:
                return 40  # more than 2 dead cards 
            elif dead_count == 1:
                return 15  # one dead card
            else:
                return 1  # no dead card, no need to trade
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
    
    def _is_part_of_opponent_line(self, board, r, c, opp_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (1, 1), (-1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1  # include this position
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == opp_color:
                            count += 1
                        else:
                            break
                    else:
                        break
            if count >= 3:
                return True
        return False