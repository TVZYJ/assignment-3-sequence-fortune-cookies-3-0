# submission 14
from template import Agent
from Sequence.sequence_model import SequenceGameRule
from Sequence.sequence_model import SequenceState
from Sequence.sequence_utils import EMPTY
from Sequence.sequence_model import COORDS
import random
import time
import copy

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.max_time = 0.9

    # def heuristic(self, game_state, action):
    #     plr_state = game_state.agents[self.id]
    #     board = game_state.board.chips
    #     my_color = plr_state.colour
    #     opp_color = plr_state.opp_colour

    #     score = 0

    #     if action["type"] == "place":
    #         r, c = action["coords"]

    #         # handle two-eyed Jack (jc, jd)
    #         play_card = action.get("play_card")
    #         if play_card in ['jd', 'jc']:
    #             if (r, c) in heart_coords:
    #                 return 950
    #             opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
    #             if self._is_critical_block_point(board, r, c, opp_color):
    #                 return 940
    #             my_potential = self._potential_line_score(board, r, c, my_color)
    #             if my_potential >= 4:
    #                 return 930
    #             # fallback to normal score below if none of the above match

    #         if (r, c) in heart_coords:
    #             try:
    #                 simulated = copy.deepcopy(game_state)
    #                 simulated = self.rule.generateSuccessor(simulated, action, self.id)
    #                 temp_board = simulated.board.chips
    #                 if all(temp_board[y][x] == my_color for y, x in heart_coords):
    #                     return 1000
    #             except:
    #                 pass

    #         seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
    #         if seq_info and seq_info["num_seq"] > 0:
    #             if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
    #                 return 110
    #             return 999

    #         if (r, c) in heart_coords:
    #             temp_board = [row[:] for row in board]
    #             temp_board[r][c] = my_color
    #             if all(temp_board[y][x] == my_color for y, x in heart_coords):
    #                 return 100
    #             score += 20

    #         for dr in [-1, 0, 1]:
    #             for dc in [-1, 0, 1]:
    #                 nr, nc = r + dr, c + dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10:
    #                     if board[nr][nc] == my_color:
    #                         score += 1

    #         score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)
    #         score += self._potential_line_score(board, r, c, my_color) * 10

    #         opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
    #         if opp_threat >= 4:
    #             score += 50
    #         elif opp_threat == 3:
    #             score += 25
    #         elif opp_threat == 2:
    #             score += 10

    def heuristic(self, game_state, action):
        plr_state = game_state.agents[self.id]
        board = game_state.board.chips
        my_color = plr_state.colour
        opp_color = plr_state.opp_colour

        score = 0

        if action["type"] == "place" and action["coords"] is not None:
            r, c = action["coords"]

            play_card = action.get("play_card")
            is_double_j = play_card in ['jd', 'jc']  # if two-eyed Jack

            # simulate new state 
            try:
                simulated = copy.deepcopy(game_state)
                simulated = self.rule.generateSuccessor(simulated, action, self.id)
                sim_board = simulated.board.chips
                seq_info, _ = self.rule.checkSeq(sim_board, simulated.agents[self.id], (r, c))
            except:
                sim_board = [row[:] for row in board]
                sim_board[r][c] = my_color  # fallback
                seq_info = None

            # if can form a sequence
            if seq_info and seq_info["num_seq"] > 0:
                if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
                    return 110
                return 999

            # Heart of Board done
            if (r, c) in heart_coords and all(sim_board[y][x] == my_color for y, x in heart_coords):
                return 1000 if not is_double_j else 950

            # Strong connection potential
            if self._is_critical_block_point(board, r, c, opp_color):
                return 940 if is_double_j else 50

            # 强连线潜力
            potential = self._potential_line_score(board, r, c, my_color)
            if potential >= 4:
                return 930 if is_double_j else score + 40

            # keep regular heuristic
            if (r, c) in heart_coords:
                score += 20

            # surrounding own chips, more score
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_color:
                        score += 1

            # Central Reward
            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

            # Bonus points for the length of the potential line
            score += potential * 10

            # Stop the opponent's potential line (not fatal)
            opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
            if opp_threat >= 4:
                score += 50
            elif opp_threat == 3:
                score += 25
            elif opp_threat == 2:
                score += 10

            return score
        
        # remove 
        elif action["type"] == "remove":
            r, c = action["coords"]
            if board[r][c] != opp_color:
                return 0

            if self._is_part_of_opponent_line(board, r, c, opp_color):
                score += 60

            if (r, c) in heart_coords:
                opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
                if opp_heart >= 3:
                    return 90
                score += 30

            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

        # trade 
        elif action["type"] == "trade":
            my_hand = plr_state.hand
            dead_count = 0
            for card in my_hand:
                coords = COORDS.get(card, [])
                if not coords or all(board[r][c] != EMPTY for r, c in coords):
                    dead_count += 1

            if dead_count >= 1:
                return 40
            # elif dead_count == 1:
            #     return 15
            else:
                return 1

        return score

    def _potential_line_score(self, board, r, c, my_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        max_count = 0
        for dr, dc in directions:
            count = 1
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            count += 1
                        else:
                            break
                    else:
                        break
            max_count = max(max_count, count)
        return max_count if max_count >= 2 else 0

    def _block_opponent_potential_line_score(self, board, r, c, opp_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        max_count = 0
        for dr, dc in directions:
            count = 0
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == opp_color:
                            count += 1
                        elif board[nr][nc] == EMPTY:
                            continue
                        else:
                            break
                    else:
                        break
            max_count = max(max_count, count)
        return max_count

    def _is_part_of_opponent_line(self, board, r, c, opp_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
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

    def SelectAction(self, actions, game_state):
        scored = []
        for action in actions:
            score = self.heuristic(game_state, action)
            tie_breaker = self._secondary_score(action)
            scored.append((score, tie_breaker, action))

        if not scored:
            return random.choice(actions)

        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[0][2]

    def _secondary_score(self, action):
        if action["type"] != "place" or action["coords"] is None:
            return 0
        r, c = action["coords"]
        return max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)
    
    def _is_critical_block_point(self, board, r, c, opp_color):
        if board[r][c] != EMPTY:
            return False  

        directions = [(-1, 0), (0, -1), (-1, -1), (-1, 1)]  
        for dr, dc in directions:
            count = 1  
            empty_before = False
            empty_after = False

            for step in range(1, 5):
                nr = r - dr * step
                nc = c - dc * step
                if 0 <= nr < 10 and 0 <= nc < 10:
                    if board[nr][nc] == opp_color:
                        count += 1
                    elif board[nr][nc] == EMPTY:
                        empty_before = True
                        break
                    else:
                        break
                else:
                    break

            for step in range(1, 5):
                nr = r + dr * step
                nc = c + dc * step
                if 0 <= nr < 10 and 0 <= nc < 10:
                    if board[nr][nc] == opp_color:
                        count += 1
                    elif board[nr][nc] == EMPTY:
                        empty_after = True
                        break
                    else:
                        break
                else:
                    break

            if count >= 4:
                return True

        return False