from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY
import random
import math

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95

        self.enhanced_position_matrix = self._build_enhanced_position_matrix()

        self.strategy_mode = "ultra_aggressive"
        self.aggression_multiplier = 1.0

    # Construct an enhanced position evaluation matrix
    def _build_enhanced_position_matrix(self):
        matrix = {}
        centers = heart_coords
        
        for r in range(10):
            for c in range(10):
                value = 2000  # Increase the base value
                
                # Heart of Board is of extremely high value
                if (r, c) in centers:
                    value += 10000  # Significantly enhance the Heart of Board value
                
                # The sub-central area
                if abs(r - 4.5) <= 2.5 and abs(c - 4.5) <= 2.5 and (r, c) not in centers:
                    value += 5000
                
                # Diagonal lines and critical routes
                if r == c or r + c == 9:
                    value += 3000
                
                # Strategic key points
                strategic_points = [(2,2), (2,7), (7,2), (7,7), (1,4), (1,5), (8,4), (8,5), (4,1), (5,1), (4,8), (5,8)]
                if (r, c) in strategic_points:
                    value += 2000
                
                # Nonlinear attenuation from the center
                center_dist = min(abs(r - 4.5) + abs(c - 4.5), 10)
                value += max(0, 2000 - center_dist * center_dist * 50)
                
                # Marginal severe punishment
                if r in [0, 9] or c in [0, 9]:
                    value -= 1500
                
                # Extreme punishment in the corner
                if (r, c) in [(0,0), (0,9), (9,0), (9,9)]:
                    value -= 3000
                
                matrix[(r, c)] = max(value, 200)
        
        return matrix
    
    # how to select actions 
    def SelectAction(self, actions, game_state):
        self.move_count += 1
        turn_start = time.time()
        
        # Dynamic strategy adjustment
        self._update_super_tactical_analysis(game_state)
        
        # Decision Tree
        decision = self._execute_super_tactical_decision_tree(actions, game_state)
        
        return decision
    
    # update strategy analysis 
    def _update_super_tactical_analysis(self, game_state):
        board = game_state.board.chips
        total_pieces = sum(1 for row in board for cell in row if cell != EMPTY)
        
        # Dynamic game stages and offensive adjustments
        if total_pieces < 10:
            self.strategy_mode = "ultra_aggressive_opening"
            self.aggression_multiplier = 1.5
        elif total_pieces < 30:
            self.strategy_mode = "dominant_middle"
            self.aggression_multiplier = 1.8
        else:
            self.strategy_mode = "crushing_endgame"
            self.aggression_multiplier = 2.0

    def heuristic(self, game_state, action):
        plr_state = game_state.agents[self.id]
        board = game_state.board.chips
        my_color = plr_state.colour
        opp_color = plr_state.opp_colour

        score = 0

        if action["type"] == "place":
            r, c = action["coords"]

            # Enhanced base location value
            base_value = self.enhanced_position_matrix.get((r, c), 0)
            score += base_value * self.aggression_multiplier

            # handle two-eyed Jack (jc, jd)
            play_card = action.get("play_card")
            if play_card in ['jd', 'jc']:
                if (r, c) in heart_coords:
                    return 950
                opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
                if opp_threat >= 4:
                    return 940
                my_potential = self._potential_line_score(board, r, c, my_color)
                if my_potential >= 4:
                    return 930
                # fallback to normal score below if none of the above match

            if (r, c) in heart_coords:
                try:
                    simulated = copy.deepcopy(game_state)
                    simulated = self.rule.generateSuccessor(simulated, action, self.id)
                    temp_board = simulated.board.chips
                    if all(temp_board[y][x] == my_color for y, x in heart_coords):
                        return 1000
                except:
                    pass

            seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
            if seq_info and seq_info["num_seq"] > 0:
                if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
                    return 110
                return 999

            if (r, c) in heart_coords:
                temp_board = [row[:] for row in board]
                temp_board[r][c] = my_color
                if all(temp_board[y][x] == my_color for y, x in heart_coords):
                    return 100
                score += 20

            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            score += 1

            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)
            score += self._potential_line_score(board, r, c, my_color) * 10

            opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
            if opp_threat >= 4:
                score += 50
            elif opp_threat == 3:
                score += 25
            elif opp_threat == 2:
                score += 10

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

        elif action["type"] == "trade":
            my_hand = plr_state.hand
            dead_count = 0
            for card in my_hand:
                coords = COORDS.get(card, [])
                if not coords or all(board[r][c] != EMPTY for r, c in coords):
                    dead_count += 1

            if dead_count >= 2:
                return 40
            elif dead_count == 1:
                return 15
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
    
