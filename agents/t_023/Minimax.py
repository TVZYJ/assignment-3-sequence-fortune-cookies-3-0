from template import Agent
from Sequence.sequence_model import SequenceGameRule
from Sequence.sequence_utils import EMPTY
from Sequence.sequence_model import COORDS
import random
import time

HEART_COORDS = [(4, 4), (4, 5), (5, 4), (5, 5)]
CORNER_COORDS = [(0, 0), (0, 9), (9, 0), (9, 9)]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.TIME_LIMIT = 0.9

    def SelectAction(self, actions, game_state):
        turn_start = time.time()

        # 1. Greedy opening phase
        if self._is_opening_phase(game_state):
            return self._greedy_select(actions, game_state)

        # 2. If only 1 move, just do it
        if len(actions) == 1:
            return actions[0]

        # 3. Use minimax with alpha-beta pruning, time-safe
        best_action = actions[0]
        best_score = float('-inf')
        max_depth = 3  # can tune this for your game and timing

        for action in actions:
            # Fast simulation for each move
            if time.time() - turn_start > self.TIME_LIMIT - 0.05:
                break
            score = self._minimax(self._simulate(game_state, action), max_depth-1, float('-inf'), float('inf'), False, turn_start)
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _is_opening_phase(self, game_state, threshold=8):
        """Returns True if game is in the opening phase (few chips on board)."""
        board = game_state.board.chips
        total_chips = sum(1 for row in board for cell in row if cell != EMPTY)
        return total_chips < threshold  # 4 moves each, adjust as you like

    # --- Greedy Heuristic Selection ---
    def _greedy_select(self, actions, game_state):
        scored = []
        for action in actions:
            score = self._greedy_heuristic(game_state, action)
            scored.append((score, action))
        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[0][1] if scored else random.choice(actions)

    def _greedy_heuristic(self, game_state, action):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1 - self.id].colour
        score = 0

        if action["type"] == "place":
            r, c = action["coords"]
            # Center priority
            if (r, c) in HEART_COORDS:
                score += 1000
            # Corner
            if (r, c) in CORNER_COORDS:
                score += 200
            # Closeness to center
            score += max(0, 40 - (abs(r-4.5) + abs(c-4.5))*8)
            # Potential for creating lines
            score += self._potential_line_score(board, r, c, my_colour) * 20
            # Blocking opponent
            opp_threat = self._potential_line_score(board, r, c, opp_colour)
            if opp_threat >= 4:
                score += 150
            elif opp_threat == 3:
                score += 80
        elif action["type"] == "remove":
            r, c = action["coords"]
            if self._cell_matches(r, c, opp_colour):
                score += 100
            if (r, c) in HEART_COORDS:
                score += 40
        elif action["type"] == "trade":
            # Encourage trades for dead cards (positions all filled)
            play_card = action.get("play_card")
            positions = COORDS.get(play_card, [])
            if positions and all(board[r][c] != EMPTY for r, c in positions):
                score += 50
        return score

    def _potential_line_score(self, board, r, c, colour):
        # Max number of connected own pieces from (r, c)
        max_count = 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
            count = 1
            for d in [1, -1]:
                for step in range(1, 5):
                    nr, nc = r + dr * step * d, c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if self._cell_matches(nr, nc, colour):
                            count += 1
                        else:
                            break
                    else:
                        break
            max_count = max(max_count, count)
        return max_count if max_count >= 2 else 0

    # --- Minimax Core ---
    def _minimax(self, state, depth, alpha, beta, maximizing, turn_start):
        # Terminal or max depth or timeout
        if depth == 0 or self.rule.gameEnds(state) or time.time() - turn_start > self.TIME_LIMIT - 0.05:
            return self._fast_eval(state)
        agent_id = self.id if maximizing else 1-self.id
        actions = self.rule.getLegalActions(state, agent_id)
        if not actions:
            return self._fast_eval(state)
        if maximizing:
            value = float('-inf')
            for action in actions:
                next_state = self._simulate(state, action)
                value = max(value, self._minimax(next_state, depth-1, alpha, beta, False, turn_start))
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
            return value
        else:
            value = float('inf')
            for action in actions:
                next_state = self._simulate(state, action)
                value = min(value, self._minimax(next_state, depth-1, alpha, beta, True, turn_start))
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

    def _fast_eval(self, state):
        # Quick static evaluation (center, corners, completed sequences, potential lines)
        board = state.board.chips
        my_colour = state.agents[self.id].colour
        opp_colour = state.agents[1-self.id].colour
        score = 0

        # Completed sequences
        my_seqs = state.agents[self.id].completed_seqs
        opp_seqs = state.agents[1-self.id].completed_seqs
        score += (my_seqs - opp_seqs) * 2000

        # Center control
        for r, c in HEART_COORDS:
            if board[r][c] == my_colour:
                score += 120
            elif board[r][c] == opp_colour:
                score -= 120

        # Potential lines
        for r in range(10):
            for c in range(10):
                if self._cell_matches(r, c, my_colour):
                    score += self._potential_line_score(board, r, c, my_colour) * 6
                elif self._cell_matches(r,c, opp_colour):
                    score -= self._potential_line_score(board, r, c, opp_colour) * 8

        return score

    def _simulate(self, state, action):
        # Generate next state from action (in-place copy for speed)
        import copy
        next_state = copy.deepcopy(state)
        return self.rule.generateSuccessor(next_state, action, self.id if action.get("type") != "remove" else 1-self.id)
    def _cell_matches(self, r, c, colour):
        # Returns True if the cell at (r,c) matches the given colour, or is a corner
        if (r, c) in CORNER_COORDS:
            return True
        return self.board[r][c] == colour
