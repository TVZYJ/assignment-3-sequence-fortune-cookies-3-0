from template import Agent
import random
import json
import os
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_utils import EMPTY

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.1
LEARNING = False
WEIGHTS_FILE = "./agents/t_023/approx_q_weights.json"
TIME_LIMIT = 0.95
SAFETY_MARGIN = 0.05

CENTER_POS = [(4,4), (4,5), (5,4), (5,5)]
CORNER_POS = [(0,0),(0,9),(9,0),(9,9)]
OPENING_PRIORITY = CENTER_POS + CORNER_POS + [
    (3,4),(4,3),(5,3),(6,4),(4,6),(3,5),(6,5),(5,6),(3,3),(6,6)
]
FEATURES = [
    "is_center",
    "is_corner",
    "my_line_3plus",
    "opp_line_3plus",
    "block_center",
    "block_opp_win",
    "extend_chain"
    # Add more features as needed!
]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.weights = {feat: 0.0 for feat in FEATURES}
        self.load_weights()
        self.last_state_info = None  # (chips, agent stats, etc)
        self.last_action = None
        self.last_features = None

    def SelectAction(self, actions, game_state):
        turn_start = time.time()
        state_info = self._get_state_info(game_state)

        # --- Q-learning update (only if learning) ---
        if self.last_state_info is not None and self.last_action is not None and self.last_features is not None:
            reward = self.get_reward(self.last_state_info, state_info, self.last_action)
            next_features, _ = self.best_action_and_features(actions, state_info, turn_start)
            self.update(self.last_features, reward, next_features)

        # 1. Immediate win? (with timer)
        win_action = self.find_winning_move(actions, state_info, self.id, turn_start)
        if win_action:
            selected_action = win_action
            features = self.extract_features(state_info, win_action)
        else:
            # 2. Block opponent win?
            block_action = self.find_winning_move(actions, state_info, 1-self.id, turn_start)
            if block_action:
                selected_action = block_action
                features = self.extract_features(state_info, block_action)
            else:
                # 3. Dead card trade
                trade_action = self.find_dead_card_trade(actions, state_info)
                if trade_action:
                    selected_action = trade_action
                    features = self.extract_features(state_info, trade_action)
                else:
                    # 4. Approximate Q-selection with timer
                    features, selected_action = self.best_action_and_features(actions, state_info, turn_start)

        # Fallback if needed (timeout or not selected)
        if (selected_action is None) or (time.time() - turn_start > TIME_LIMIT - 0.01):
            selected_action = self.fallback_greedy_action(actions, state_info)
            features = self.extract_features(state_info, selected_action)

        # Save for learning
        self.last_state_info = state_info
        self.last_action = selected_action
        self.last_features = features
        return selected_action

    def _get_state_info(self, game_state):
        # Extract only essential, non-deepcopy representation of state
        board = [row[:] for row in game_state.board.chips]
        agent_stats = [
            (agent.colour, agent.completed_seqs)
            for agent in game_state.agents
        ]
        terminated = getattr(game_state, "terminated", False)
        return {
            "board": board,
            "agent_stats": agent_stats,
            "terminated": terminated
        }

    def best_action_and_features(self, actions, state_info, turn_start=None):
        if LEARNING and random.random() < EPSILON:
            action = random.choice(actions)
            return self.extract_features(state_info, action), action

        best_action = None
        best_features = None
        best_q = float('-inf')
        for action in actions:
            if turn_start and time.time() - turn_start > TIME_LIMIT - SAFETY_MARGIN:
                break
            features = self.extract_features(state_info, action)
            q = self.q_value(features)
            if q > best_q:
                best_q = q
                best_action = action
                best_features = features
        if best_action is None:
            best_action = self.fallback_greedy_action(actions, state_info)
            best_features = self.extract_features(state_info, best_action)
        return best_features, best_action

    def q_value(self, features):
        return sum(self.weights.get(k, 0.0) * v for k, v in features.items())

    def update(self, prev_features, reward, next_features):
        if not LEARNING:
            return
        prev_q = self.q_value(prev_features)
        next_q = self.q_value(next_features) if next_features else 0.0
        target = reward + GAMMA * next_q
        diff = ALPHA * (target - prev_q)
        for f in prev_features:
            self.weights[f] += diff * prev_features[f]
        self.save_weights()

    def extract_features(self, state_info, action):
        board = state_info["board"]
        my_colour = state_info["agent_stats"][self.id][0]
        opp_colour = state_info["agent_stats"][1 - self.id][0]
        feats = {f: 0.0 for f in FEATURES}
        if action.get('type') == 'place':
            r, c = action.get('coords')
            if (r, c) in CENTER_POS:
                feats["is_center"] = 1.0
            if (r, c) in CORNER_POS:
                feats["is_corner"] = 1.0
            feats["my_line_3plus"] = self._line_3plus(board, r, c, my_colour)
            feats["opp_line_3plus"] = self._line_3plus(board, r, c, opp_colour)
            feats["block_center"] = 1.0 if (r, c) in CENTER_POS and board[r][c] == opp_colour else 0.0
            feats["block_opp_win"] = self._would_block_win(board, r, c, opp_colour)
            feats["extend_chain"] = self._max_chain_len(board, r, c, my_colour)
        return feats

    def _line_3plus(self, board, r, c, colour):
        count = 0
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            n = 1
            for i in range(1,5):
                nr, nc = r+dr*i, c+dc*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                    n += 1
                else:
                    break
            if n >= 3:
                count += 1
        return float(count)

    def _would_block_win(self, board, r, c, opp_colour):
        # Simulate: place opp_colour at (r, c), check if win, then undo
        prev = board[r][c]
        board[r][c] = opp_colour
        win = False
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            count = 1
            for i in range(1,5):
                nr, nc = r+dr*i, c+dc*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_colour:
                    count += 1
                else:
                    break
            for i in range(1,5):
                nr, nc = r-dr*i, c-dc*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_colour:
                    count += 1
                else:
                    break
            if count >= 5:
                win = True
                break
        board[r][c] = prev
        return 1.0 if win else 0.0

    def _max_chain_len(self, board, r, c, colour):
        max_len = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            n = 1
            for i in range(1,5):
                nr, nc = r+dr*i, c+dc*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                    n += 1
                else:
                    break
            if n > max_len:
                max_len = n
        return float(max_len)

    def fallback_greedy_action(self, actions, state_info):
        best_action = None
        best_score = float('-inf')
        for action in actions:
            feats = self.extract_features(state_info, action)
            score = self.q_value(feats)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action if best_action else random.choice(actions)

    def find_dead_card_trade(self, actions, state_info):
        board = state_info["board"]
        # This only works if you have access to board layout (which card on which cell)
        # You may need to adapt this to your environment.
        for action in actions:
            if action.get('type') == 'trade':
                # Implement your dead-card logic here
                # E.g., if all positions of play_card are filled, it's dead.
                # You may need to access the board layout as well.
                return action
        return None

    def find_winning_move(self, actions, state_info, agent_id, turn_start=None):
        my_colour = state_info["agent_stats"][agent_id][0]
        board = state_info["board"]
        for action in actions:
            if turn_start and time.time() - turn_start > TIME_LIMIT - SAFETY_MARGIN:
                break
            if action.get('type') != 'place':
                continue
            r, c = action['coords']
            prev = board[r][c]
            board[r][c] = my_colour
            # Fast local win check: 5-in-a-row or all centers
            seq_win = False
            for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                count = 1
                for i in range(1,5):
                    nr, nc = r+dr*i, c+dc*i
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                        count += 1
                    else:
                        break
                for i in range(1,5):
                    nr, nc = r-dr*i, c-dc*i
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                        count += 1
                    else:
                        break
                if count >= 5:
                    seq_win = True
                    break
            center_win = all(board[x][y] == my_colour for x, y in CENTER_POS)
            board[r][c] = prev  # Undo
            if seq_win or center_win:
                return action
        return None

    # -- Efficient reward function (pass in state_infos, not game_states) --
    def get_reward(self, prev_state_info, next_state_info, last_action):
        my_id = self.id
        opp_id = 1 - my_id
        prev_board = prev_state_info["board"]
        next_board = next_state_info["board"]
        prev_stats = prev_state_info["agent_stats"]
        next_stats = next_state_info["agent_stats"]

        my_seqs_before = prev_stats[my_id][1]
        opp_seqs_before = prev_stats[opp_id][1]
        my_seqs_after = next_stats[my_id][1]
        opp_seqs_after = next_stats[opp_id][1]
        seq_reward = (my_seqs_after - my_seqs_before) * 1800
        seq_penalty = (opp_seqs_after - opp_seqs_before) * -2200

        centers = CENTER_POS
        corners = CORNER_POS
        my_col = next_stats[my_id][0]
        opp_col = next_stats[opp_id][0]
        my_centers_prev = sum(1 for x, y in centers if prev_board[x][y] == my_col)
        my_centers_now = sum(1 for x, y in centers if next_board[x][y] == my_col)
        opp_centers_prev = sum(1 for x, y in centers if prev_board[x][y] == opp_col)
        opp_centers_now = sum(1 for x, y in centers if next_board[x][y] == opp_col)
        center_bonus = (my_centers_now - my_centers_prev) * 120
        center_penalty = (opp_centers_now - opp_centers_prev) * -140
        if my_centers_now == 4 and my_centers_prev < 4:
            center_bonus += 900
        if opp_centers_now == 4 and opp_centers_prev < 4:
            center_penalty -= 1000
        if all(next_board[x][y] == my_col for x, y in centers):
            center_bonus += 3000
        if all(next_board[x][y] == opp_col for x, y in centers):
            center_penalty -= 3500

        my_corners_prev = sum(1 for x, y in corners if prev_board[x][y] == my_col)
        my_corners_now = sum(1 for x, y in corners if next_board[x][y] == my_col)
        corner_bonus = (my_corners_now - my_corners_prev) * 30

        block_4_bonus = self._blocks_threat(prev_board, next_board, opp_col, length=4, weight=200)
        block_3_bonus = self._blocks_threat(prev_board, next_board, opp_col, length=3, weight=70)

        potential_4_bonus = self._potential_progress(prev_board, next_board, my_col, min_length=4, reward=100)
        potential_3_bonus = self._potential_progress(prev_board, next_board, my_col, min_length=3, reward=40)

        dead_card_bonus = 20 if last_action.get('type') == 'trade' else 0

        endgame_reward = 0
        if next_state_info.get("terminated", False):
            if my_seqs_after > opp_seqs_after or all(next_board[x][y] == my_col for x, y in centers):
                endgame_reward = 8000
            elif opp_seqs_after > my_seqs_after or all(next_board[x][y] == opp_col for x, y in centers):
                endgame_reward = -8000

        total_progress = seq_reward + potential_3_bonus + center_bonus + block_3_bonus + block_4_bonus
        waste_penalty = -3 if total_progress == 0 else 0

        total_reward = (
            seq_reward + seq_penalty + center_bonus + center_penalty +
            corner_bonus + block_4_bonus + block_3_bonus +
            potential_4_bonus + potential_3_bonus +
            dead_card_bonus + endgame_reward + waste_penalty
        )
        return total_reward

    def _blocks_threat(self, prev_board, next_board, opp_colour, length=4, weight=200):
        prev_threats = self._count_open_lines(prev_board, opp_colour, length)
        next_threats = self._count_open_lines(next_board, opp_colour, length)
        if next_threats < prev_threats:
            return weight * (prev_threats - next_threats)
        return 0

    def _potential_progress(self, prev_board, next_board, my_colour, min_length=3, reward=40):
        prev = self._count_long_lines(prev_board, my_colour, min_length)
        next = self._count_long_lines(next_board, my_colour, min_length)
        return (next - prev) * reward

    def _count_open_lines(self, board, colour, length):
        count = 0
        for r in range(10):
            for c in range(10):
                for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                    n = 0
                    for i in range(5):
                        nr, nc = r + dr*i, c + dc*i
                        if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                            n += 1
                        elif 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                            continue
                        else:
                            break
                    if n == length:
                        count += 1
        return count

    def _count_long_lines(self, board, colour, min_length):
        count = 0
        for r in range(10):
            for c in range(10):
                for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                    n = 0
                    for i in range(5):
                        nr, nc = r + dr*i, c + dc*i
                        if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                            n += 1
                        elif 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                            continue
                        else:
                            break
                    if n >= min_length:
                        count += 1
        return count

    def save_weights(self):
        with open(WEIGHTS_FILE, "w") as f:
            json.dump(self.weights, f)

    def load_weights(self):
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, "r") as f:
                self.weights = json.load(f)
        else:
            self.save_weights()
