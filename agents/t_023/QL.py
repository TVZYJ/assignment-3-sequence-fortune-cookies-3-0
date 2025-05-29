from template import Agent
import random
import json
import os
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_utils import EMPTY
from copy import deepcopy

# --- Q-Learning Constants ---
ALPHA = 0.5
GAMMA = 0.9
EPSILON = 0.1
LEARNING = False
Q_TABLE_FILE = "./agents/t_023/q_learning_weights.json"
TIME_LIMIT = 0.9
SAFETY_MARGIN = 0.05

CENTER_POS = [(4,4), (4,5), (5,4), (5,5)]
CORNER_POS = [(0,0),(0,9),(9,0),(9,9)]
OPENING_PRIORITY = CENTER_POS + CORNER_POS + [
    (3,4),(4,3),(5,3),(6,4),(4,6),(3,5),(6,5),(5,6),(3,3),(6,6)
]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.q_table = {}
        self.load_q_table()
        self.last_state = None
        self.last_action = None

    def SelectAction(self, actions, game_state):
        turn_start = time.time()
        state_rep = self.get_state_representation(game_state)
        
        # Q-learning update (only if learning)
        if self.last_state is not None and self.last_action is not None:
            reward = self.get_reward(self.last_state, game_state, self.last_action)
            self.update(self.last_state, self.last_action, reward, game_state)

        # 1. Immediate win?
        win_action = self.find_winning_move(actions, game_state, self.id)
        if win_action:
            selected_action = win_action
        else:
            # 2. Block opponent win?
            block_action = self.find_winning_move(actions, game_state, 1-self.id)
            if block_action:
                selected_action = block_action
            else:
                # 3. Dead card trade
                trade_action = self.find_dead_card_trade(actions, game_state)
                if trade_action:
                    selected_action = trade_action
                else:
                    # 4. Q-table greedy selection with robust time and fallback
                    q_values = []
                    places = []
                    action_types = []
                    coords_list = []
                    max_q = float('-inf')
                    best_idxs = []
                    for idx, action in enumerate(actions):
                        if time.time() - turn_start > TIME_LIMIT - SAFETY_MARGIN:
                            break
                        q = self.get_q_value(state_rep, action)
                        q_values.append(q)
                        action_types.append(action.get('type'))
                        coords_list.append(action.get('coords'))
                        if action.get('type') == 'place':
                            places.append(action)
                        if q > max_q:
                            max_q = q
                            best_idxs = [idx]
                        elif q == max_q:
                            best_idxs.append(idx)
                    
                    # If loop was cut short due to timeout, use best seen so far
                    if len(q_values) < len(actions):
                        selected_action = actions[random.choice(best_idxs)] if best_idxs else self.fallback_greedy_action(actions, game_state)
                    else:
                        # All q_values computed
                        if max_q == 0.0:
                            # Q-table uninformative: use opening priority or greedy fallback
                            found = False
                            for sq in OPENING_PRIORITY:
                                if time.time() - turn_start > TIME_LIMIT - SAFETY_MARGIN:
                                    break
                                for idx, (atype, coord) in enumerate(zip(action_types, coords_list)):
                                    if atype == 'place' and coord == sq:
                                        selected_action = actions[idx]
                                        found = True
                                        break
                                if found:
                                    break
                            if not found:
                                selected_action = self.fallback_greedy_action(places, game_state) if places else self.fallback_greedy_action(actions, game_state)
                        else:
                            selected_action = actions[random.choice(best_idxs)]
        # If still no action or time is nearly out, fallback greedy!
        if (selected_action is None) or (time.time() - turn_start > TIME_LIMIT - 0.01):
            selected_action = self.fallback_greedy_action(actions, game_state)

        # Save for learning
        self.last_state = self.copy_state(game_state)
        self.last_action = selected_action
        return selected_action

    def find_dead_card_trade(self, actions, game_state):
        board = game_state.board.chips
        for action in actions:
            if action.get('type') == 'trade':
                play_card = action.get('play_card', '').lower()
                if play_card not in ['jd','jc','jh','js']:
                    is_dead = True
                    for row in range(10):
                        for col in range(10):
                            if game_state.board.layout[row][col].lower() == play_card:
                                if board[row][col] == EMPTY:
                                    is_dead = False
                    if is_dead:
                        return action
        return None

    def get_state_representation(self, state):
        return str(tuple(tuple(row) for row in state.board.chips))

    def get_q_value(self, state_rep, action):
        return self.q_table.get((state_rep, str(action)), 0.0)

    def update(self, prev_state, action, reward, next_state):
        if not LEARNING:
            return
        prev_rep = self.get_state_representation(prev_state)
        next_rep = self.get_state_representation(next_state)
        prev_q = self.get_q_value(prev_rep, action)
        next_actions = self.rule.getLegalActions(next_state, self.id)
        future_q = max([self.get_q_value(next_rep, a) for a in next_actions] or [0.0])
        new_q = prev_q + ALPHA * (reward + GAMMA * future_q - prev_q)
        self.q_table[(prev_rep, str(action))] = new_q
        self.save_q_table()

    def save_q_table(self):
        to_save = {}
        for (state_rep, action_str), value in self.q_table.items():
            key = state_rep + "||" + action_str
            to_save[key] = value
        with open(Q_TABLE_FILE, 'w') as f:
            json.dump(to_save, f)

    def load_q_table(self):
        if os.path.exists(Q_TABLE_FILE):
            with open(Q_TABLE_FILE, 'r') as f:
                loaded = json.load(f)
            self.q_table = {}
            for key, value in loaded.items():
                state_rep, action_str = key.split("||", 1)
                self.q_table[(state_rep, action_str)] = value
        else:
            with open(Q_TABLE_FILE, 'w') as f:
                json.dump({}, f)
            self.q_table = {}

    def get_reward(self, prev_state, next_state, last_action):
        my_id = self.id
        opp_id = 1 - my_id
        prev_board = prev_state.board.chips
        next_board = next_state.board.chips

        # 1. Sequence completed
        my_seqs_before = prev_state.agents[my_id].completed_seqs
        opp_seqs_before = prev_state.agents[opp_id].completed_seqs
        my_seqs_after = next_state.agents[my_id].completed_seqs
        opp_seqs_after = next_state.agents[opp_id].completed_seqs

        seq_reward = (my_seqs_after - my_seqs_before) * 1200
        seq_penalty = (opp_seqs_after - opp_seqs_before) * -1400

        centers = CENTER_POS
        my_centers_prev = sum(1 for x, y in centers if prev_board[x][y] == next_state.agents[my_id].colour)
        my_centers_now = sum(1 for x, y in centers if next_board[x][y] == next_state.agents[my_id].colour)
        opp_centers_prev = sum(1 for x, y in centers if prev_board[x][y] == next_state.agents[opp_id].colour)
        opp_centers_now = sum(1 for x, y in centers if next_board[x][y] == next_state.agents[opp_id].colour)
        center_bonus = (my_centers_now - my_centers_prev) * 200
        center_penalty = (opp_centers_now - opp_centers_prev) * -220

        if all(next_board[x][y] == next_state.agents[my_id].colour for x, y in centers):
            center_bonus += 4000
        if all(next_board[x][y] == next_state.agents[opp_id].colour for x, y in centers):
            center_penalty -= 4000

        corners = CORNER_POS
        my_corners_prev = sum(1 for x, y in corners if prev_board[x][y] == next_state.agents[my_id].colour)
        my_corners_now = sum(1 for x, y in corners if next_board[x][y] == next_state.agents[my_id].colour)
        corner_bonus = (my_corners_now - my_corners_prev) * 50

        block_bonus = self._blocks_threat(prev_board, next_board, opp_id)
        potential_bonus = self._potential_progress(prev_board, next_board, my_id)

        endgame_reward = 0
        if hasattr(next_state, "terminated") and next_state.terminated:
            if my_seqs_after > opp_seqs_after or all(next_board[x][y] == next_state.agents[my_id].colour for x, y in centers):
                endgame_reward = 8000
            elif opp_seqs_after > my_seqs_after or all(next_board[x][y] == next_state.agents[opp_id].colour for x, y in centers):
                endgame_reward = -8000

        progress = seq_reward + potential_bonus + center_bonus
        waste_penalty = -5 if progress == 0 else 0

        total_reward = (
            seq_reward + seq_penalty + center_bonus + center_penalty +
            corner_bonus + block_bonus + potential_bonus + endgame_reward + waste_penalty
        )
        return total_reward

    # --- Helper functions ---

    def _blocks_threat(self, prev_board, next_board, opp_id):
        prev_threats = self._count_open_four(prev_board, opp_id)
        next_threats = self._count_open_four(next_board, opp_id)
        if next_threats < prev_threats:
            return 350 * (prev_threats - next_threats)
        return 0

    def _potential_progress(self, prev_board, next_board, my_id):
        prev_pot = self._max_chain(prev_board, my_id)
        next_pot = self._max_chain(next_board, my_id)
        return (next_pot - prev_pot) * 60

    def _count_open_four(self, board, player_id):
        colour = ['b', 'g'][player_id]
        count = 0
        for r in range(10):
            for c in range(10):
                for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                    n = 0
                    ends = []
                    for i in range(5):
                        nr, nc = r + dr*i, c + dc*i
                        if 0 <= nr < 10 and 0 <= nc < 10:
                            if board[nr][nc] == colour:
                                n += 1
                            elif board[nr][nc] == 0:
                                ends.append((nr, nc))
                            else:
                                break
                        else:
                            break
                    if n == 4 and len(ends) == 1:
                        count += 1
        return count

    def _max_chain(self, board, player_id):
        colour = ['b', 'g'][player_id]
        max_len = 0
        for r in range(10):
            for c in range(10):
                for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                    length = 0
                    for i in range(5):
                        nr, nc = r + dr*i, c + dc*i
                        if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                            length += 1
                        else:
                            break
                    if length > max_len and length < 5:
                        max_len = length
        return max_len

    def copy_state(self, state):
        return deepcopy(state)

    def check_winning_move(self, state, action, agent_id):
        temp_state = deepcopy(state)
        agent = temp_state.agents[agent_id]
        board = temp_state.board.chips
        if action['type'] != 'place':
            return False
        r, c = action['coords']
        board[r][c] = agent.colour
        result, seq_type = self.rule.checkSeq(board, agent, (r, c))
        if result and result['num_seq'] >= 1:
            return True
        centers = CENTER_POS
        if all(board[x][y] == agent.colour for x, y in centers):
            return True
        return False

    def find_winning_move(self, actions, game_state, agent_id):
        for action in actions:
            if self.check_winning_move(game_state, action, agent_id):
                return action
        return None

    # --- Fast greedy fallback for time/unknown states ---
    def fallback_greedy_action(self, actions, game_state):
        best_action = None
        best_score = float('-inf')
        for action in actions:
            score = self.quick_heuristic(game_state, action)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action if best_action else random.choice(actions)

    # --- Quick, simple heuristic ---
    def quick_heuristic(self, game_state, action):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1 - self.id].colour
        score = 0
        if action.get('type') == 'place':
            r, c = action.get('coords')
            if (r, c) in CENTER_POS:
                score += 80
            elif (r, c) in CORNER_POS:
                score += 40
            for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                n = 1
                for i in range(1,5):
                    nr, nc = r+dr*i, c+dc*i
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                        n += 1
                    else:
                        break
                score += n*10
        return score
