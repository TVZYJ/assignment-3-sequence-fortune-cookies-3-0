import random
import time
import pickle
import os
from collections import defaultdict
from template import Agent
from Sequence.sequence_model import SequenceGameRule as GameRule, COORDS
from Sequence.sequence_utils import EMPTY

class myAgent(Agent):
    """
    Sequence Q-learning Agent with simple heuristics fallback.
    Implements model persistence and multiple feature-based evaluation functions.
    """
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95  # Time limit for decision-making (seconds)

        # --- Q-Learning hyperparameters ---
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 0.1
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.01

        # --- Q-table and visitation statistics ---
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.state_action_counts = defaultdict(lambda: defaultdict(int))
        self.last_state = None
        self.last_action = None
        self.last_reward = 0

        # --- Feature weights (used for heuristic scoring) ---
        self.feature_weights = {
            'sequence_potential': 100,
            'center_control': 80,
            'threat_creation': 90,
            'threat_blocking': 95,
            'position_value': 60,
            'card_efficiency': 70,
            'opponent_disruption': 85
        }

        # --- Persistence ---
        self.model_file = "qlearning_model.pkl"
        self.load_model()

    def load_model(self):
        """
        Load Q-table, feature weights, and epsilon value from disk (if file exists).
        If the file does not exist, initializes with defaults.
        """
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    data = pickle.load(f)
                    self.q_table = data.get('q_table', defaultdict(lambda: defaultdict(float)))
                    self.feature_weights = data.get('weights', self.feature_weights)
                    self.epsilon = data.get('epsilon', self.epsilon)
                print(f"Loaded Q-Learning model, Q-table size: {len(self.q_table)}")
            except:
                print("Model loading failed, using default parameters.")

    def save_model(self):
        """
        Save Q-table, feature weights, and epsilon value to disk for future use.
        """
        try:
            data = {
                'q_table': dict(self.q_table),
                'weights': self.feature_weights,
                'epsilon': self.epsilon
            }
            with open(self.model_file, 'wb') as f:
                pickle.dump(data, f)
        except:
            pass

    def SelectAction(self, actions, game_state):
        """
        1. Check for an immediate win using a fast heuristic.
        2. Check for critical block against opponent.
        3. If neither applies, use a fast heuristic to score all actions.
        Returns the chosen action.
        """
        turn_start = time.time()

        # --- 1. Immediate win (fast check) ---
        for action in actions:
            if self.is_winning_move_fast(game_state, action):
                return action

        # --- 2. Critical block (fast check) ---
        critical_block = self.find_critical_blocks_fast(game_state, actions)
        if critical_block:
            return critical_block

        # --- 3. Fast heuristic scoring fallback (ε-greedy Q-table can be added here) ---
        return self.select_action_fast(actions, game_state, turn_start)

    def is_winning_move_fast(self, game_state, action):
        """
        Quickly check if this action results in a center (heart) win.
        Returns True if the action places in the center and completes the center win.
        """
        if action.get('type') != 'place':
            return False
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        centers = [(4,4), (4,5), (5,4), (5,5)]
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        my_centers = sum(1 for x, y in centers if board[x][y] == my_colour)
        # Winning if placing in a center cell and already controlling 3 other centers
        if (r, c) in centers and my_centers >= 3:
            return True
        return False

    def find_critical_blocks_fast(self, game_state, actions):
        """
        Quickly block the opponent from a center win.
        Returns an action that blocks the opponent, or None if not needed.
        """
        opp_colour = game_state.agents[1 - self.id].colour
        board = game_state.board.chips
        centers = [(4,4), (4,5), (5,4), (5,5)]
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        if opp_centers >= 3:
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in centers and board[r][c] == EMPTY:
                        return action
        return None

    def evaluate_action_simple(self, action, game_state):
        """
        Quickly scores an action based on:
        - Placing in the center (hearts)
        - Distance to center
        - Adjacency to own chips
        - Jack trade bonus
        Returns the heuristic score for the action.
        """
        score = 0
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour

        if action.get('type') == 'place':
            r, c = action['coords']
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += 1000  # Big bonus for center
            center_dist = abs(r - 4.5) + abs(c - 4.5)
            score += max(0, 50 - center_dist * 5)  # Closer to center gets more points
            # Adjacency bonus: more own chips nearby, the better
            for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                count = 1
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                nr, nc = r - dr, c - dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                if count >= 3:
                    score += 200
                elif count >= 2:
                    score += 50
        elif action.get('type') == 'trade':
            draft_card = action.get('draft_card')
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                score += 100  # Big bonus for Jacks (wildcards)
        return score

    def update_q_value(self, state, action, reward, next_state):
        """
        Standard Q-learning update for (state, action) pair.
        Updates the Q-table entry with the received reward and future estimate.
        """
        current_q = self.q_table[state][action]
        max_next_q = 0
        if next_state in self.q_table:
            max_next_q = max(self.q_table[next_state].values()) if self.q_table[next_state] else 0
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state][action] = new_q
        self.state_action_counts[state][action] += 1
        # Apply epsilon decay for exploration
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def get_state_features(self, game_state):
        """
        Extract features from the game state for Q-learning.
        Useful for more advanced, feature-based Q-learning.
        """
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        features = []
        # 1. Sequence difference
        my_seqs = game_state.agents[self.id].completed_seqs
        opp_seqs = game_state.agents[1-self.id].completed_seqs
        features.append(my_seqs - opp_seqs)
        # 2. Center control
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_centers = sum(1 for r, c in centers if board[r][c] == my_colour)
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        features.append(my_centers - opp_centers)
        # 3. Threats (number of 4-in-a-rows)
        my_threats = self.count_threats(board, my_colour)
        opp_threats = self.count_threats(board, opp_colour)
        features.append(my_threats - opp_threats)
        # 4. Board control (chip count difference)
        my_chips = sum(1 for row in board for cell in row if cell == my_colour)
        opp_chips = sum(1 for row in board for cell in row if cell == opp_colour)
        features.append(my_chips - opp_chips)
        # 5. Potential sequences
        my_potential = self.count_potential_sequences(board, my_colour)
        opp_potential = self.count_potential_sequences(board, opp_colour)
        features.append(my_potential - opp_potential)
        # 6. Game phase (early/mid/late)
        total_chips = my_chips + opp_chips
        if total_chips < 20:
            phase = 0
        elif total_chips < 60:
            phase = 1
        else:
            phase = 2
        features.append(phase)
        # 7. Hand quality
        hand_quality = self.evaluate_hand_quality(game_state)
        features.append(hand_quality)
        return tuple(features)

    def calculate_reward(self, game_state):
        """
        Compute a shaped reward for Q-learning.
        Reward includes: sequences, center control, threats, and board control.
        """
        my_agent = game_state.agents[self.id]
        opp_agent = game_state.agents[1-self.id]
        reward = 0
        # Sequence reward
        seq_diff = my_agent.completed_seqs - opp_agent.completed_seqs
        reward += seq_diff * 1000
        # Center control reward
        board = game_state.board.chips
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_centers = sum(1 for r, c in centers if board[r][c] == my_agent.colour)
        if my_centers == 4:
            reward += 2000
        elif my_centers >= 3:
            reward += 500
        elif my_centers >= 2:
            reward += 200
        # Threat creation
        my_threats = self.count_threats(board, my_agent.colour)
        reward += my_threats * 100
        # Opponent threats (negative)
        opp_threats = self.count_threats(board, opp_agent.colour)
        reward -= opp_threats * 150
        # Board control
        my_chips = sum(1 for row in board for cell in row if cell == my_agent.colour)
        opp_chips = sum(1 for row in board for cell in row if cell == opp_agent.colour)
        reward += (my_chips - opp_chips) * 10
        return reward

    def is_winning_move(self, game_state, action):
        """
        Full check: does this action produce a sequence or center win?
        Uses the official rule check for sequences.
        """
        if action.get('type') != 'place':
            return False
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = game_state.agents[self.id].colour
        seq_info, _ = self.rule.checkSeq(board_copy, game_state.agents[self.id], (r, c))
        centers = [(4,4), (4,5), (5,4), (5,5)]
        center_win = all(board_copy[x][y] == game_state.agents[self.id].colour for x, y in centers)
        return (seq_info and seq_info.get('num_seq', 0) > 0) or center_win

    def find_critical_blocks(self, game_state, actions):
        """
        Find an action (place/remove) that blocks opponent's win.
        """
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                if self.blocks_immediate_win(board, r, c, opp_colour):
                    return action
            elif action.get('type') == 'remove':
                r, c = action['coords']
                if self.is_critical_removal(board, r, c, opp_colour):
                    return action
        return None

    def blocks_immediate_win(self, board, r, c, opp_colour):
        """
        Simulate opponent placing at (r, c): check for 5-in-a-row or center win.
        """
        board_copy = [row.copy() for row in board]
        board_copy[r][c] = opp_colour
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board_copy, r, c, dr, dc, opp_colour) >= 5:
                return True
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            opp_centers = sum(1 for x, y in centers if board[x][y] == opp_colour)
            if opp_centers >= 3:
                return True
        return False

    def is_critical_removal(self, board, r, c, opp_colour):
        """
        Check if removing at (r, c) breaks opponent's 4-in-a-row.
        """
        if board[r][c] != opp_colour:
            return False
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board, r, c, dr, dc, opp_colour) >= 4:
                return True
        return False

    def count_line_length(self, board, r, c, dr, dc, colour):
        """
        Count line length of same colour in both directions from (r, c).
        """
        count = 1
        for i in range(1, 5):
            nr, nc = r + dr*i, c + dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break

    def count_threats(self, board, colour):
        """
        Count all potential 4-in-a-row threats (empty cell, 4 of the same colour nearby).
        """
        threats = 0
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    board[r][c] = colour
                    for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                        if self.count_line_length(board, r, c, dr, dc, colour) >= 4:
                            threats += 1
                    board[r][c] = EMPTY
        return threats

    def count_potential_sequences(self, board, colour):
        """
        Count all windows of 5 with at least 2 own, no opponent, <=3 empty.
        """
        potential = 0
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                        for offset in range(-4, 1):
                            window = [(r + dr*(offset+i), c + dc*(offset+i)) for i in range(5)]
                            if all(0 <= x < 10 and 0 <= y < 10 for x, y in window):
                                values = [board[x][y] for x, y in window]
                                my_count = values.count(colour)
                                empty_count = values.count(EMPTY)
                                opp_count = len(values) - my_count - empty_count
                                if my_count >= 2 and opp_count == 0 and empty_count <= 3:
                                    potential += 1
        return potential
        
    def calculate_threats_created(self, r, c, board, colour):
        """
        Number of threats created by placing at (r, c).
        """
        threats = 0
        board[r][c] = colour
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board, r, c, dr, dc, colour) >= 4:
                threats += 1
        board[r][c] = EMPTY
        return threats

    def __del__(self):
        """
        Automatically save the model on deletion (end of process).
        """
        try:
            self.save_model()
        except:
            pass
